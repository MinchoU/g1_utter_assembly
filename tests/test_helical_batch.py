"""Batched helical coupling on MuJoCo Warp: each world screws a different leg into a
different socket of the (free) UTTER top, driven by a torque + push on the leg.

  python tests/test_helical_batch.py --device cpu --nworld 4
"""
import argparse, math, os, sys, time
import mujoco, numpy as np, torch
import warp as wp
wp.config.quiet = True
import mujoco_warp as mjw
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from g1_utter.robot import OUT_DIR, utter_only_spec
from g1_utter.helical_batch import HelicalBatch, expand_eq_data, P

ap = argparse.ArgumentParser()
ap.add_argument("--device", default="cpu"); ap.add_argument("--nworld", type=int, default=4)
ap.add_argument("--seconds", type=float, default=12.0)
ap.add_argument("--scene", default="utter", choices=["utter", "g1"])
a = ap.parse_args()
N = a.nworld
if a.scene == "g1":
    mjm = mujoco.MjModel.from_xml_path(os.path.join(OUT_DIR, "scene_g1.xml"))
else:
    mjm = utter_only_spec().compile()
mjd = mujoco.MjData(mjm)
if mjm.nkey:
    mujoco.mj_resetDataKeyframe(mjm, mjd, 0)
mujoco.mj_forward(mjm, mjd)
DT = mjm.opt.timestep * 5
with wp.ScopedDevice(a.device):
    M = mjw.put_model(mjm); expand_eq_data(M, mjm, N)
    D = mjw.put_data(mjm, mjd, nworld=N, nconmax=96, njmax=640)
    H = HelicalBatch(mjm, M, D)
    T = wp.to_torch
    qpos, qvel, xfrc, ctrl = T(D.qpos), T(D.qvel), T(D.xfrc_applied), T(D.ctrl)
    if mjm.nkey:
        ctrl[:] = torch.tensor(mjm.key_ctrl[0], device=qpos.device)
    pairs = [(w % 4, (w + 1) % 4) for w in range(N)]          # (socket k, leg j)
    # teleport leg j coaxially into socket k, tip 1 mm inside the mouth (catch needs >= 0.5 mm), random yaw
    for w, (k, j) in enumerate(pairs):
        ps = mjd.xpos[mjm.body(f"socket{k}").id]; Rs = mjd.xmat[mjm.body(f"socket{k}").id].reshape(3, 3)
        yaw = 0.7 * w
        qs = mjd.xquat[mjm.body(f"socket{k}").id].copy(); qy = np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
        ql = np.zeros(4); mujoco.mju_mulQuat(ql, qs, qy)
        adr = mjm.jnt_qposadr[mjm.joint(f"leg{j}").id]
        qpos[w, adr:adr + 3] = torch.tensor(ps + Rs[:, 2] * (0.001 - 0.41), dtype=torch.float32)
        qpos[w, adr + 3:adr + 7] = torch.tensor(ql, dtype=torch.float32)
    mjw.forward(M, D)
    leg_b = torch.tensor([mjm.body(f"leg{j}").id for _, j in pairs], device=qpos.device)
    leg_v = torch.tensor([mjm.jnt_dofadr[mjm.joint(f"leg{j}").id] for _, j in pairs], device=qpos.device)
    socks = torch.tensor([k for k, _ in pairs], device=qpos.device)
    xmat, cvel = T(D.xmat), T(D.cvel)
    wid = torch.arange(N, device=qpos.device)
    t0 = time.time(); steps = int(a.seconds / DT)
    for s in range(steps):
        zs = xmat[wid, H.sock[socks]].view(N, 3, 3)[..., 2]           # socket axis (into)
        om = cvel[wid, leg_b, 0:3]                                     # leg angular velocity, world frame
        spin = (om * zs).sum(-1)
        out = s * DT >= a.seconds / 2                                   # second half: unscrew
        sgn = -1.0 if out else 1.0
        tau = torch.clamp(sgn * 0.12 + 0.004 * (sgn * 2 * math.pi - spin), -0.3, 0.3)  # 0.12 N m feed-forward vs ~0.019 N m s drag; leg axial inertia ~5e-5: keep I/k > control period
        xfrc[:] = 0
        xfrc[wid, leg_b, 0:3] = (-3.0 if out else 2.0) * zs   # out: more than the leg weight
        xfrc[wid, leg_b, 3:6] = tau[:, None] * zs
        for _ in range(5):
            mjw.step(M, D)
        H.update()
        if s * DT < a.seconds / 2 <= (s + 1) * DT:
            seated_mid = H.seated().clone(); turns_mid = H.turns().clone()
        if os.environ.get("DEBUG") and (s % 20 == 19 or 40 <= s < 46):
            top = mjm.body("top").id
            fx = xmat[0, H.sock[socks[0]]].view(3, 3)[:, 0]; lx = xmat[0, leg_b[0]].view(3, 3)[:, 0]
            fp = T(D.xpos)[0, H.sock[socks[0]]]; lp = T(D.site_xpos)[0, H.tip[pairs[0][1]]]
            print(f"  dbg qhinge {float(qpos[0, H.q_hi[socks[0]]]):.3f} qslide {1000*float(qpos[0, H.q_sl[socks[0]]]):.2f} legx.folx {float(fx @ lx):.3f} tip-fol {1000*float((lp-fp).norm()):.2f}mm act {T(D.eq_active)[0].nonzero().flatten().tolist()}")
            print(f"  dbg spin {float(spin[0]):.2f} tau {float(tau[0]):.3f} hinge_v {float(qvel[0, H.v_hi[socks[0]]]):.2f} slide_v {1000*float(qvel[0, H.v_sl[socks[0]]]):.2f}mm/s top_w {T(D.cvel)[0, top, 0:3].tolist()}", flush=True)
        if s % int(1.0 / DT) == int(1.0 / DT) - 1 or s == steps - 1:
            print(f"t {(s + 1) * DT:4.1f}s engaged {H.engaged.tolist()} depth_mm {[round(1000 * float(H.depth()[w, k]), 1) for w, (k, _) in enumerate(pairs)]}"
                  f" turns {[round(float(H.turns()[w, k]), 2) for w, (k, _) in enumerate(pairs)]} ({time.time() - t0:.0f}s)", flush=True)
    ok_in = all(bool(seated_mid[w, k]) for w, (k, j) in enumerate(pairs))
    ok_out = bool((H.engaged < 0).all())
    ok = ok_in and ok_out
    print("seated at half time:", ok_in, "turns", [round(float(turns_mid[w, k]), 2) for w, (k, _) in enumerate(pairs)],
          "| released after unscrewing:", ok_out, "| finite:", bool(torch.isfinite(qpos).all()), "| expected turns", round(P["travel"] / P["pitch"], 2))
sys.stdout.flush(); os._exit(0 if ok else 1)
