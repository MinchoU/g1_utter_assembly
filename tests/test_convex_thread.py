"""Convex-piece threads: screw leg j into socket k of the (free) UTTER top by torque + push.

  python tests/test_convex_thread.py --engine cpu
  python tests/test_convex_thread.py --engine warp --device cuda:0 --nworld 1024
Pass (Quincaillerie-style): advance per turn within 5 % of the pitch while engaged,
and the leg bottoms out (collar on the boss) within the time limit.
"""
import argparse, math, os, re, sys, time
import mujoco, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from g1_utter.robot import utter_only_spec
from g1_utter.thread_convex import add_convex_threads, PITCH, P

ap = argparse.ArgumentParser()
ap.add_argument("--engine", default="cpu", choices=["cpu", "warp"])
ap.add_argument("--device", default="cpu"); ap.add_argument("--nworld", type=int, default=4)
ap.add_argument("--seconds", type=float, default=8.0); ap.add_argument("--seg", type=float, default=20.0)
ap.add_argument("--dt", type=float, default=0.001)
ap.add_argument("--world", type=int, default=0, help="cpu: which (socket, leg, yaw) case of the warp batch to run")
a = ap.parse_args()

spec = utter_only_spec(); add_convex_threads(spec, seg_deg=a.seg)
spec.option.timestep = a.dt
m = spec.compile(); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
pairs = [(w % 4, (w + 1) % 4) for w in range(max(a.nworld, a.world + 1))]
sid = [m.body(f"socket{k}").id for k, _ in pairs]; lid = [m.body(f"leg{j}").id for _, j in pairs]
ladr = [m.jnt_qposadr[m.joint(f"leg{j}").id] for _, j in pairs]


def place(qpos, w):
    k, j = pairs[w]
    s = m.body(f"socket{k}").id
    ps, Rs, qs = d.xpos[s], d.xmat[s].reshape(3, 3), d.xquat[s].copy()
    yaw = 0.7 * w
    ql = np.zeros(4); mujoco.mju_mulQuat(ql, qs, np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]))
    qpos[ladr[w]:ladr[w] + 3] = ps + Rs[:, 2] * (-0.0015 - (P["leg_len"] + P["collar_t"] + P["stub_len"]))
    qpos[ladr[w] + 3:ladr[w] + 7] = ql


def ctrl(spin, t):
    return np.clip(0.12 + 0.004 * (2 * math.pi - spin), -0.3, 0.3)


tip_full = P["stub_len"]   # tip depth when the collar sits on the boss
if a.engine == "cpu":
    N = 1; W = a.world; place(d.qpos, W); mujoco.mj_forward(m, d)
    hist = []; ang = 0.0; t0 = time.time()
    for i in range(int(a.seconds / a.dt)):
        zs = d.xmat[sid[W]].reshape(3, 3)[:, 2]
        if i % 5 == 0:
            v = np.zeros(6); mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, lid[W], v, 0)
            spin = v[:3] @ zs; tau = ctrl(spin, d.time)
        d.xfrc_applied[lid[W]] = np.r_[2 * zs, tau * zs]
        mujoco.mj_step(m, d); ang += spin * a.dt
        tip = d.site_xpos[m.site(f"leg{pairs[W][1]}_tip").id]
        depth = (tip - d.xpos[sid[W]]) @ zs
        if i % 50 == 0:
            hist.append((d.time, ang / 2 / math.pi, depth))
        if i % int(1 / a.dt) == int(1 / a.dt) - 1:
            off = np.linalg.norm((tip - d.xpos[sid[W]]) - zs * depth)
            print(f"t {d.time:.1f} turns {ang / 2 / math.pi:.2f} depth {1000 * depth:.2f} mm  off-axis {1000 * off:.2f} mm  ncon {d.ncon}  ({time.time() - t0:.0f}s)", flush=True)
    H = np.array(hist)
    if os.environ.get("DEBUG"):
        from collections import Counter
        c = Counter()
        for con in d.contact[:d.ncon]:
            n1 = m.geom(con.geom1).name or f"#{con.geom1}({m.body(m.geom_bodyid[con.geom1]).name})"
            n2 = m.geom(con.geom2).name or f"#{con.geom2}({m.body(m.geom_bodyid[con.geom2]).name})"
            c[(re.sub(r"\d+$", "*", n1), re.sub(r"\d+$", "*", n2))] += 1
        print(c.most_common(10)); print("top pos", d.xpos[m.body("top").id], "tau", tau)
else:
    import torch, warp as wp
    wp.config.quiet = True
    import mujoco_warp as mjw
    N = a.nworld
    with wp.ScopedDevice(a.device):
        M = mjw.put_model(m)
        D = mjw.put_data(m, d, nworld=N, nconmax=1024, njmax=1024)   # thread pieces: ~300 broadphase pairs per seated leg
        T = wp.to_torch
        qpos, xfrc, xmat, xpos, cvel, sx = T(D.qpos), T(D.xfrc_applied), T(D.xmat), T(D.xpos), T(D.cvel), T(D.site_xpos)
        q0 = d.qpos.copy()
        for w in range(N):
            q = q0.copy(); place(q, w); qpos[w] = torch.tensor(q, dtype=torch.float32)
        mjw.forward(M, D)
        wid = torch.arange(N, device=qpos.device)
        S = torch.tensor(sid, device=qpos.device); L = torch.tensor(lid, device=qpos.device)
        TIP = torch.tensor([m.site(f"leg{j}_tip").id for _, j in pairs], device=qpos.device)
        ang = torch.zeros(N, device=qpos.device); hist = []; t0 = time.time()
        steps = int(a.seconds / a.dt)
        for i in range(steps):
            zs = xmat[wid, S].view(N, 3, 3)[..., 2]
            if i % 5 == 0:
                spin = (cvel[wid, L, 0:3] * zs).sum(-1)
                tau = torch.clamp(0.12 + 0.004 * (2 * math.pi - spin), -0.3, 0.3)
            xfrc[wid, L, 0:3] = 2 * zs; xfrc[wid, L, 3:6] = tau[:, None] * zs
            mjw.step(M, D); ang += spin * a.dt
            if i % 50 == 0:
                depth = ((sx[wid, TIP] - xpos[wid, S]) * zs).sum(-1)
                hist.append(torch.stack([torch.full_like(ang, (i + 1) * a.dt), ang / 2 / math.pi, depth], -1).cpu().numpy())
            if i % int(1 / a.dt) == int(1 / a.dt) - 1:
                wp.synchronize()
                print(f"t {(i + 1) * a.dt:.1f} turns(w0..3) {[round(float(x), 2) for x in (ang / 2 / math.pi)[:4]]} depth_mm {[round(1000 * float(x), 2) for x in depth[:4]]}"
                      f" nacon/world {int(T(D.nacon)[0]) / N:.1f} ({time.time() - t0:.0f}s, {(i + 1) * N / (time.time() - t0):.0f} steps/s)", flush=True)
        H = np.stack(hist, 1)          # N, T, 3
        H = H[0]

# advance per turn over the engaged stretch (depth between 3 mm and 18 mm)
sel = (H[:, 2] > 0.003) & (H[:, 2] < tip_full - 0.004)
rate = np.polyfit(H[sel, 1], H[sel, 2], 1)[0] if sel.sum() > 3 else float("nan")
seated = H[-1, 2] > tip_full - 0.0015
ok = abs(rate - PITCH) < 0.05 * PITCH and seated
print(f"advance/turn {1000 * rate:.3f} mm (pitch {1000 * PITCH}) | final depth {1000 * H[-1, 2]:.2f} mm (seat {1000 * tip_full:.1f}) | pass {ok}")
sys.stdout.flush(); os._exit(0 if ok else 1)
