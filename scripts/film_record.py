"""Record a batched convex-thread screw-in on MJWarp, for the film (and as a throughput test).

Every world screws one leg into one socket of the (free) upside-down UTTER top with the
torque + push controller of tests/test_convex_thread.py; worlds differ in the
(socket, leg) pair and the leg's start yaw. Two passes:

  1. throughput: N worlds, 5 physics steps per CUDA graph launch, controller in torch
     between launches (as in the RL env); reports physics steps/s over all worlds
  2. record: same start, qpos of the first --keep worlds every --every steps (+ depth/turns of all)

  python scripts/film_record.py --device cuda:0 --nworld 1024 --out runs/film/rec.npz
"""
import argparse, json, math, os, sys, time

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from g1_utter.robot import utter_only_spec
from g1_utter.thread_convex import add_convex_threads, P

ap = argparse.ArgumentParser()
ap.add_argument("--device", default="cuda:0")
ap.add_argument("--nworld", type=int, default=1024)
ap.add_argument("--seconds", type=float, default=6.0)
ap.add_argument("--dt", type=float, default=0.001)
ap.add_argument("--every", type=int, default=10, help="record every N physics steps")
ap.add_argument("--keep", type=int, default=64, help="worlds whose full qpos is recorded")
ap.add_argument("--bench_sizes", default="256,1024,4096")
ap.add_argument("--out", default="runs/film/rec.npz")
ap.add_argument("--nconmax", type=int, default=1024)
ap.add_argument("--njmax", type=int, default=1024)
ap.add_argument("--scene", help="scene xml (e.g. the G1 convex scene); default: UTTER alone on the floor")
ap.add_argument("--ccd_iters", type=int, default=0, help="override opt.ccd_iterations (0: keep)")
a = ap.parse_args()

import torch
import warp as wp
wp.config.quiet = True
import mujoco_warp as mjw

spec = mujoco.MjSpec.from_file(a.scene) if a.scene else utter_only_spec()
if not a.scene:
    add_convex_threads(spec)
spec.option.timestep = a.dt
if a.ccd_iters:
    spec.option.ccd_iterations = a.ccd_iters
m = spec.compile(); d = mujoco.MjData(m)
if m.nkey:                                   # G1 scene: home pose, PD targets held by ctrl
    mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
mujoco.mj_forward(m, d)
SUB = 5


def setup(N):
    pairs = [(w % 4, (w + 1) % 4) for w in range(N)]
    yaws = [0.7 * w for w in range(N)]
    q0 = d.qpos.copy(); Q = np.repeat(q0[None], N, 0)
    for w, (k, j) in enumerate(pairs):
        s = m.body(f"socket{k}").id
        ps, Rs, qs = d.xpos[s], d.xmat[s].reshape(3, 3), d.xquat[s].copy()
        ql = np.zeros(4); mujoco.mju_mulQuat(ql, qs, np.array([math.cos(yaws[w] / 2), 0, 0, math.sin(yaws[w] / 2)]))
        adr = m.jnt_qposadr[m.joint(f"leg{j}").id]
        Q[w, adr:adr + 3] = ps + Rs[:, 2] * (-0.0015 - (P["leg_len"] + P["collar_t"] + P["stub_len"]))
        Q[w, adr + 3:adr + 7] = ql
    M = mjw.put_model(m)
    D = mjw.put_data(m, d, nworld=N, nconmax=a.nconmax, njmax=a.njmax)
    T = wp.to_torch
    T(D.qpos)[:] = torch.tensor(Q, dtype=torch.float32)
    mjw.forward(M, D)
    with wp.ScopedCapture() as cap:
        for _ in range(SUB):
            mjw.step(M, D)
    dev = T(D.qpos).device
    S = torch.tensor([m.body(f"socket{k}").id for k, _ in pairs], device=dev)
    L = torch.tensor([m.body(f"leg{j}").id for _, j in pairs], device=dev)
    TIP = torch.tensor([m.site(f"leg{j}_tip").id for _, j in pairs], device=dev)
    return dict(M=M, D=D, graph=cap.graph, S=S, L=L, TIP=TIP, wid=torch.arange(N, device=dev), N=N,
                pairs=pairs, yaws=yaws, xfrc=T(D.xfrc_applied), xmat=T(D.xmat), xpos=T(D.xpos), cvel=T(D.cvel),
                sx=T(D.site_xpos), qpos=T(D.qpos), nacon=T(D.nacon), nefc=T(D.nefc))


def control(E):
    zs = E["xmat"][E["wid"], E["S"]].view(E["N"], 3, 3)[..., 2]
    spin = (E["cvel"][E["wid"], E["L"], 0:3] * zs).sum(-1)
    tau = torch.clamp(0.12 + 0.004 * (2 * math.pi - spin), -0.3, 0.3)
    E["xfrc"][E["wid"], E["L"], 0:3] = 2 * zs
    E["xfrc"][E["wid"], E["L"], 3:6] = tau[:, None] * zs
    return spin, zs


def depth(E, zs):
    return ((E["sx"][E["wid"], E["TIP"]] - E["xpos"][E["wid"], E["S"]]) * zs).sum(-1)


os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
gpu = torch.cuda.get_device_name(0)
bench = []
with wp.ScopedDevice(a.device):
    for N in [int(x) for x in a.bench_sizes.split(",") if x]:
        E = setup(N)
        for _ in range(20):                          # warm up
            control(E); wp.capture_launch(E["graph"])
        wp.synchronize(); t0 = time.time(); n = 400
        for _ in range(n):
            control(E); wp.capture_launch(E["graph"])
        wp.synchronize(); el = time.time() - t0
        r = dict(gpu=gpu, nworld=N, physics_steps_per_s=round(n * SUB * N / el),
                 realtime_x=round(n * SUB * N / el * a.dt), contacts_per_world=round(float(E["nacon"][0]) / N, 1))
        print(json.dumps(r), flush=True); bench.append(r)
        del E; torch.cuda.empty_cache()

    E = setup(a.nworld); N = a.nworld
    steps = int(a.seconds / a.dt) // SUB
    rec_q, rec_d, rec_t, rec_turn, rec_rate = [], [], [], [], []
    ang = torch.zeros(N, device=E["qpos"].device)
    wp.synchronize(); t0 = time.time(); tl = t0
    for i in range(steps):
        spin, zs = control(E)
        wp.capture_launch(E["graph"])
        ang += spin * a.dt * SUB
        if (i * SUB) % a.every == 0:
            rec_q.append(E["qpos"][:a.keep].cpu().numpy().copy())
            rec_d.append(depth(E, zs).cpu().numpy()); rec_turn.append((ang / 2 / math.pi).cpu().numpy())
            rec_t.append((i + 1) * SUB * a.dt)
            now = time.time(); rec_rate.append(SUB * N * (a.every // SUB) / max(now - tl, 1e-9)); tl = now
        if (i + 1) * SUB % 1000 == 0:
            dd = rec_d[-1]
            print(f"t {(i + 1) * SUB * a.dt:.1f}s seated {(dd > P['stub_len'] - 0.0015).mean():.3f} nan {np.isnan(dd).mean():.3f} "
                  f"depth mm p10/50/90 {np.percentile(dd, [10, 50, 90]).round(4) * 1000} "
                  f"nacon/world {float(E['nacon'][0]) / N:.1f} nefc max {int(E['nefc'].max())}", flush=True)
    wp.synchronize()
    np.savez_compressed(a.out, qpos=np.array(rec_q), depth=np.array(rec_d), turns=np.array(rec_turn),
                        t=np.array(rec_t), rate_while_recording=np.array(rec_rate),
                        pairs=np.array(E["pairs"]), yaws=np.array(E["yaws"]), dt=a.dt, every=a.every,
                        bench=json.dumps(bench), nq=m.nq, scene=a.scene or "")
    dd = rec_d[-1]
    print(json.dumps(dict(out=a.out, frames=len(rec_t), seated_frac=float((dd > P["stub_len"] - 0.0015).mean()),
                          final_depth_mm_p5=float(np.percentile(dd, 5) * 1000))), flush=True)
sys.stdout.flush(); os._exit(0)
