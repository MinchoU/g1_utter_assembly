"""Record the film's hero screw-in inside the full G1 scene (convex threads, MuJoCo CPU).

The G1 stands at the work table in its home pose (PD actuators hold it); the UTTER top lies
upside down on the table, the legs lie side by side on the right. One leg is placed 1.5 mm
above a socket and screwed in by the torque + push controller of tests/test_convex_thread.py
(no robot policy does this yet). Output has the format of film_record.py (one world), plus
q0 = the scene before the leg was moved, for the kinematic approach shot.

  python scripts/film_hero_g1.py --out runs/film/hero_g1.npz
"""
import argparse, json, math, os, sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from g1_utter.robot import build
from g1_utter.thread_convex import P

ap = argparse.ArgumentParser()
ap.add_argument("--socket", type=int, default=3)
ap.add_argument("--leg", type=int, default=0)
ap.add_argument("--seconds", type=float, default=3.0)
ap.add_argument("--every", type=int, default=10)
ap.add_argument("--out", default="runs/film/hero_g1.npz")
a = ap.parse_args()

path, _ = build(coupling="convex")
spec = mujoco.MjSpec.from_file(path)
spec.option.timestep = 0.001                     # convex threads need 1 ms (see thread_convex.py)
m = spec.compile(); d = mujoco.MjData(m)
mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
mujoco.mj_forward(m, d)
q0 = d.qpos.copy()
k, j = a.socket, a.leg
s = m.body(f"socket{k}").id; L = m.body(f"leg{j}").id; tip = m.site(f"leg{j}_tip").id
ps, Rs, qs = d.xpos[s].copy(), d.xmat[s].reshape(3, 3).copy(), d.xquat[s].copy()
adr = m.jnt_qposadr[m.joint(f"leg{j}").id]
d.qpos[adr:adr + 3] = ps + Rs[:, 2] * (-0.0015 - (P["leg_len"] + P["collar_t"] + P["stub_len"]))
d.qpos[adr + 3:adr + 7] = qs
d.qvel[:] = 0
mujoco.mj_forward(m, d)
top = m.body("top").id


def depth():
    zs = d.xmat[s].reshape(3, 3)[:, 2]
    return float((d.site_xpos[tip] - d.xpos[s]) @ zs)


def spin():
    zs = d.xmat[s].reshape(3, 3)[:, 2]; v1 = np.zeros(6); v2 = np.zeros(6)
    mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, L, v1, 0)
    mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, top, v2, 0)
    return float((v1[:3] - v2[:3]) @ zs)


Q, D, TU, TT = [], [], [], []; ang = 0.0; tau = 0.0
for i in range(int(a.seconds / m.opt.timestep)):
    zs = d.xmat[s].reshape(3, 3)[:, 2]
    if i % 5 == 0:
        tau = float(np.clip(0.12 + 0.004 * (2 * math.pi - spin()), -0.3, 0.3)) if depth() < P["stub_len"] - 0.0003 else 0.0
    d.xfrc_applied[L] = np.r_[2 * zs, tau * zs]
    if i % a.every == 0:
        Q.append(d.qpos.copy()); D.append(depth()); TU.append(ang / 2 / math.pi); TT.append(d.time)
    mujoco.mj_step(m, d); ang += spin() * m.opt.timestep
    if i % 500 == 499:
        print(f"t {d.time:.1f} depth {1000 * depth():.2f} mm turns {ang / 2 / math.pi:.2f} ncon {d.ncon}", flush=True)
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
np.savez_compressed(a.out, qpos=np.array(Q)[:, None], depth=np.array(D)[:, None], turns=np.array(TU)[:, None],
                    t=np.array(TT), pairs=np.array([[k, j]]), yaws=np.zeros(1), dt=m.opt.timestep, every=a.every,
                    bench=json.dumps([]), nq=m.nq, q0=q0, scene=path)
print(json.dumps(dict(out=a.out, final_depth_mm=round(1000 * depth(), 2), turns=round(ang / 2 / math.pi, 2))))
