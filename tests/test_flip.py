"""Do screwed-in legs survive the final task? Screw all four legs in, flip the table, stand it, lift it.

Convex-thread mode (real thread contact), MuJoCo CPU.
  1. screw : the four legs are screwed into the upside-down top at once (torque + push, as in
             test_convex_thread.py), then let go
  2. flip  : a mocap "grip" welded to the top lifts it, turns it 180 deg about x, lowers it onto its feet
  3. stand : the grip lets go, the table stands on its legs
  4. lift  : the grip takes the top again and holds the table 0.3 m up (legs hang: the threads are in tension)
Every leg's depth in its socket and how far it has turned back (unscrewed) are logged.
Pass: after the screw phase every leg stays within 1 mm of the seat and turns back < 10 deg,
and the table stands upright on its four feet.

  python tests/test_flip.py [--video media/flip_check.mp4]
"""
import argparse, json, math, os, sys, time

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from g1_utter.robot import utter_only_spec
from g1_utter.thread_convex import add_convex_threads, P

ap = argparse.ArgumentParser()
ap.add_argument("--dt", type=float, default=0.001)
ap.add_argument("--video", default="")
ap.add_argument("--log", default="")
ap.add_argument("--solref", type=float, default=0.0015, help="time constant of the thread contacts")
a = ap.parse_args()

spec = utter_only_spec(); add_convex_threads(spec, solref=(a.solref, 1.0))
spec.option.timestep = a.dt
grip = spec.worldbody.add_body(name="grip", mocap=True, pos=[0, 0, 0.3])
grip.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.01, 0, 0], contype=0, conaffinity=0, rgba=[0.9, 0.2, 0.2, 0.6], group=5)
spec.add_equality(type=mujoco.mjtEq.mjEQ_WELD, name="hold", name1="grip", name2="top", objtype=mujoco.mjtObj.mjOBJ_BODY,
                  active=False, solref=[0.01, 1])
if a.video:                               # the film's light studio floor
    for t in spec.textures:
        if t.name == "grid":
            t.rgb1 = [0.70, 0.70, 0.71]; t.rgb2 = [0.66, 0.66, 0.67]
m = spec.compile(); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
top = m.body("top").id; hold = m.equality("hold").id
sid = [m.body(f"socket{k}").id for k in range(4)]
lid = [m.body(f"leg{k}").id for k in range(4)]
tip = [m.site(f"leg{k}_tip").id for k in range(4)]

# leg k above socket k, 1.5 mm outside the mouth
for k in range(4):
    ps, Rs, qs = d.xpos[sid[k]], d.xmat[sid[k]].reshape(3, 3), d.xquat[sid[k]].copy()
    adr = m.jnt_qposadr[m.joint(f"leg{k}").id]
    d.qpos[adr:adr + 3] = ps + Rs[:, 2] * (-0.0015 - (P["leg_len"] + P["collar_t"] + P["stub_len"]))
    d.qpos[adr + 3:adr + 7] = qs
mujoco.mj_forward(m, d)


def depth(k):
    zs = d.xmat[sid[k]].reshape(3, 3)[:, 2]
    return float((d.site_xpos[tip[k]] - d.xpos[sid[k]]) @ zs)


def rel_spin(k):
    zs = d.xmat[sid[k]].reshape(3, 3)[:, 2]
    v1 = np.zeros(6); v2 = np.zeros(6)
    mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, lid[k], v1, 0)
    mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, top, v2, 0)
    return float((v1[:3] - v2[:3]) @ zs)


# weld data = anchor(3), relpos(3), relquat(4), torquescale: grip and top coincide when it switches on
m.eq_data[hold, :10] = [0, 0, 0, 0, 0, 0, 1, 0, 0, 0]


def grip_at_top():
    return d.xpos[top].copy(), d.xquat[top].copy()


def quat_x(angle):
    return np.array([math.cos(angle / 2), math.sin(angle / 2), 0, 0])


T_SCREW, T_REL = 3.0, 3.5                 # screw, then let go and settle
T_GRAB = T_REL + 0.5
T_LIFT1, T_TURN, T_DOWN = T_GRAB + 1.0, T_GRAB + 3.0, T_GRAB + 4.5
T_STAND_END = T_DOWN + 2.0                # grip released at T_DOWN
T_LIFT2_END = T_STAND_END + 1.5           # re-grab, lift 0.3 m
T_END = T_LIFT2_END + 2.0                 # hold up
H_STAND = P["H"]                          # top surface height when the table stands

smooth = lambda x: (lambda y: y * y * (3 - 2 * y))(min(max(x, 0.0), 1.0))
ang = np.zeros(4); hist = []; grip0 = None; frames = []; fdepth = []
renderer = None
if a.video:
    os.environ.setdefault("MUJOCO_GL", "egl")
    m.vis.global_.offwidth, m.vis.global_.offheight = 1920, 1080
    renderer = mujoco.Renderer(m, 1080, 1920); cam = mujoco.MjvCamera()
    cam.distance = 1.75; cam.azimuth = 125; cam.elevation = -14

t0 = time.time(); phase = "screw"
for i in range(int(T_END / a.dt)):
    t = d.time
    if t < T_SCREW:
        for k in range(4):
            zs = d.xmat[sid[k]].reshape(3, 3)[:, 2]
            if i % 5 == 0:
                tau = np.clip(0.12 + 0.004 * (2 * math.pi - rel_spin(k)), -0.3, 0.3) if depth(k) < P["stub_len"] - 0.0003 else 0.0
                d.xfrc_applied[lid[k]] = np.r_[2 * zs, tau * zs]
    elif phase == "screw":
        d.xfrc_applied[:] = 0; phase = "settle"
        seated0 = [depth(k) for k in range(4)]; ang[:] = 0      # unscrew angle counted from here
    if t >= T_GRAB and grip0 is None:
        grip0 = grip_at_top(); d.mocap_pos[0], d.mocap_quat[0] = grip0
        d.eq_active[hold] = 1; phase = "flip"
    if grip0 is not None and t < T_DOWN:
        p0, q0 = grip0
        lift = 0.55 * smooth((t - T_GRAB) / (T_LIFT1 - T_GRAB))
        turn = math.pi * smooth((t - T_LIFT1) / (T_TURN - T_LIFT1))
        q = np.zeros(4); mujoco.mju_mulQuat(q, quat_x(turn), q0)
        z_up = p0[2] + lift
        z_end = H_STAND + 0.002
        z = z_up + (z_end - z_up) * smooth((t - T_TURN) / (T_DOWN - 0.1 - T_TURN))
        d.mocap_pos[0] = [p0[0], p0[1], z]; d.mocap_quat[0] = q
    if T_DOWN <= t < T_STAND_END and phase == "flip":
        d.eq_active[hold] = 0; phase = "stand"
    if t >= T_STAND_END and phase == "stand":
        grip0 = grip_at_top(); d.mocap_pos[0], d.mocap_quat[0] = grip0
        d.eq_active[hold] = 1; phase = "lift"
    if phase == "lift":
        p0, q0 = grip0
        d.mocap_pos[0] = p0 + [0, 0, 0.3 * smooth((t - T_STAND_END) / (T_LIFT2_END - T_STAND_END))]
    mujoco.mj_step(m, d)
    if phase != "screw":
        ang += np.array([rel_spin(k) for k in range(4)]) * a.dt
    if i % 20 == 0:
        R = d.xmat[top].reshape(3, 3)
        hist.append(dict(t=round(d.time, 3), phase=phase, depth_mm=[round(1000 * depth(k), 3) for k in range(4)],
                         unscrew_deg=[round(-math.degrees(x), 2) for x in ang], top_up=round(float(R[2, 2]), 4),
                         top_z=round(float(d.xpos[top][2]), 4)))
    if renderer is not None and d.time >= T_REL and i % 33 == 0:      # from the hand-off on: 30 fps, real time
        cam.lookat[:] = d.xpos[top] + [0, 0, 0.05]
        renderer.update_scene(d, cam); frames.append(renderer.render().copy())
        fdepth.append([round(1000 * depth(k), 2) for k in range(4)])
    if i % 1000 == 999:
        h = hist[-1]
        print(f"t {h['t']:5.1f} {h['phase']:6s} depth mm {h['depth_mm']} unscrew deg {h['unscrew_deg']} top_up {h['top_up']:+.3f} z {h['top_z']:.3f}", flush=True)

after = [h for h in hist if h["phase"] != "screw"]
seat = 1000 * P["stub_len"]
min_depth = [min(h["depth_mm"][k] for h in after) for k in range(4)]
max_unscrew = [max(abs(h["unscrew_deg"][k]) for h in after) for k in range(4)]
stand = [h for h in hist if h["phase"] == "stand"][-1]
ok_legs = all(x > seat - 1.0 for x in min_depth) and all(x < 10 for x in max_unscrew)
ok_stand = stand["top_up"] > 0.99 and abs(stand["top_z"] - (P["H"] - 0.0)) < 0.02
print(json.dumps(dict(seat_mm=seat, min_depth_mm=min_depth, max_unscrew_deg=max_unscrew,
                      stand_top_up=stand["top_up"], stand_top_z=stand["top_z"], legs_ok=ok_legs, stand_ok=ok_stand,
                      pass_=ok_legs and ok_stand, wall_s=round(time.time() - t0, 1))))
if a.log:
    json.dump(dict(hist=hist, frame_depth_mm=fdepth, frame_t0=T_REL, seat_mm=seat), open(a.log, "w"))
if frames:
    import subprocess
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1920x1080", "-r", "30",
                           "-i", "-", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", a.video], stdin=subprocess.PIPE)
    for f in frames:
        ff.stdin.write(f.tobytes())
    ff.stdin.close(); ff.wait()
sys.stdout.flush(); os._exit(0 if (ok_legs and ok_stand) else 1)
