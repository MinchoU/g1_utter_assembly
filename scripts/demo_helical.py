"""Scripted check of the helical coupling: a floating 'hand' (mocap weld) carries each
leg over a socket and lowers it until the thread catches, then lets go and twists the
leg with a speed-limited torque about the socket axis until it seats. Physics only;
no humanoid. Writes demo.mp4 and demo_log.json."""
import os, sys, json; os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np, mujoco, subprocess, shutil
from PIL import Image, ImageDraw, ImageFont
import tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from g1_utter.helical import Helical, P, quat_mul, set_weld_relpose, ASSETS

MEDIA = os.path.join(ROOT, "media"); os.makedirs(MEDIA, exist_ok=True)
OUT = tempfile.mkdtemp(prefix="utter_demo_")
m = mujoco.MjModel.from_xml_path(os.path.join(ASSETS, "scene_demo.xml")); d = mujoco.MjData(m)
H = Helical(m); hand = m.body("hand").id; mid = m.body_mocapid[hand]
grip = [m.equality(f"grip{k}").id for k in range(4)]
leg_tip = P["leg_len"] + P["collar_t"] + P["stub_len"]
DT = m.opt.timestep; FPS = 30; SUB = int(round(1 / (FPS * DT)))
r = mujoco.Renderer(m, 720, 1280); cam = mujoco.MjvCamera()
cam.lookat[:] = [-0.02, 0.08, 0.16]; cam.distance = 1.55; cam.azimuth = 128; cam.elevation = -30
def _font(name, size):
    try: return ImageFont.truetype(name, size)
    except OSError: return ImageFont.load_default(size)
fb = _font("DejaVuSans-Bold.ttf", 26); fs = _font("DejaVuSans.ttf", 19)
frame = [0]; caption = ["", ""]; trace = []

def shot():
    r.update_scene(d, cam); im = Image.fromarray(r.render()); dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, 1280, 84], fill=(255, 255, 255))
    dr.text((24, 10), caption[0], fill=(11, 11, 16), font=fb); dr.text((24, 48), caption[1], fill=(90, 96, 104), font=fs)
    y = 100
    for k in range(4):
        if k in H.engaged:
            s = f"socket {k}: leg {H.engaged[k]}  depth {H.depth(d,k)*1000:5.1f}/{P['travel']*1000:.0f} mm  turns {H.turns(d,k):4.2f}" + ("  SEATED" if H.seated(d, k) else "")
        else:
            s = f"socket {k}: free"
        dr.text((24, y), s, fill=(0, 120, 70) if k in H.engaged else (120, 124, 130), font=fs); y += 26
    im.save(f"{OUT}/{frame[0]:05d}.png"); frame[0] += 1

def sim(n, ctrl=None):
    for i in range(n):
        if ctrl: ctrl()
        mujoco.mj_step(m, d); H.step(d)
        if i % SUB == 0: shot()

def leg_pose_for(tip_world, yaw):
    """leg frame with +z pointing world -z (stub down), stub tip at tip_world."""
    q = quat_mul(np.array([np.cos(yaw/2), 0, 0, np.sin(yaw/2)]), np.array([0., 1., 0., 0.]))
    R = np.zeros(9); mujoco.mju_quat2Mat(R, q); R = R.reshape(3, 3)
    return tip_world - R @ np.array([0, 0, leg_tip]), q

def slerp(a, b, t):
    if a @ b < 0: b = -b
    c = np.clip(a @ b, -1, 1)
    if c > 0.9995: q = a + t * (b - a); return q / np.linalg.norm(q)
    th = np.arccos(c); return (np.sin((1 - t) * th) * a + np.sin(t * th) * b) / np.sin(th)

def move_hand(p1, q1, secs):
    p0, q0 = d.mocap_pos[mid].copy(), d.mocap_quat[mid].copy(); n = int(secs / DT); i = [0]
    def c():
        t = 0.5 - 0.5 * np.cos(np.pi * min(1, i[0] / n)); i[0] += 1
        d.mocap_pos[mid] = p0 + (p1 - p0) * t; d.mocap_quat[mid] = slerp(q0, q1, t)
    sim(n, c)

log = []
mujoco.mj_forward(m, d); caption[:] = ["UTTER: helical coupling check", "parts settle"]; sim(int(0.5 / DT))
order = [(0, 0), (1, 1), (2, 2), (3, 3)]       # (leg, socket)
for j, k in order:
    # grip: hand at the leg's current pose
    d.mocap_pos[mid] = d.xpos[H.leg[j]]; d.mocap_quat[mid] = d.xquat[H.leg[j]]; mujoco.mj_kinematics(m, d)
    set_weld_relpose(m, d, grip[j], hand, H.leg[j]); d.eq_active[grip[j]] = 1
    caption[:] = [f"leg {j} -> socket {k}: carry", "floating hand (mocap weld), stub pointing down"]
    move_hand(d.mocap_pos[mid] + [0, 0, 0.30], d.mocap_quat[mid], 0.6)
    s = d.xpos[H.sock[k]].copy(); axis = d.xmat[H.sock[k]].reshape(3, 3)[:, 2]
    p_pre, q_pre = leg_pose_for(s - axis * 0.03, 0.3 * j)
    move_hand(p_pre, q_pre, 1.2)
    caption[:] = [f"leg {j} -> socket {k}: lower until the thread catches", "catch: tilt < 6 deg, offset < 2.5 mm, tip 0-4 mm inside the mouth"]
    p_in, _ = leg_pose_for(s + axis * 0.003, 0.3 * j)
    n = int(0.8 / DT); p0 = d.mocap_pos[mid].copy(); i = [0]
    def lower():
        t = min(1, i[0] / n); i[0] += 1; d.mocap_pos[mid] = p0 + (p_in - p0) * t
    for _ in range(n):
        lower(); mujoco.mj_step(m, d); H.step(d)
        if _ % SUB == 0: shot()
        if k in H.engaged: break
    d.eq_active[grip[j]] = 0                         # hand lets go
    ok = k in H.engaged
    log.append(dict(leg=j, socket=k, caught=ok, t=round(d.time, 3)))
    if not ok:
        caption[:] = [f"leg {j}: thread did not catch", ""]; sim(int(0.5 / DT)); continue
    caption[:] = [f"leg {j} -> socket {k}: twist (right-hand thread, pitch {P['pitch']*1000:.1f} mm)",
                  "hand released; speed-limited torque about the socket axis, 1 turn/s"]
    axis_w = lambda: d.xmat[H.sock[k]].reshape(3, 3)[:, 2]
    t0 = d.time
    def twist():
        w = d.qvel[H.v_hi[k]]; tau = float(np.clip(0.05 * (2 * np.pi - w), -0.6, 0.6))
        d.xfrc_applied[H.leg[j], 3:] = tau * axis_w()
    while not H.seated(d, k) and d.time - t0 < 10:
        twist(); mujoco.mj_step(m, d); H.step(d)
        if int(round(d.time / DT)) % SUB == 0: shot()
    d.xfrc_applied[H.leg[j]] = 0
    log[-1].update(seated=bool(H.seated(d, k)), twist_s=round(d.time - t0, 2), turns=round(H.turns(d, k), 2),
                   depth_mm=round(H.depth(d, k) * 1000, 2))
    caption[:] = [f"leg {j} seated" if H.seated(d, k) else f"leg {j} not seated", ""]; sim(int(0.3 / DT))
caption[:] = ["all legs in: flip check", "lift the table by one leg and hold (do the legs stay?)"]
# lift by leg 0 foot to check the joints carry load
j = 0; d.mocap_pos[mid] = d.xpos[H.leg[j]]; d.mocap_quat[mid] = d.xquat[H.leg[j]]; mujoco.mj_kinematics(m, d)
set_weld_relpose(m, d, grip[j], hand, H.leg[j]); d.eq_active[grip[j]] = 1
move_hand(d.mocap_pos[mid] + [0, 0, 0.25], d.mocap_quat[mid], 1.0); sim(int(1.0 / DT))
held = {k: bool(H.seated(d, k)) for k in range(4)}
log.append(dict(lift_check=held, top_z=round(float(d.xpos[m.body("top").id][2]), 3)))
r.close()
json.dump(dict(log=log, events=H.log), open(os.path.join(MEDIA, "helical_demo_log.json"), "w"), indent=1, default=str)
subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(FPS), "-i", f"{OUT}/%05d.png", "-c:v", "libx264",
                "-pix_fmt", "yuv420p", "-crf", "22", "-movflags", "+faststart", os.path.join(MEDIA, "helical_demo.mp4")], check=True)
shutil.rmtree(OUT)
print(json.dumps(log, indent=1)); print("frames", frame[0])
