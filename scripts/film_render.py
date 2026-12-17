"""Render the footage of the convex-thread film from a film_record.py recording (CPU, offscreen GL).

Clips (mp4, 1920x1080, 30 fps) written to --out:
  align.mp4   leg lifts off the floor, turns upright, lines up over the socket (kinematic, then hands to the recording)
  full.mp4    the recorded screw-in begins, camera pushes in (normal visuals)
  cut.mp4     same camera path, near half of the boss cut away: smooth visual threads interleaving
  coll.mp4    same frames, collision geometry: the convex thread pieces (alternating colours), core cylinder
  grid.mp4    4x4 worlds of the batch, real time
and timing.json (film time -> sim time map, per-tile depth, seated count over all worlds) for the overlays.

  MUJOCO_GL=egl python scripts/film_render.py --rec runs/film/rec.npz --out runs/film/clips
Software GL on a GPU box: __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
"""
import argparse, json, math, os, shutil, subprocess, sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

W, H, FPS = 1920, 1080, 30
try:
    FFMPEG = shutil.which("ffmpeg") or __import__("imageio_ffmpeg").get_ffmpeg_exe()
except ImportError:
    FFMPEG = "ffmpeg"
HERO = 0                                    # recorded world shown in close-up (socket 0, leg 1, yaw 0)
AZ_CUT = 145.0                              # camera azimuth of the section shots (outside the table corner)

# film timeline (seconds); clips overlap where the film cross-fades
T_ALIGN = (0.0, 6.0)
T_FULL = (6.0, 13.0)
T_CUT = (11.0, 28.0)
T_COLL = (18.0, 28.0)
T_GRID = (27.0, 38.0)
SCREW = (6.0, 26.5)                         # film span over which the hero leg goes from the mouth to the seat
HSOCK = 0                                   # socket of the hero world (set from the recording)
SCENE = None                                # G1 scene xml (film_hero_g1.py recording) or None: UTTER on the floor


# ---------------------------------------------------------------- model
def build_model():
    import mujoco
    from g1_utter.robot import utter_only_spec
    from g1_utter.thread_convex import add_convex_threads, P
    from g1_utter.thread_visual import male_stub, female_sleeve

    if SCENE:                               # the full G1 scene: the top lies upside down on the work table
        spec = mujoco.MjSpec.from_file(SCENE)
        m0 = spec.compile(); d0 = mujoco.MjData(m0)
        mujoco.mj_resetDataKeyframe(m0, d0, m0.key("home").id); mujoco.mj_forward(m0, d0)
        Rt = d0.xmat[m0.body("top").id].reshape(3, 3)
        az = math.radians(AZ_CUT); v = Rt.T @ [math.cos(az), math.sin(az), 0]
        keep_c = math.atan2(v[1], v[0])
    else:
        spec = utter_only_spec(); add_convex_threads(spec)
        keep_c = -math.radians(AZ_CUT)      # top frame: kept (far) half is centred here (top is flipped about x)
    spec.visual.global_.offwidth = W; spec.visual.global_.offheight = H
    spec.visual.quality.shadowsize = 4096
    for t in spec.textures:                 # a light studio floor instead of the dark checker
        if t.name == "grid":
            t.rgb1 = [0.70, 0.70, 0.71]; t.rgb2 = [0.66, 0.66, 0.67]
    L = P["sock_depth"]; zb = -P["boss_h"]; h_solid = -P["plate_t"] - (zb + L)
    far = (keep_c - math.pi / 2, keep_c + math.pi / 2)
    near = (keep_c + math.pi / 2, keep_c + 3 * math.pi / 2)

    def mesh(name, VF):
        V, F = VF
        spec.add_mesh(name=name, uservert=V.flatten().tolist(), userface=F.flatten().tolist())

    mesh("vis_male", male_stub())
    for tag, rng in (("far", far), ("near", near)):
        mesh(f"vis_sleeve_{tag}", female_sleeve(theta_range=rng))
        th = np.linspace(rng[0], rng[1], 73)
        mesh(f"vis_cap_{tag}", _half_cyl(P["boss_r"], h_solid, th))
    wood = [0.80, 0.66, 0.48, 1]; steel = [0.80, 0.80, 0.78, 1]
    vis = dict(group=1, contype=0, conaffinity=0, mass=0, type=mujoco.mjtGeom.mjGEOM_MESH)
    top = spec.body("top")
    for k in range(4):
        sp = np.array(spec.body(f"socket{k}").pos)
        for tag in ("far", "near"):
            top.add_geom(name=f"vis_sleeve{k}_{tag}", meshname=f"vis_sleeve_{tag}", pos=sp.tolist(), rgba=wood, **vis)
            top.add_geom(name=f"vis_cap{k}_{tag}", meshname=f"vis_cap_{tag}", pos=(sp + [0, 0, L]).tolist(), rgba=wood, **vis)
    z_stub = P["leg_len"] + P["collar_t"]
    for j in range(4):
        spec.body(f"leg{j}").add_geom(name=f"vis_male{j}", meshname="vis_male", pos=[0, 0, z_stub], rgba=steel, **vis)
    m = spec.compile()
    return m, _layers(m, P, keep_c)


def _half_cyl(r, h, th):
    n = len(th)
    V = [[r * math.cos(t), r * math.sin(t), z] for z in (0.0, h) for t in th] + [[0, 0, 0], [0, 0, h]]
    F = []
    for j in range(n - 1):
        a, b, c, d = j, j + 1, n + j, n + j + 1
        F += [(a, b, d), (a, d, c)]                      # curved wall
        F += [(2 * n, b, a), (2 * n + 1, c, d)]          # bottom and top fans
    F += [(0, 2 * n + 1, 2 * n), (0, n, 2 * n + 1)]      # cut face at th[0]
    F += [(n - 1, 2 * n + 1, n + n - 1), (n - 1, 2 * n, 2 * n + 1)]  # cut face at th[-1]
    return np.array(V), np.array(F)


def _layers(m, P, keep_c):
    """Per-mode rgba tables and geom-group masks."""
    import mujoco
    name = lambda g: m.geom(g).name
    top = m.body("top").id
    base = m.geom_rgba.copy()
    sock = []
    for k in range(4):
        b = m.body(f"socket{k}").id
        sock.append(m.body_pos[b])
    is_boss = np.zeros(m.ngeom, bool)
    for g in range(m.ngeom):
        if m.geom_bodyid[g] != top or name(g).startswith(("vis_", "sock")):
            continue
        p = m.geom_pos[g]
        if any(np.hypot(*(p[:2] - s[:2])) < P["boss_r"] + 0.002 for s in sock) and p[2] < -P["plate_t"] + 1e-4:
            is_boss[g] = True
    old_vis = np.array([m.geom_dataid[g] >= 0 and m.mesh(m.geom_dataid[g]).name in ("leg_thread", "socket_thread")
                        for g in range(m.ngeom)])
    full, cut, coll = base.copy(), base.copy(), base.copy()
    for g in np.where(is_boss | old_vis)[0]:
        full[g, 3] = cut[g, 3] = 0
    for k in range(4):
        cut[m.geom(f"vis_sleeve{k}_near").id, 3] = 0 if k == HSOCK else 1
        cut[m.geom(f"vis_cap{k}_near").id, 3] = 0 if k == HSOCK else 1
    # collision layer: thread pieces in alternating tones, the core cylinder, ghosted context
    for g in range(m.ngeom):
        n = name(g)
        if n.startswith("vis_") or old_vis[g]:
            coll[g, 3] = 0
        elif n.startswith("leg") and "_thr" in n:
            i = int(n.split("_thr")[1]); coll[g] = [0.20, 0.47, 0.86, 1] if i % 2 else [0.45, 0.68, 0.98, 1]
        elif n.startswith("sock") and "_thr" in n:
            i = int(n.split("_thr")[1]); k = int(n[4])
            q = m.geom_quat[g]; th = 2 * math.atan2(q[3], q[0])
            near = math.cos(th - keep_c) < 0
            coll[g] = [0.90, 0.45, 0.18, 1] if i % 2 else [0.98, 0.66, 0.36, 1]
            if k == HSOCK and near:
                coll[g, 3] = 0
        elif n.endswith("_stub"):
            coll[g] = [0.62, 0.64, 0.70, 1]
        elif is_boss[g]:
            p = m.geom_pos[g] - sock[HSOCK]
            near0 = np.hypot(*p[:2]) < P["boss_r"] + 0.002 and math.cos(math.atan2(p[1], p[0]) - keep_c) < 0
            coll[g] = [0.80, 0.66, 0.48, 0.0 if near0 else 0.22]
        else:
            coll[g, 3] = min(coll[g, 3], 0.18)
    return dict(full=full, cut=cut, coll=coll)


# ---------------------------------------------------------------- motion
def smooth(x):
    x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)


def slerp(q0, q1, t):
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    if np.dot(q0, q1) < 0: q1 = -q1
    c = np.clip(np.dot(q0, q1), -1, 1); a = math.acos(c)
    if a < 1e-6: return q0
    return (math.sin((1 - t) * a) * q0 + math.sin(t * a) * q1) / math.sin(a)


class Rec:
    def __init__(self, path):
        z = np.load(path, allow_pickle=True)
        self.q, self.t, self.depth = z["qpos"], z["t"], z["depth"]
        self.pairs = z["pairs"]; self.bench = json.loads(str(z["bench"]))
        self.turns = z["turns"]
        d0 = self.depth[:, HERO]
        from g1_utter.thread_convex import P
        seat = np.argmax(d0 > P["stub_len"] - 0.0003)
        self.t_seat = float(self.t[seat]) if d0[seat] > P["stub_len"] - 0.0003 else float(self.t[-1])

    def qpos(self, w, ts, m):
        """qpos of world w at sim time ts (lerp positions, slerp free-joint quats)."""
        i = np.clip(np.searchsorted(self.t, ts) - 1, 0, len(self.t) - 2)
        f = float(np.clip((ts - self.t[i]) / (self.t[i + 1] - self.t[i]), 0, 1))
        a, b = self.q[i, w], self.q[i + 1, w]
        q = (1 - f) * a + f * b
        for jn in range(m.njnt):
            if m.jnt_type[jn] == 0:
                adr = m.jnt_qposadr[jn]
                q[adr + 3:adr + 7] = slerp(a[adr + 3:adr + 7], b[adr + 3:adr + 7], f)
        return q


def film_to_sim(tf, rec):
    """Hero sim time at film time tf: 0 before SCREW, linear slow motion over it, then hold."""
    u = (tf - SCREW[0]) / (SCREW[1] - SCREW[0])
    return float(np.clip(u, 0, 1)) * (rec.t_seat + 0.25)


# ---------------------------------------------------------------- cameras
def lerp_cam(keys, tf):
    ts = [k[0] for k in keys]
    i = int(np.clip(np.searchsorted(ts, tf) - 1, 0, len(keys) - 2))
    u = smooth((tf - ts[i]) / max(ts[i + 1] - ts[i], 1e-9))
    a, b = np.array(keys[i][1], float), np.array(keys[i + 1][1], float)
    return a + (b - a) * u


def camera(tf, mouth, wide_center):
    # (lookat xyz, distance, azimuth, elevation)
    lx, ly, lz = mouth
    cx, cy, cz = wide_center
    if SCENE:                               # G1 at the work table, then into the socket
        a = AZ_CUT
        keys = [
            (0.0, [cx, cy, cz, 2.9, a - 70, -22]),
            (3.0, [cx, cy, cz, 2.4, a - 40, -24]),
            (6.0, [lx, ly, lz + 0.05, 0.55, a - 3, -16]),
            (9.0, [lx, ly, lz + 0.01, 0.20, a - 1, -10]),
            (12.0, [lx, ly, lz - 0.012, 0.125, a, -12]),
            (20.0, [lx, ly, lz - 0.012, 0.115, a, -10]),
            (28.0, [lx, ly, lz - 0.014, 0.14, a, -16]),
        ]
        return lerp_cam(keys, tf)
    keys = [
        (0.0, [cx, cy, 0.12, 1.55, 120, -26]),
        (4.0, [(cx + lx) / 2, (cy + ly) / 2, 0.20, 1.10, 135, -22]),
        (6.0, [lx, ly, lz + 0.05, 0.55, 142, -16]),
        (9.0, [lx, ly, lz + 0.01, 0.20, 144, -10]),
        (12.0, [lx, ly, lz - 0.012, 0.125, 145, -12]),
        (20.0, [lx, ly, lz - 0.012, 0.115, 145, -10]),
        (28.0, [lx, ly, lz - 0.014, 0.14, 145, -16]),
    ]
    return lerp_cam(keys, tf)


# ---------------------------------------------------------------- worker
_G = {}


def _init(rec_path, rec_arr_path=None):
    import mujoco
    if rec_arr_path:
        _G["rec_arr"] = Rec(rec_arr_path)
    global HSOCK
    HSOCK = int(np.load(rec_path)["pairs"][HERO][0])
    m, layers = build_model()
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, H, W)
    rec = Rec(rec_path)
    mujoco.mj_forward(m, d)
    q_floor = d.qpos.copy()
    if SCENE:
        q_floor = np.load(rec_path)["q0"]
    k, j = rec.pairs[HERO]
    q_start = rec.qpos(HERO, 0.0, m)
    d.qpos[:] = q_start; mujoco.mj_forward(m, d)
    mouth = d.xpos[m.body(f"socket{k}").id].copy()
    wide = d.xpos[m.body("top").id].copy()
    if SCENE:                               # frame the G1 and the table together
        wide = 0.5 * (d.xpos[m.body("pelvis").id] + wide); wide[2] = 0.75
    _G["mouth_arr"] = mouth
    _G.update(m=m, d=d, r=r, rec=rec, layers=layers, q_floor=q_floor, q_start=q_start, mouth=mouth, wide=wide,
              leg_adr=m.jnt_qposadr[m.joint(f"leg{j}").id], small=None)


def _align_qpos(tf):
    """Kinematic approach of the hero leg: floor -> upright above the socket -> the recorded start."""
    g = _G; a = g["leg_adr"]
    q = g["q_start"].copy()
    p0, q0 = g["q_floor"][a:a + 3], g["q_floor"][a + 3:a + 7]
    p3, q3 = g["q_start"][a:a + 3], g["q_start"][a + 3:a + 7]
    p1 = p0 + [0, 0, 0.45]
    p2 = p3 + [0, 0, 0.10]
    # a quarter turn of extra yaw that unwinds on the way down reads as "lining up the thread"
    qy = np.array([math.cos(0.8), 0, 0, math.sin(0.8)])
    q2 = np.zeros(4); import mujoco; mujoco.mju_mulQuat(q2, q3, qy)
    if tf < 2.0:
        u = smooth(tf / 2.0); p = p0 + (p1 - p0) * u; qq = slerp(q0, q2, u * 0.7)
    elif tf < 4.5:
        u = smooth((tf - 2.0) / 2.5); p = p1 + (p2 - p1) * u; qq = slerp(slerp(q0, q2, 0.7), q2, u)
    else:
        u = smooth((tf - 4.5) / 1.5); p = p2 + (p3 - p2) * u; qq = slerp(q2, q3, u)
    q[a:a + 3] = p; q[a + 3:a + 7] = qq
    return q


def _frame(job):
    import mujoco
    clip, idx, tf = job
    g = _G; m, d, r, rec = g["m"], g["d"], g["r"], g["rec"]
    if clip == "grid":
        return _grid_frame(idx, tf)
    if clip == "array":
        return _array_frame(idx, tf)
    if clip == "align":
        d.qpos[:] = _align_qpos(tf)
    else:
        d.qpos[:] = rec.qpos(HERO, film_to_sim(tf, rec), m)
    mujoco.mj_forward(m, d)
    m.geom_rgba[:] = g["layers"]["full" if clip in ("align", "full") else clip]
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = [1, 1, 1, 1 if clip == "coll" else 0, 0, 0]
    cam = mujoco.MjvCamera()
    c = camera(tf, g["mouth"], g["wide"])
    cam.lookat[:] = c[:3]; cam.distance, cam.azimuth, cam.elevation = c[3], c[4], c[5]
    r.update_scene(d, cam, opt)
    return r.render().copy()


def _grid_frame(idx, tf):
    import mujoco
    g = _G; m, d, rec = g["m"], g["d"], g["rec"]
    if g["small"] is None:
        g["small"] = mujoco.Renderer(m, H // 4, W // 4)
    r = g["small"]
    ts = float(np.clip((tf - T_GRID[0]) * 0.45, 0, rec.t[-1]))       # 0.45x real time
    out = np.zeros((H, W, 3), np.uint8)
    m.geom_rgba[:] = g["layers"]["full"]
    opt = mujoco.MjvOption(); opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
    for w in range(16):
        d.qpos[:] = rec.qpos(w, ts, m); mujoco.mj_forward(m, d)
        k = rec.pairs[w][0]
        cam = mujoco.MjvCamera()
        cam.lookat[:] = d.xpos[m.body(f"socket{k}").id] + [0, 0, 0.03]
        cam.distance = 0.30; cam.azimuth = 120 + 37 * w; cam.elevation = -18
        r.update_scene(d, cam, opt)
        r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0     # tiles are small; shadow maps dominate CPU GL time
        y, x = divmod(w, 4)
        out[y * (H // 4):(y + 1) * (H // 4), x * (W // 4):(x + 1) * (W // 4)] = r.render()
    return out


# ---------------------------------------------------------------- the whole batch, one camera
ARR_SIDE = 32
ARR_DX, ARR_DY = 1.0, 1.1                    # spacing of the worlds on the floor (m)
ARR_SPEED = 0.5                              # sim seconds per film second


def build_array_model(n):
    """All n recorded worlds side by side in one scene, written as plain MJCF (render only).

    Geoms are read from the compiled single-world film model: boss rings become one cylinder,
    thread pieces and thread visuals are left out (too small to see from the batch view).
    """
    import mujoco
    from g1_utter.robot import utter_only_spec
    from g1_utter.thread_convex import add_convex_threads, P
    sp = utter_only_spec(); add_convex_threads(sp)
    m0 = sp.compile()
    tname = {0: "plane", 2: "sphere", 3: "capsule", 4: "ellipsoid", 5: "cylinder", 6: "box", 7: "mesh"}
    sock = [m0.body_pos[m0.body(f"socket{k}").id] for k in range(4)]
    meshes = {}
    bodies = {}
    for bname in ["top"] + [f"leg{j}" for j in range(4)]:
        bid = m0.body(bname).id
        gs = []
        for g in range(m0.ngeom):
            if m0.geom_bodyid[g] != bid:
                continue
            gn = m0.geom(g).name
            typ = int(m0.geom_type[g])
            mesh = m0.mesh(m0.geom_dataid[g]).name if typ == 7 else ""
            pos = m0.geom_pos[g]
            if "_thr" in gn or mesh in ("leg_thread", "socket_thread"):
                continue
            if bname == "top" and typ == 6 and any(np.hypot(*(pos[:2] - c[:2])) < P["boss_r"] for c in sock):
                continue
            if typ == 7:
                meshes[mesh] = m0.mesh_vert[m0.mesh_vertadr[m0.geom_dataid[g]]:][:m0.mesh_vertnum[m0.geom_dataid[g]]]
                # compiled mesh verts are in the mesh frame; geom pos/quat already include the offset
            rgba = m0.geom_rgba[g]
            attr = f'type="{tname[typ]}" pos="{pos[0]:.5f} {pos[1]:.5f} {pos[2]:.5f}" quat="{" ".join(f"{x:.6f}" for x in m0.geom_quat[g])}" rgba="{" ".join(f"{x:.3f}" for x in rgba)}"'
            attr += f' mesh="{mesh}"' if typ == 7 else f' size="{" ".join(f"{x:.5f}" for x in m0.geom_size[g])}"'
            gs.append(f"<geom {attr}/>")
        if bname == "top":
            for c in sock:
                gs.append(f'<geom type="cylinder" size="{P["boss_r"]} {P["sock_depth"] / 2}" pos="{c[0]:.5f} {c[1]:.5f} {c[2] + P["sock_depth"] / 2:.5f}" rgba="0.80 0.66 0.48 1"/>')
        bodies[bname] = "".join(gs)
    mesh_xml = "".join(f'<mesh name="{k}" vertex="{" ".join(f"{x:.5f}" for x in v.reshape(-1))}"/>' for k, v in meshes.items())
    offs = np.array([[(w % ARR_SIDE) * ARR_DX, (w // ARR_SIDE) * ARR_DY, 0.0] for w in range(n)])
    world = []
    for w in range(n):
        for b, xml in bodies.items():
            world.append(f'<body name="w{w}_{b}"><freejoint name="w{w}_{b}"/><inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>{xml}</body>')
    X, Y = ARR_SIDE * ARR_DX, ARR_SIDE * ARR_DY
    xml = f"""<mujoco><option><flag contact="disable" gravity="disable"/></option>
<visual><global offwidth="{W}" offheight="{H}"/><quality shadowsize="8192"/><map znear="0.002" zfar="200"/>
<headlight ambient="0.42 0.42 0.42" diffuse="0.45 0.45 0.45"/></visual>
<asset><texture name="sky" type="skybox" builtin="gradient" rgb1="0.93 0.94 0.96" rgb2="0.74 0.77 0.82" width="256" height="256"/>
<texture name="grid" type="2d" builtin="checker" rgb1="0.70 0.70 0.71" rgb2="0.66 0.66 0.67" width="512" height="512"/>
<material name="floor" texture="grid" texrepeat="{int(X)} {int(Y)}" reflectance="0.03"/>{mesh_xml}</asset>
<worldbody><light pos="{X / 2} {Y / 2 - 6} 25" dir="0 0.25 -1" diffuse="0.55 0.55 0.55" castshadow="false"/>
<geom name="floor" type="plane" pos="{X / 2 - 0.5} {Y / 2 - 0.5} 0" size="{X} {Y} 0.1" material="floor"/>{"".join(world)}</worldbody></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    names = ["top"] + [f"leg{j}" for j in range(4)]
    idx = np.zeros((n, 35), int)
    for w in range(n):
        for k, b in enumerate(names):
            a_ = m.jnt_qposadr[m.joint(f"w{w}_{b}").id]
            idx[w, 7 * k:7 * k + 7] = np.arange(a_, a_ + 7)
    return m, idx, offs


def _array_frame(idx_frame, tf):
    import mujoco
    g = _G
    if "arr" not in g:
        m, idx, offs = build_array_model(g["rec_arr"].q.shape[1])
        g["arr"] = (m, mujoco.MjData(m), mujoco.Renderer(m, H, W, max_geom=80000), idx, offs)
    m, d, r, idx, offs = g["arr"]
    rec = g["rec_arr"]
    ts = float(np.clip((tf - T_GRID[0]) * ARR_SPEED, 0, rec.t[-1]))
    i = int(np.clip(np.searchsorted(rec.t, ts) - 1, 0, len(rec.t) - 2))
    f = float(np.clip((ts - rec.t[i]) / (rec.t[i + 1] - rec.t[i]), 0, 1))
    Q = (1 - f) * rec.q[i] + f * rec.q[i + 1]          # (n, 35); quats renormalised below
    for b in range(5):
        q = Q[:, 7 * b + 3:7 * b + 7]; Q[:, 7 * b + 3:7 * b + 7] = q / np.linalg.norm(q, axis=1, keepdims=True)
        Q[:, 7 * b:7 * b + 3] += offs
    d.qpos[idx.reshape(-1)] = Q.reshape(-1)
    mujoco.mj_kinematics(m, d)
    # pull back from world 0's corner socket to the whole batch
    u = smooth((tf - T_GRID[0] - 0.8) / 7.5)
    near = np.array(g["mouth_arr"])
    far = np.array([(ARR_SIDE - 1) * ARR_DX / 2, (ARR_SIDE - 1) * ARR_DY / 2, 0.0])
    dist = math.exp(math.log(0.9) + (math.log(30.0) - math.log(0.9)) * u)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = near + (far - near) * smooth((tf - T_GRID[0] - 0.8) / 6.0)
    cam.distance = dist; cam.azimuth = 135 - 20 * u; cam.elevation = -18 - 22 * u
    opt = mujoco.MjvOption(); opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
    r.update_scene(d, cam, opt)
    return r.render().copy()


# ---------------------------------------------------------------- main
def write_clip(pool, clip, span, out):
    n = int(round((span[1] - span[0]) * FPS))
    jobs = [(clip, i, span[0] + i / FPS) for i in range(n)]
    path = os.path.join(out, f"{clip}.mp4")
    ff = subprocess.Popen([FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "16",
                           "-pix_fmt", "yuv420p", "-movflags", "+faststart", path], stdin=subprocess.PIPE)
    for k, img in enumerate(pool.imap(_frame, jobs, chunksize=4)):
        ff.stdin.write(img.tobytes())
        if k % 60 == 0:
            print(f"{clip} {k}/{n}", flush=True)
    ff.stdin.close(); ff.wait()
    print("wrote", path, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rec", required=True)
    ap.add_argument("--out", default="runs/film/clips")
    ap.add_argument("--clips", default="align,full,cut,coll,array")
    ap.add_argument("--rec_array", help="recording with qpos of every world (film_record.py --keep N)")
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--g1", action="store_true", help="--rec is a film_hero_g1.py recording: render in the G1 scene")
    ap.add_argument("--scene", help="override the scene xml path stored in the --g1 recording")
    ap.add_argument("--az", type=float, help="camera azimuth of the section shots (default AZ_CUT)")
    ap.add_argument("--still", type=float, nargs="*", help="render single frames at these film times instead")
    a = ap.parse_args()
    global SCENE, AZ_CUT
    if a.g1:
        SCENE = a.scene or str(np.load(a.rec)["scene"])
    if a.az is not None:
        AZ_CUT = a.az
    os.makedirs(a.out, exist_ok=True)
    rec = Rec(a.rec)
    spans = dict(align=T_ALIGN, full=T_FULL, cut=T_CUT, coll=T_COLL, grid=T_GRID, array=T_GRID)
    if a.still:
        _init(a.rec, a.rec_array)
        from PIL import Image
        for clip in a.clips.split(","):
            for tf in a.still:
                Image.fromarray(_frame((clip, 0, tf))).save(os.path.join(a.out, f"still_{clip}_{tf:05.1f}.png"))
        return
    # overlay data: hero depth/turns per film frame, per-tile depth and the seated count in the grid
    from g1_utter.thread_convex import P
    seat = P["stub_len"] - 0.0015
    tf = np.arange(0, T_GRID[1], 1 / FPS)
    ts = np.array([film_to_sim(x, rec) for x in tf])
    hero_depth = np.interp(ts, rec.t, rec.depth[:, HERO]) * 1000
    hero_turns = np.interp(ts, rec.t, rec.turns[:, HERO])
    gt = np.arange(0, T_GRID[1] - T_GRID[0], 1 / FPS) * 0.45
    tile = [np.round(np.interp(gt, rec.t, rec.depth[:, w]) * 1000, 2).tolist() for w in range(min(16, rec.depth.shape[1]))]
    seated = [int((np.array([np.interp(x, rec.t, rec.depth[:, w]) for w in range(rec.depth.shape[1])]) > seat).sum())
              for x in gt[::3]]
    json.dump(dict(fps=FPS, hero_depth_mm=np.round(hero_depth, 2).tolist(), hero_turns=np.round(hero_turns, 3).tolist(),
                   t_seat=rec.t_seat, tile_depth_mm=tile, seated_every3=seated, nworld=int(rec.depth.shape[1]),
                   pairs=rec.pairs[:16].tolist(), bench=rec.bench, spans=spans, screw=SCREW, seat_mm=seat * 1000),
              open(os.path.join(a.out, "timing.json"), "w"))
    if a.rec_array:                         # the batch scene: seated count over the same recording it shows
        ra = Rec(a.rec_array)
        ga = np.arange(0, T_GRID[1] - T_GRID[0], 1 / FPS) * ARR_SPEED
        T_ = json.load(open(os.path.join(a.out, "timing.json")))
        T_["seated_every3"] = [int((np.array([np.interp(x, ra.t, ra.depth[:, w]) for w in range(ra.depth.shape[1])]) > seat).sum())
                               for x in ga[::3]]
        T_["bench"] = ra.bench; T_["nworld"] = int(ra.depth.shape[1]); T_["array_speed"] = ARR_SPEED
        json.dump(T_, open(os.path.join(a.out, "timing.json"), "w"))
    with Pool(a.procs, initializer=_init, initargs=(a.rec, a.rec_array)) as pool:
        for clip in a.clips.split(","):
            write_clip(pool, clip, spans[clip], a.out)


if __name__ == "__main__":
    main()
