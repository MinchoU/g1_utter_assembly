"""Render every world of a G1-scene batch recording (film_record.py --scene ... --keep N) in one shot.

One MjModel of the G1 scene; per frame each world's qpos goes through mj_kinematics and its geoms are
added to one shared mjvScene, shifted to a grid position (mjv_addGeoms), so no N-copy model is built.

  python scripts/film_render_g1array.py --rec runs/filmg1/rec_arr.npz --scene <xml> --out runs/filmg1/clips/array_g1.mp4
"""
import argparse, math, os, subprocess, sys
from multiprocessing import Pool

import mujoco
import numpy as np

W, H, FPS = 1920, 1080, 30
ap = argparse.ArgumentParser()
ap.add_argument("--rec", required=True)
ap.add_argument("--scene", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--seconds", type=float, default=9.0, help="film length")
ap.add_argument("--speed", type=float, default=0.25, help="sim seconds per film second")
ap.add_argument("--side", type=int, default=32)
ap.add_argument("--dx", type=float, default=2.2)
ap.add_argument("--dy", type=float, default=1.8)
ap.add_argument("--procs", type=int, default=8)
ap.add_argument("--still", type=float, nargs="*")
a = ap.parse_args()
G = {}


def smooth(x):
    x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)


def init():
    spec = mujoco.MjSpec.from_file(a.scene)
    spec.visual.global_.offwidth = W; spec.visual.global_.offheight = H
    for t in spec.textures:
        if t.name == "grid":
            t.rgb1 = [0.70, 0.70, 0.71]; t.rgb2 = [0.66, 0.66, 0.67]
    m = spec.compile(); d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("home").id); mujoco.mj_forward(m, d)
    z = np.load(a.rec, allow_pickle=True)
    n = z["qpos"].shape[1]
    r = mujoco.Renderer(m, H, W, max_geom=400 * n + 1000)
    free = [m.jnt_qposadr[j] for j in range(m.njnt) if m.jnt_type[j] == 0]
    offs = np.array([[(w % a.side) * a.dx, (w // a.side) * a.dy, 0] for w in range(n)])
    G.update(m=m, d=d, r=r, q=z["qpos"], t=z["t"], n=n, free=free, offs=offs,
             focus=d.xpos[m.body("pelvis").id] * 0.5 + d.xpos[m.body("top").id] * 0.5)


def frame(tf):
    g = G; m, d, r, Qs, T = g["m"], g["d"], g["r"], g["q"], g["t"]
    ts = float(np.clip(tf * a.speed, 0, T[-1]))
    i = int(np.clip(np.searchsorted(T, ts) - 1, 0, len(T) - 2))
    f = float(np.clip((ts - T[i]) / (T[i + 1] - T[i]), 0, 1))
    Q = (1 - f) * Qs[i] + f * Qs[i + 1]
    for adr in g["free"]:
        q = Q[:, adr + 3:adr + 7]; Q[:, adr + 3:adr + 7] = q / np.linalg.norm(q, axis=1, keepdims=True)
    u = smooth((tf - 0.5) / 7.0)
    far = np.array([(a.side - 1) * a.dx / 2, (a.side - 1) * a.dy / 2, 0.0])
    cam = mujoco.MjvCamera()
    cam.lookat[:] = g["focus"] + (far - g["focus"]) * smooth((tf - 0.5) / 6.0)
    cam.distance = math.exp(math.log(2.6) + (math.log(62.0) - math.log(2.6)) * u)
    cam.azimuth = -95 + 40 * u; cam.elevation = -22 - 18 * u
    opt = mujoco.MjvOption(); opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
    scn = r.scene
    d.qpos[:] = Q[0]; mujoco.mj_kinematics(m, d)
    r.update_scene(d, cam, opt)
    scn.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
    for k in range(scn.ngeom):                           # no floor: worlds sit on the sky's horizon
        if scn.geoms[k].type == mujoco.mjtGeom.mjGEOM_PLANE:
            scn.geoms[k].rgba[3] = 0
    pert = mujoco.MjvPerturb()
    for w in range(1, g["n"]):
        d.qpos[:] = Q[w]; mujoco.mj_kinematics(m, d)
        n0 = scn.ngeom
        mujoco.mjv_addGeoms(m, d, opt, pert, mujoco.mjtCatBit.mjCAT_DYNAMIC | mujoco.mjtCatBit.mjCAT_STATIC, scn)
        o = g["offs"][w]
        for k in range(n0, scn.ngeom):
            gg = scn.geoms[k]
            if gg.type == mujoco.mjtGeom.mjGEOM_PLANE:
                gg.rgba[3] = 0
            gg.pos[:] = gg.pos + o
    return r.render()


def job(tf):
    if not G:
        init()
    return frame(tf).copy()


if a.still:
    from PIL import Image
    init()
    for tf in a.still:
        Image.fromarray(job(tf)).save(f"{os.path.splitext(a.out)[0]}_{tf:05.1f}.png")
    sys.exit(0)
nf = int(a.seconds * FPS)
ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                       "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "16",
                       "-pix_fmt", "yuv420p", "-movflags", "+faststart", a.out], stdin=subprocess.PIPE)
with Pool(a.procs) as pool:
    for k, img in enumerate(pool.imap(job, [i / FPS for i in range(nf)], chunksize=2)):
        ff.stdin.write(img.tobytes())
        if k % 30 == 0:
            print(f"{k}/{nf}", flush=True)
ff.stdin.close(); ff.wait(); print("wrote", a.out)
