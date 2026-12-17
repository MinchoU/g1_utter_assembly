"""Procedural model of the IKEA UTTER children's table for MuJoCo.

Run `python -m g1_utter.asset` to regenerate assets/utter/utter.xml and its meshes.

Official figures (IKEA product page / dimensions.com): 58 x 42 x 43 cm, 1.6 kg,
reinforced polypropylene, four legs that screw by hand into corner bosses of the top.
Everything else (rim depth, boss size, leg taper, thread pitch) is estimated from the
assembly instructions (AA-1891969) and the challenge dataset head-camera frames.

Frames
  top   : origin at the centre of the table surface, +z = surface normal (table upright).
          Rim, ribs and corner bosses hang below (-z). Socket openings face -z.
  socket: one child body per corner at the socket opening, +z pointing INTO the socket
          (= +z of the top, since the bosses hang below the surface). It carries a slide + hinge pair coupled by
          slide = PITCH/(2 pi) * hinge (right-hand thread). A leg is welded to its
          socket body when the thread catches (see helical.py).
  leg   : origin at the foot, +z along the leg toward the threaded stub.
"""
import math
import numpy as np, os, json

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "utter")
P = dict(
    L=0.58, W=0.42, H=0.43,          # official
    mass_top=1.0, mass_leg=0.15,     # 1.0 + 4 x 0.15 = 1.6 kg (official total)
    plate_t=0.006, rim_h=0.035, rim_t=0.006,
    boss_xy=(0.262, 0.182), boss_r=0.026, boss_h=0.046,
    sock_r=0.0155, sock_depth=0.024,
    leg_r_top=0.018, leg_r_foot=0.012,
    collar_r=0.021, collar_t=0.004,
    stub_r=0.0145, stub_len=0.022,
    pitch=0.0045,                    # ~4.4 turns over the 20 mm of travel
    travel=0.020,
    clear=0.001,
)
P["leg_len"] = P["H"] - P["boss_h"]          # foot to collar
NSEG = 16


def cone_mesh(r0, r1, h, n=32):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    v = np.concatenate([np.c_[r0 * np.cos(a), r0 * np.sin(a), np.zeros(n)],
                        np.c_[r1 * np.cos(a), r1 * np.sin(a), np.full(n, h)]])
    return v


def helix_tube(r, z0, z1, pitch, tube=0.0016, n_around=8, per_turn=48):
    """Visual-only thread ridge: a thin tube following a right-hand helix."""
    turns = (z1 - z0) / pitch
    m = int(turns * per_turn)
    t = np.linspace(0, turns * 2 * np.pi, m)
    c = np.c_[r * np.cos(t), r * np.sin(t), z0 + pitch * t / (2 * np.pi)]
    tang = np.gradient(c, axis=0); tang /= np.linalg.norm(tang, axis=1, keepdims=True)
    nrm = np.c_[np.cos(t), np.sin(t), np.zeros(m)]
    bin_ = np.cross(tang, nrm)
    ang = np.linspace(0, 2 * np.pi, n_around, endpoint=False)
    V = (c[:, None, :] + tube * (np.cos(ang)[None, :, None] * nrm[:, None, :]
                                 + np.sin(ang)[None, :, None] * bin_[:, None, :])).reshape(-1, 3)
    F = []
    for i in range(m - 1):
        for j in range(n_around):
            a, b = i * n_around + j, i * n_around + (j + 1) % n_around
            c_, d = a + n_around, b + n_around
            F += [(a, b, d), (a, d, c_)]
    return V, np.array(F)


def write_obj(path, V, F=None):
    with open(path, "w") as f:
        for v in V: f.write("v %.6f %.6f %.6f\n" % tuple(v))
        if F is not None:
            for t in F: f.write("f %d %d %d\n" % tuple(t + 1))


def build():
    os.makedirs(f"{OUT}/meshes", exist_ok=True)
    p = P
    # leg shaft (convex truncated cone) -- collision + visual
    write_obj(f"{OUT}/meshes/leg_shaft.obj", cone_mesh(p["leg_r_foot"], p["leg_r_top"], p["leg_len"]))
    # thread ridge on the stub (visual) and inside the socket (visual)
    z0 = p["leg_len"] + p["collar_t"]
    V, F = helix_tube(p["stub_r"] - 0.0006, z0 + 0.001, z0 + p["stub_len"] - 0.001, p["pitch"])
    write_obj(f"{OUT}/meshes/leg_thread.obj", V, F)
    V, F = helix_tube(p["sock_r"] - 0.0002, 0.001, p["sock_depth"] - 0.001, p["pitch"], tube=0.0011)
    write_obj(f"{OUT}/meshes/socket_thread.obj", V, F)

    hx, hy = p["L"] / 2, p["W"] / 2
    bx, by = p["boss_xy"]
    wood = 'rgba="0.95 0.95 0.93 1"'
    g = []   # top geoms
    # plate (table surface)
    g.append(f'<geom name="plate" type="box" size="{hx} {hy} {p["plate_t"]/2}" pos="0 0 {-p["plate_t"]/2}" {wood}/>')
    # rim walls
    zr = -p["plate_t"] - p["rim_h"] / 2
    for s in (-1, 1):
        g.append(f'<geom type="box" size="{hx - 0.03} {p["rim_t"]/2} {p["rim_h"]/2}" pos="0 {s*(hy - p["rim_t"]/2)} {zr}" {wood}/>')
        g.append(f'<geom type="box" size="{p["rim_t"]/2} {hy - 0.03} {p["rim_h"]/2}" pos="{s*(hx - p["rim_t"]/2)} 0 {zr}" {wood}/>')
    # X ribs
    rib_h = 0.02; d = np.hypot(bx, by); ang = np.degrees(np.arctan2(by, bx))
    for a in (ang, -ang):
        g.append(f'<geom type="box" size="{d - p["boss_r"]} 0.003 {rib_h/2}" pos="0 0 {-p["plate_t"] - rib_h/2}" euler="0 0 {a}" {wood}/>')
    # corner bosses: ring of NSEG boxes around the socket + cap at the bottom of the socket
    ring_t = p["boss_r"] - p["sock_r"]
    seg_w = 2 * p["boss_r"] * np.tan(np.pi / NSEG)
    sites, sockets = [], []
    for k, (sx, sy) in enumerate([(1, 1), (-1, 1), (-1, -1), (1, -1)]):
        cx, cy = sx * bx, sy * by
        zb = -p["boss_h"]                          # boss bottom = socket opening
        zc = zb + p["sock_depth"]                  # socket floor
        # solid part above the socket floor
        h_solid = -p["plate_t"] - zc
        g.append(f'<geom type="cylinder" size="{p["boss_r"]} {h_solid/2}" pos="{cx} {cy} {zc + h_solid/2}" {wood}/>')
        for j in range(NSEG):
            th = 2 * np.pi * j / NSEG
            rc = p["sock_r"] + ring_t / 2
            g.append(f'<geom type="box" size="{ring_t/2} {seg_w/2} {p["sock_depth"]/2}" '
                     f'pos="{cx + rc*np.cos(th):.5f} {cy + rc*np.sin(th):.5f} {zb + p["sock_depth"]/2}" '
                     f'euler="0 0 {np.degrees(th):.3f}" {wood}/>')
        g.append(f'<geom type="mesh" mesh="socket_thread" pos="{cx} {cy} {zb}" contype="0" conaffinity="0" rgba="0.86 0.86 0.84 1" group="1"/>')
        sockets.append((k, cx, cy, zb))

    tops = "\n      ".join(g)
    # socket follower bodies: +z into the socket = top's -z  -> quat flips z (rot 180 about x)
    sock_bodies = []
    # hinge stops at the seat (a real thread stops turning when the leg bottoms out);
    # a little room below 0 lets the release rule see the leg turning out (degrees)
    hinge_hi = math.degrees(p["travel"] / (p["pitch"] / (2 * math.pi)))
    hinge_lo = -math.degrees(0.5)
    for k, cx, cy, zb in sockets:
        sock_bodies.append(f'''
      <body name="socket{k}" pos="{cx} {cy} {zb}">
        <joint name="sock{k}_slide" type="slide" axis="0 0 1" range="0 {p["travel"]}" limited="true" damping="0.5" solreflimit="0.002 1" solimplimit="0.98 0.995 0.001"/>
        <joint name="sock{k}_hinge" type="hinge" axis="0 0 1" damping="0.002" frictionloss="0.03" range="{hinge_lo:.3f} {hinge_hi:.3f}" limited="true" solreflimit="0.002 1" solimplimit="0.98 0.995 0.001"/>
        <inertial pos="0 0 0" mass="0.02" diaginertia="2e-5 2e-5 2e-5"/>
        <site name="socket{k}" size="0.004" rgba="1 0.3 0.2 0"/>
      </body>''')
    sock_bodies = "".join(sock_bodies)

    legs = []
    z0 = p["leg_len"]
    for k in range(4):
        legs.append(f'''
    <body name="leg{k}" pos="-0.22 {0.30 + 0.065*k:.3f} {p["collar_r"] + 0.001}" euler="0 90 0">
      <freejoint name="leg{k}"/>
      <inertial pos="0 0 {p["leg_len"]*0.55:.4f}" mass="{p["mass_leg"]}" diaginertia="0.0018 0.0018 0.00003"/>
      <geom name="leg{k}_shaft" type="mesh" mesh="leg_shaft" rgba="0.96 0.96 0.95 1" condim="6" friction="0.6 0.01 0.002"/>
      <geom name="leg{k}_collar" condim="6" friction="0.6 0.01 0.002" type="cylinder" size="{p["collar_r"]} {p["collar_t"]/2}" pos="0 0 {z0 + p["collar_t"]/2}" rgba="0.93 0.93 0.92 1"/>
      <geom name="leg{k}_stub" type="cylinder" size="{p["stub_r"] - p["clear"]/2} {p["stub_len"]/2}" pos="0 0 {z0 + p["collar_t"] + p["stub_len"]/2}" rgba="0.9 0.9 0.88 1"/>
      <geom type="mesh" mesh="leg_thread" contype="0" conaffinity="0" rgba="0.82 0.82 0.8 1" group="1"/>
      <site name="leg{k}_tip" pos="0 0 {z0 + p["collar_t"] + p["stub_len"]}" size="0.003" rgba="0.1 0.6 1 0"/>
      <site name="leg{k}_foot" pos="0 0 0" size="0.003" rgba="0 0 0 0"/>
    </body>''')
    legs = "".join(legs)

    eq = []
    k_lead = p["pitch"] / (2 * np.pi)
    for k in range(4):
        eq.append(f'<joint name="thread{k}" joint1="sock{k}_slide" joint2="sock{k}_hinge" polycoef="0 {k_lead:.6e} 0 0 0" active="false" solref="-1e7 -6000" solimp="0.98 0.995 0.001"/>')
        eq.append(f'<weld name="catch{k}" body1="socket{k}" body2="leg{k}" active="false" solref="0.004 1" torquescale="1"/>')
    eq = "\n    ".join(eq)

    top_inertia = np.array([p["W"]**2 + 0.03**2, p["L"]**2 + 0.03**2, p["L"]**2 + p["W"]**2]) * p["mass_top"] / 12
    xml = f'''<mujoco model="ikea_utter_childrens_table">
  <!-- generated by build_utter.py; see its docstring for what is official vs estimated -->
  <compiler angle="degree" meshdir="meshes"/>
  <option timestep="0.001" integrator="implicitfast" cone="elliptic" impratio="10"/>
  <default>
    <geom friction="0.6 0.01 0.001" solref="0.004 1" condim="4"/>
  </default>
  <asset>
    <mesh name="leg_shaft" file="leg_shaft.obj"/>
    <mesh name="leg_thread" file="leg_thread.obj"/>
    <mesh name="socket_thread" file="socket_thread.obj"/>
  </asset>
  <worldbody>
    <body name="top" pos="0 0 0.0005" quat="0 1 0 0">
      <freejoint name="top"/>
      <inertial pos="0 0 -0.012" mass="{p["mass_top"]}" diaginertia="{top_inertia[0]:.5f} {top_inertia[1]:.5f} {top_inertia[2]:.5f}"/>
      {tops}{sock_bodies}
    </body>{legs}
  </worldbody>
  <equality>
    {eq}
  </equality>
</mujoco>
'''
    open(f"{OUT}/utter.xml", "w").write(xml)
    json.dump(P, open(f"{OUT}/utter_params.json", "w"), indent=1)
    print("wrote", f"{OUT}/utter.xml")


if __name__ == "__main__":
    build()
