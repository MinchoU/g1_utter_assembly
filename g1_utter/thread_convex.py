"""Thread contact from convex pieces (no SDF): the "convex" coupling mode.

As in Quincaillerie (primvaria.com/quincaillerie) and Blind Precise Assembly,
a thread ridge is cut into one convex piece per SEG_DEG of helix. Every piece
of a ridge has the same shape (a helix is invariant under rotate + advance),
so each side needs ONE mesh, placed many times with a pose per piece:

  male   : core cylinder (r = M_ROOT) + ridge pieces on the leg stub
  female : ridge pieces on the inside of each socket bore (on the top body)

The trapezoid profile leaves RADIAL_CLEAR between crest and opposite root and
AXIAL_CLEAR between facing flanks. Pieces only collide with pieces
(contype/conaffinity bit THREAD_BIT), so hands, table and floor never test them.
"""
import json
import math
import os

import mujoco
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = json.load(open(os.path.join(ROOT, "assets", "utter", "utter_params.json")))

THREAD_BIT = 8
PITCH = P["pitch"]


def profile(radial_clear=0.0003, axial_clear=0.0002, flank_frac=0.15):
    """Radii and axial half-widths (root, crest) of the male and female ridges."""
    m_root = P["stub_r"] - 0.002                 # 12.5 mm core
    f_root = P["sock_r"]                         # 15.5 mm bore
    m_crest = f_root - radial_clear
    f_crest = m_root + radial_clear
    h = m_crest - m_root
    f = flank_frac * PITCH                       # axial run of each flank
    # facing flanks are axial_clear apart at every radius of the overlap
    a = PITCH / 4 - axial_clear / 2 + f * (f_root - m_root) / (2 * h)
    b = a - f
    return dict(m_root=m_root, m_crest=m_crest, f_root=f_root, f_crest=f_crest, a=a, b=b, h=h)


def _piece(r_in, r_out, a_in, a_out, seg, point=0, tip=0.02):
    """Convex hull points of one ridge segment centred on angle 0, axis +z.

    point = +1 / -1 sharpens the +seg/2 / -seg/2 end to a wedge (axial half widths x tip):
    the free end of a ridge. Two blunt ends meeting face to face push only along the
    tangent, so a screw that lands in that phase jams; a wedge end turns that push axial,
    and the ridge slides into the groove (the "lead" of a real thread).
    """
    pts = []
    for th in (-seg / 2, seg / 2):
        dz = PITCH * th / (2 * math.pi)
        f = tip if point * th > 0 else 1.0
        for r, a in ((r_in, a_in), (r_out, a_out)):
            for s in (-1, 1):
                pts.append([r * math.cos(th), r * math.sin(th), dz + s * a * f])
    return np.array(pts)


def add_convex_threads(spec, seg_deg=20.0, radial_clear=0.0003, axial_clear=0.0002, legs=range(4), sockets=range(4),
                       lead=True, solref=(0.0015, 1.0)):
    # solref: thread contact stiffness, picked with tests/test_flip.py and the start-angle sweep (dt 1 ms):
    #   0.004: ~0 % jams, but a leg under a bending load (table being flipped) can hop one ridge
    #          without turning, which a real thread cannot do
    #   0.0015: no hop in the flip test; ~3 % of start angles cross-thread (back off and retry)
    #   dt 2 ms with stiff contacts: a leg can come out entirely -> keep dt at 1 ms in this mode
    pr = profile(radial_clear, axial_clear)
    seg = math.radians(seg_deg)
    emb = 0.0005                                  # bury the ridge root in its part
    male = _piece(pr["m_root"] - emb, pr["m_crest"], pr["a"], pr["b"], seg)
    female = _piece(pr["f_root"] + emb, pr["f_crest"], pr["a"], pr["b"], seg)
    spec.add_mesh(name="thread_male_piece", uservert=male.flatten().tolist())
    spec.add_mesh(name="thread_female_piece", uservert=female.flatten().tolist())
    if lead:     # wedge ends: male ridge at the tip (+angle end), female ridge at the mouth (-angle end)
        male_end = _piece(pr["m_root"] - emb, pr["m_crest"], pr["a"], pr["b"], seg, point=+1)
        female_end = _piece(pr["f_root"] + emb, pr["f_crest"], pr["a"], pr["b"], seg, point=-1)
        spec.add_mesh(name="thread_male_end", uservert=male_end.flatten().tolist())
        spec.add_mesh(name="thread_female_end", uservert=female_end.flatten().tolist())
    kw = dict(type=mujoco.mjtGeom.mjGEOM_MESH, contype=THREAD_BIT, conaffinity=THREAD_BIT, condim=3,
              friction=[0.3, 0.005, 0.0001], group=3, solref=list(solref))

    def along(z0, z1, zoff):
        """Piece poses (z, angle) of the helix z = PITCH * angle / 2pi + zoff inside [z0, z1]."""
        out = []
        n0 = math.floor((z0 - zoff) / PITCH * 2 * math.pi / seg) - 1
        n1 = math.ceil((z1 - zoff) / PITCH * 2 * math.pi / seg) + 1
        for n in range(n0, n1 + 1):
            th = n * seg
            z = PITCH * th / (2 * math.pi) + zoff
            if z0 + pr["a"] <= z <= z1 - pr["a"]:
                out.append((z, th))
        return out

    z_stub = P["leg_len"] + P["collar_t"]        # stub base in the leg frame
    for j in legs:
        leg = spec.body(f"leg{j}")
        stub = spec.geom(f"leg{j}_stub")
        stub.size = [pr["m_root"], stub.size[1], 0]
        # the core also touches the female crests: that is what centres the leg in the
        # bore (radial play = radial_clear); without it a leg can sit 3 mm off-axis with
        # its ridges hopped over the female ones and jam (cross-threading)
        stub.contype |= THREAD_BIT; stub.conaffinity |= THREAD_BIT
        poses = along(0.0, P["stub_len"], 0.0)
        for i, (z, th) in enumerate(poses):
            mesh = "thread_male_end" if lead and i == len(poses) - 1 else "thread_male_piece"
            leg.add_geom(name=f"leg{j}_thr{i}", meshname=mesh, pos=[0, 0, z_stub + z],
                         quat=[math.cos(th / 2), 0, 0, math.sin(th / 2)], rgba=[0.8, 0.8, 0.78, 1],
                         mass=0, **kw)
    top = spec.body("top")
    # the bore wall (ring of boxes in each boss) also stops the male crests: near the mouth
    # the female ridge does not yet go all the way round, and a leg can tip 3 mm sideways there
    sock_xy = [np.array(spec.body(f"socket{k}").pos[:2]) for k in range(4)]
    for g in top.geoms:
        if g.type == mujoco.mjtGeom.mjGEOM_BOX and any(np.hypot(*(np.array(g.pos[:2]) - c)) < P["boss_r"] for c in sock_xy):
            g.contype |= THREAD_BIT; g.conaffinity |= THREAD_BIT
    # the helical follower bodies are not used in this mode: freeze them at the mouth
    for k in sockets:
        for jn in (f"sock{k}_slide", f"sock{k}_hinge"):
            spec.delete(spec.joint(jn))
    for k in range(4):
        spec.delete(spec.equality(f"thread{k}"))
        for j in range(4):
            spec.delete(spec.equality(f"catch{k}_{j}"))
    for k in sockets:
        sp = np.array(spec.body(f"socket{k}").pos)
        # female helix half a pitch from the male one, so the ridges interleave when a
        # leg sits at slide 0 with zero relative yaw (physics sets the real phase)
        for i, (z, th) in enumerate(along(0.0, P["sock_depth"], PITCH / 2)):
            top.add_geom(name=f"sock{k}_thr{i}", meshname="thread_female_end" if lead and i == 0 else "thread_female_piece", pos=(sp + [0, 0, z]).tolist(),
                         quat=[math.cos(th / 2), 0, 0, math.sin(th / 2)], rgba=[0.86, 0.86, 0.84, 1],
                         mass=0, **kw)
    return pr
