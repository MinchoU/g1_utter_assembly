"""Build the G1 + Sharpa Wave + UTTER work scene as one MJCF.

The robot comes from a G1 29-DoF + Sharpa Wave URDF that is NOT shipped in this
repo (Sharpa meshes are under Sharpa's own license). Point G1_SHARPA_DIR at a
folder holding ``g1_29dof_sharpa_mj.urdf`` and its ``meshes/``.

Simplifications for fast batched simulation (MuJoCo Warp):
  * pelvis fixed in the world, leg joints removed (upper-body task);
  * only the hands collide (palm + finger links), as convex hulls with at most
    ``MAXHULL`` vertices; the rest of the robot is visual only;
  * no robot self-collision (robot geoms: contype 2 / conaffinity 1);
  * position actuators on waist (3), arms (14) and fingers (44) = 61.

Output: assets/scene_g1/scene_g1.xml (+ the robot meshes it references by
absolute path, so the file is machine-specific and git-ignored).
"""
import os
import re

import mujoco
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G1_SHARPA_DIR = os.environ.get("G1_SHARPA_DIR", os.path.join(os.path.dirname(ROOT), "robot_src", "g1_sharpa"))  # not shipped
UTTER_XML = os.path.join(ROOT, "assets", "utter", "utter.xml")
OUT_DIR = os.path.join(ROOT, "assets", "scene_g1")

MAXHULL = 24
TABLE_H = 0.68           # work-table height (m)
TABLE_X = 0.67           # table centre in front of the robot
TABLE_SIZE = (0.45, 0.70)  # half extents x, y
# loose legs: as in the challenge set-up, four legs side by side on the robot's
# right, pointing away from it, threaded stub toward the robot
LEG_YS = (-0.12, -0.185, -0.25, -0.315)
LEG_FOOT_X = 0.78
TOP_POS = (0.58, 0.22)    # UTTER top centre, on the robot's left (long side along y)

FINGER = re.compile(r"(left|right)_(thumb|index|middle|ring|pinky)_")
LEG = re.compile(r"(left|right)_(hip|knee|ankle)_")
HAND_COLLIDE = re.compile(r"(left|right)_(hand_C_MC|thumb_MC|pinky_MC|.*_(PP|MP|DP|elastomer))$")

# (regex, kp, kd, armature)
GAINS = [
    (re.compile(r"waist_"), 300.0, 8.0, 0.03),
    (re.compile(r"_(shoulder|elbow)_"), 80.0, 4.0, 0.03),
    (re.compile(r"_wrist_"), 25.0, 1.0, 0.01),
    (FINGER, 4.76, 0.183, 0.00265),  # Sharpa Wave Isaac tuning (index MCP_FE)
]

# a neutral reaching pose (rad); unspecified joints 0
DEFAULT_POSE = {
    "left_shoulder_pitch_joint": -0.1, "right_shoulder_pitch_joint": -0.1,
    "left_shoulder_roll_joint": 0.25, "right_shoulder_roll_joint": -0.25,
    "left_elbow_joint": 1.2, "right_elbow_joint": 1.2,
}


def _robot_spec():
    s = mujoco.MjSpec.from_file(os.path.join(G1_SHARPA_DIR, "g1_29dof_sharpa_mj.urdf"))
    s.meshdir = G1_SHARPA_DIR
    for mesh in s.meshes:
        mesh.file = os.path.join(G1_SHARPA_DIR, mesh.file)
        mesh.maxhullvert = MAXHULL
    for j in list(s.joints):
        if LEG.search(j.name):
            s.delete(j)
    for b in s.bodies:
        for g in b.geoms:
            if g.contype == 0 and g.conaffinity == 0:
                continue
            g.group = 3
            if HAND_COLLIDE.search(b.name):
                g.contype, g.conaffinity = 2, 1
                g.condim, g.friction = 4, [1.0, 0.01, 0.001]
            else:
                g.contype, g.conaffinity = 0, 0
    return s


def build(out_dir=OUT_DIR, coupling="helical"):
    """coupling: helical (equality, batched in helical_batch) | convex (thread pieces) | simple (no thread)."""
    os.makedirs(out_dir, exist_ok=True)
    rob = _robot_spec()
    spec = mujoco.MjSpec()
    spec.modelname = "g1_sharpa_utter"
    spec.option.timestep = 0.004
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
    spec.compiler.degree = False
    # same geom defaults as utter.xml (its own default class is dropped on export)
    spec.default.geom.condim = 4
    spec.default.geom.friction = [0.6, 0.01, 0.001]
    spec.default.geom.solref = [0.004, 1]
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 720

    w = spec.worldbody
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.93, 0.94, 0.96], rgb2=[0.74, 0.77, 0.82], width=256, height=256)
    spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                     rgb1=[0.30, 0.31, 0.33], rgb2=[0.26, 0.27, 0.29], width=512, height=512)
    mat = spec.add_material(name="floor", texrepeat=[12, 12], reflectance=0.05)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
    w.add_light(pos=[0.5, -0.8, 2.2], dir=[-0.1, 0.3, -1], diffuse=[0.7] * 3, castshadow=True)
    w.add_light(pos=[-1, 1, 1.8], dir=[0.5, -0.5, -1], diffuse=[0.25] * 3, castshadow=False)
    w.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.1], material="floor",
               contype=1, conaffinity=3)
    tab = w.add_body(name="work_table", pos=[TABLE_X, 0, TABLE_H / 2])
    tab.add_geom(name="work_table", type=mujoco.mjtGeom.mjGEOM_BOX,
                 size=[TABLE_SIZE[0], TABLE_SIZE[1], TABLE_H / 2], rgba=[0.55, 0.42, 0.30, 1],
                 contype=1, conaffinity=3, friction=[0.8, 0.01, 0.001])

    # robot: pelvis fixed, feet on the floor
    for k, v in (("condim", 4), ("friction", [0.6, 0.01, 0.001]), ("solref", [0.004, 1])):
        setattr(rob.default.geom, k, v)  # nested default == main, so it can be dropped on export
    fr = w.add_frame(pos=[-0.12, 0, 0])
    fr.attach_body(rob.body("pelvis"), "", "")

    # UTTER (movable top + 4 free legs + helical-coupling equalities)
    ut = mujoco.MjSpec.from_file(UTTER_XML)
    for mesh in ut.meshes:
        mesh.file = os.path.join(ROOT, "assets", "utter", "meshes", os.path.basename(mesh.file))
    for g in ut.geoms:
        if g.contype or g.conaffinity:        # visual-only meshes (socket_thread, ...) stay non-colliding
            g.contype, g.conaffinity = 1, 3
    uf = w.add_frame(pos=[TOP_POS[0], TOP_POS[1], TABLE_H], euler=[0, 0, np.pi / 2])
    spec.attach(ut, frame=uf, prefix="")
    # leg local +z (foot -> stub) along world -x; frame is yawed +90 deg, so
    # world (x, y) -> frame (y - top_y, top_x - x)
    q_world = np.zeros(4)
    mujoco.mju_euler2Quat(q_world, [0, -np.pi / 2, 0], "xyz")
    q_in_frame = np.zeros(4)  # undo the frame's +90 deg yaw
    mujoco.mju_mulQuat(q_in_frame, np.array([np.cos(np.pi / 4), 0, 0, -np.sin(np.pi / 4)]), q_world)
    for k, y in enumerate(LEG_YS):
        b = spec.body(f"leg{k}")
        b.pos = [y - TOP_POS[1], TOP_POS[0] - LEG_FOOT_X, b.pos[2]]
        b.alt.type = mujoco.mjtOrientation.mjORIENTATION_QUAT  # drop euler="0 90 0" from utter.xml
        b.quat = q_in_frame

    add_pair_welds(spec)
    if coupling == "convex":
        from .thread_convex import add_convex_threads
        add_convex_threads(spec)
    elif coupling == "simple":
        _strip_helical(spec)

    for j in spec.joints:
        if j.type != mujoco.mjtJoint.mjJNT_HINGE or j.name.startswith("sock"):
            continue
        for rx, kp, kd, arm in GAINS:
            if rx.search(j.name):
                break
        else:
            continue
        j.armature = arm
        j.damping = kd
        spec.add_actuator(name=j.name, target=j.name, trntype=mujoco.mjtTrn.mjTRN_JOINT,
                          gaintype=mujoco.mjtGain.mjGAIN_FIXED, gainprm=[kp] + [0] * 9,
                          biastype=mujoco.mjtBias.mjBIAS_AFFINE, biasprm=[0, -kp, 0] + [0] * 7,
                          ctrllimited=True, ctrlrange=list(j.range), forcelimited=False)

    m = spec.compile()
    # put the feet on the floor
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    foot = [g for g in range(m.ngeom) if "ankle_roll" in m.body(m.geom_bodyid[g]).name and m.geom_type[g] == 7]
    zmin = min(_mesh_min_z(m, d, g) for g in foot)
    pelvis = spec.body("pelvis")
    pelvis.pos = [pelvis.pos[0], pelvis.pos[1], pelvis.pos[2] - zmin]
    m = spec.compile()

    # keyframe: default pose
    d = mujoco.MjData(m)
    for jn, v in DEFAULT_POSE.items():
        d.qpos[m.joint(jn).qposadr[0]] = v
    mujoco.mj_forward(m, d)
    ctrl = np.array([d.qpos[m.jnt_qposadr[m.actuator_trnid[a, 0]]] for a in range(m.nu)])
    spec.add_key(name="home", qpos=d.qpos.tolist(), ctrl=ctrl.tolist())
    m = spec.compile()

    xml = spec.to_xml()
    # attach(prefix="") leaves an unnamed nested default class that the XML parser
    # rejects; no element references it, so drop it (values are checked below)
    import re as _re
    prev = None
    while prev != xml:
        prev = xml
        xml = _re.sub(r"\n\s*<default/>(?=\n)", "", xml)
        xml = _re.sub(r"(<default>\s*<geom[^>]*/>\s*)<default>\s*<geom[^>]*/>\s*</default>\s*", r"\1", xml)
    path = os.path.join(out_dir, scene_name(coupling))
    with open(path, "w") as f:
        f.write(xml)
    m2 = mujoco.MjModel.from_xml_path(path)
    for f in ("geom_friction", "geom_solref", "geom_condim", "geom_contype", "mesh_vertnum", "actuator_gainprm"):
        assert np.allclose(getattr(m, f), getattr(m2, f)), f
    return path, m2


def scene_name(coupling="helical"):
    return "scene_g1.xml" if coupling == "helical" else f"scene_g1_{coupling}.xml"


def _strip_helical(spec):
    """No thread at all: follower joints and coupling equalities removed."""
    for k in range(4):
        for jn in (f"sock{k}_slide", f"sock{k}_hinge"):
            spec.delete(spec.joint(jn))
        spec.delete(spec.equality(f"thread{k}"))
        for j in range(4):
            spec.delete(spec.equality(f"catch{k}_{j}"))


def add_pair_welds(spec):
    """Batched helical coupling: one inactive weld per (socket k, leg j) pair.

    Lets any leg go into any socket without changing the model-level eq_obj2id
    (MuJoCo Warp shares it across worlds); the relpose is written per world.
    """
    for k in range(4):
        spec.delete(spec.equality(f"catch{k}"))
    for k in range(4):
        for j in range(4):
            spec.add_equality(name=f"catch{k}_{j}", type=mujoco.mjtEq.mjEQ_WELD,
                              objtype=mujoco.mjtObj.mjOBJ_BODY, name1=f"socket{k}", name2=f"leg{j}",
                              active=False, solref=[0.004, 1],
                              data=[0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1])


def utter_only_spec():
    """UTTER + floor, legs free, with the pairwise welds (light model for tests)."""
    spec = mujoco.MjSpec.from_file(os.path.join(ROOT, "assets", "utter", "scene.xml"))
    add_pair_welds(spec)
    return spec


def _mesh_min_z(m, d, g):
    mid = m.geom_dataid[g]
    v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
    return float((v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])[:, 2].min())


if __name__ == "__main__":
    import sys
    p, m = build(coupling=sys.argv[1] if len(sys.argv) > 1 else "helical")
    print(p)
    print(f"nq {m.nq} nv {m.nv} nu {m.nu} nbody {m.nbody} ngeom {m.ngeom} neq {m.neq}")
    col = [g for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]]
    print("colliding geoms", len(col), "meshes among them", sum(m.geom_type[g] == 7 for g in col))
