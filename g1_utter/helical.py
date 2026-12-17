"""Helical coupling for the UTTER legs (MuJoCo, CPU prototype).

Free state: the leg is a free body and only touches the socket through contact.
Catch: when the stub tip is inside the socket mouth, coaxial and centred, the leg is
welded to its socket follower body. The follower has slide + hinge joints coupled by
slide = PITCH/(2 pi) * hinge, so the leg keeps exactly one DOF: turning it moves it
along the axis. The slide range [0, travel] gives the seat (fully tight).
Release: unscrewing back to the mouth (slide ~ 0 with negative turning rate) drops
the weld and the leg is free again.

Equality constraints are switched with d.eq_active (MuJoCo >= 3.x), which MJX and
MuJoCo Warp also carry per world, so the same logic ports to batched sims.
"""
import json, os
import numpy as np, mujoco

ASSETS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "utter")
P = json.load(open(os.path.join(ASSETS, "utter_params.json")))
K_LEAD = P["pitch"] / (2 * np.pi)

SEAT_TOL = 1e-3   # seated = engaged and within 1 mm of the end of travel (load sag ~0.6 mm)
CATCH = dict(max_tilt_deg=6.0, max_offset=0.0025, min_depth=0.0005, max_depth=0.004)
RELEASE_DEPTH = 2e-4  # backed out to the mouth and not turning in -> free (hysteresis vs min_depth)


def quat_conj(q): return np.array([q[0], -q[1], -q[2], -q[3]])


def quat_mul(a, b):
    w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
    return np.array([w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2,
                     w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2])


def set_weld_relpose(m, d, eq_id, b1, b2):
    """Make weld eq_id hold body2 at its CURRENT pose relative to body1."""
    p1, q1 = d.xpos[b1], d.xquat[b1]
    p2, q2 = d.xpos[b2], d.xquat[b2]
    R1 = d.xmat[b1].reshape(3, 3)
    m.eq_data[eq_id, 0:3] = 0.0                       # anchor on body2 origin
    m.eq_data[eq_id, 3:6] = R1.T @ (p2 - p1)          # relpos
    m.eq_data[eq_id, 6:10] = quat_mul(quat_conj(q1), q2)


class Helical:
    def __init__(self, m):
        self.m = m
        self.n = 4
        self.sock = [m.body(f"socket{k}").id for k in range(4)]
        self.leg = [m.body(f"leg{k}").id for k in range(4)]
        self.tip = [m.site(f"leg{k}_tip").id for k in range(4)]
        self.top = m.body("top").id
        self.eq_thread = [m.equality(f"thread{k}").id for k in range(4)]
        self.eq_catch = [m.equality(f"catch{k}").id for k in range(4)]
        self.q_sl = [m.jnt_qposadr[m.joint(f"sock{k}_slide").id] for k in range(4)]
        self.q_hi = [m.jnt_qposadr[m.joint(f"sock{k}_hinge").id] for k in range(4)]
        self.v_sl = [m.jnt_dofadr[m.joint(f"sock{k}_slide").id] for k in range(4)]
        self.v_hi = [m.jnt_dofadr[m.joint(f"sock{k}_hinge").id] for k in range(4)]
        self.engaged = {}          # socket k -> leg j
        self.log = []

    def rel(self, d, k, j):
        """Stub tip of leg j in socket k frame, and tilt between axes (deg)."""
        Rs = d.xmat[self.sock[k]].reshape(3, 3)
        p = Rs.T @ (d.site_xpos[self.tip[j]] - d.xpos[self.sock[k]])
        zl = d.xmat[self.leg[j]].reshape(3, 3)[:, 2]
        tilt = np.degrees(np.arccos(np.clip(zl @ Rs[:, 2], -1, 1)))
        return p, tilt

    def rel_spin(self, d, k, j):
        """Turn rate (rad/s) of leg j about socket k's axis, relative to the top."""
        zs = d.xmat[self.sock[k]].reshape(3, 3)[:, 2]
        vl, vt = np.zeros(6), np.zeros(6)
        mujoco.mj_objectVelocity(self.m, d, mujoco.mjtObj.mjOBJ_BODY, self.leg[j], vl, 0)
        mujoco.mj_objectVelocity(self.m, d, mujoco.mjtObj.mjOBJ_BODY, self.top, vt, 0)
        return float((vl[:3] - vt[:3]) @ zs)

    def depth(self, d, k):
        return d.qpos[self.q_sl[k]]

    def turns(self, d, k):
        return d.qpos[self.q_hi[k]] / (2 * np.pi)

    def seated(self, d, k):
        return k in self.engaged and self.depth(d, k) >= P["travel"] - SEAT_TOL

    def step(self, d):
        m = self.m
        busy_legs = set(self.engaged.values())
        for k in range(self.n):
            if k in self.engaged:
                j = self.engaged[k]
                if d.qpos[self.q_sl[k]] < RELEASE_DEPTH and d.qvel[self.v_hi[k]] < 0.5:
                    d.eq_active[self.eq_catch[k]] = 0; d.eq_active[self.eq_thread[k]] = 0
                    del self.engaged[k]; self.log.append((d.time, "release", k, j))
                continue
            # idle follower stays parked at the mouth
            d.qpos[self.q_sl[k]] = 0; d.qpos[self.q_hi[k]] = 0
            d.qvel[self.v_sl[k]] = 0; d.qvel[self.v_hi[k]] = 0
            for j in range(self.n):
                if j in busy_legs: continue
                p, tilt = self.rel(d, k, j)
                if (tilt < CATCH["max_tilt_deg"] and np.hypot(p[0], p[1]) < CATCH["max_offset"]
                        and CATCH["min_depth"] <= p[2] <= CATCH["max_depth"]
                        and self.rel_spin(d, k, j) > -0.5):   # resting in the mouth while turned out: no thread
                    z = float(np.clip(p[2], 0, P["travel"]))
                    d.qpos[self.q_sl[k]] = z; d.qpos[self.q_hi[k]] = z / K_LEAD
                    mujoco.mj_kinematics(m, d)
                    m.eq_obj2id[self.eq_catch[k]] = self.leg[j]      # any leg may go in any socket
                    set_weld_relpose(m, d, self.eq_catch[k], self.sock[k], self.leg[j])
                    d.eq_active[self.eq_catch[k]] = 1; d.eq_active[self.eq_thread[k]] = 1
                    self.engaged[k] = j; busy_legs.add(j)
                    self.log.append((d.time, "catch", k, j, round(tilt, 2), round(float(np.hypot(p[0], p[1])) * 1000, 2)))
                    break
