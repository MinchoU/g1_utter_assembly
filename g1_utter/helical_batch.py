"""Helical coupling for MuJoCo Warp: the CPU logic of helical.py, batched over worlds in torch.

Per world, per socket k:
  idle    follower (slide, hinge) parked at 0
  catch   a free leg j whose stub tip is in the socket mouth, coaxial and centred:
          set the follower to the tip depth, write the weld relpose of
          catch{k}_{j} for this world into eq_data[world], switch on catch{k}_{j}
          and thread{k} in eq_active[world]
  release unscrewed back to the mouth (slide ~ 0, turning out): switch both off

Needs the scene built by robot.py (16 pairwise welds catch{k}_{j}) and a Model whose
eq_data has a world dimension (expand_eq_data, before any CUDA graph capture).
"""
import json
import math
import os

import numpy as np
import torch
import warp as wp

from .helical import CATCH, RELEASE_DEPTH, SEAT_TOL

ASSETS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "utter")
P = json.load(open(os.path.join(ASSETS, "utter_params.json")))
K_LEAD = P["pitch"] / (2 * math.pi)


def expand_eq_data(wm, mjm, nworld):
    """Give the Warp model one eq_data row per world (relpose differs per world)."""
    arr = np.tile(mjm.eq_data[None].astype(np.float32), (nworld, 1, 1))
    wm.eq_data = wp.array(arr, dtype=wm.eq_data.dtype, device=wm.eq_data.device)


def quat_mul(a, b):
    w1, x1, y1, z1 = a.unbind(-1)
    w2, x2, y2, z2 = b.unbind(-1)
    return torch.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)


def quat_conj(q):
    return q * torch.tensor([1.0, -1.0, -1.0, -1.0], device=q.device)


class HelicalBatch:
    def __init__(self, mjm, wm, wd):
        T = wp.to_torch
        self.qpos, self.qvel = T(wd.qpos), T(wd.qvel)
        self.xpos, self.xquat, self.xmat = T(wd.xpos), T(wd.xquat), T(wd.xmat)
        self.site_xpos = T(wd.site_xpos)
        self.cvel = T(wd.cvel)
        self.eq_active = T(wd.eq_active)
        self.eq_data = T(wm.eq_data)
        assert self.eq_data.shape[0] == self.qpos.shape[0], "call expand_eq_data first"
        dev = self.qpos.device
        self.N = self.qpos.shape[0]
        idx = lambda xs: torch.tensor(xs, device=dev, dtype=torch.long)
        self.sock = idx([mjm.body(f"socket{k}").id for k in range(4)])
        self.leg = idx([mjm.body(f"leg{j}").id for j in range(4)])
        self.tip = idx([mjm.site(f"leg{j}_tip").id for j in range(4)])
        self.top = mjm.body("top").id
        self.q_sl = idx([mjm.jnt_qposadr[mjm.joint(f"sock{k}_slide").id] for k in range(4)])
        self.q_hi = idx([mjm.jnt_qposadr[mjm.joint(f"sock{k}_hinge").id] for k in range(4)])
        self.v_sl = idx([mjm.jnt_dofadr[mjm.joint(f"sock{k}_slide").id] for k in range(4)])
        self.v_hi = idx([mjm.jnt_dofadr[mjm.joint(f"sock{k}_hinge").id] for k in range(4)])
        self.eq_thread = idx([mjm.equality(f"thread{k}").id for k in range(4)])
        self.eq_catch = idx([[mjm.equality(f"catch{k}_{j}").id for j in range(4)] for k in range(4)])
        self.engaged = torch.full((self.N, 4), -1, dtype=torch.long, device=dev)  # socket -> leg
        self.cos_tilt = math.cos(math.radians(CATCH["max_tilt_deg"]))
        self.n_catch = torch.zeros(self.N, dtype=torch.long, device=dev)

    # -------------------------------------------------------------- queries
    def depth(self):
        return self.qpos[:, self.q_sl]                     # N, 4

    def turns(self):
        return self.qpos[:, self.q_hi] / (2 * math.pi)

    def seated(self):
        return (self.engaged >= 0) & (self.depth() >= P["travel"] - SEAT_TOL)

    # -------------------------------------------------------------- reset
    def reset(self, ids):
        if len(ids) == 0:
            return
        e = self.eq_active[ids]
        e[:, self.eq_thread] = False
        e[:, self.eq_catch.flatten()] = False
        self.eq_active[ids] = e
        self.engaged[ids] = -1
        self.n_catch[ids] = 0
        self._park(ids[:, None].expand(-1, 4), torch.arange(4, device=ids.device).expand(len(ids), -1))

    def _park(self, w, k):
        self.qpos[w, self.q_sl[k]] = 0.0
        self.qpos[w, self.q_hi[k]] = 0.0
        self.qvel[w, self.v_sl[k]] = 0.0
        self.qvel[w, self.v_hi[k]] = 0.0

    # -------------------------------------------------------------- update (after physics)
    def update(self):
        N, dev = self.N, self.qpos.device
        eng = self.engaged >= 0

        # release: back at the mouth and turning out
        rel = eng & (self.qpos[:, self.q_sl] < RELEASE_DEPTH) & (self.qvel[:, self.v_hi] < 0.5)
        if rel.any():
            w, k = rel.nonzero(as_tuple=True)
            j = self.engaged[w, k]
            self.eq_active[w, self.eq_catch[k, j]] = False
            self.eq_active[w, self.eq_thread[k]] = False
            self.engaged[w, k] = -1
        idle = self.engaged < 0
        if idle.any():
            w, k = idle.nonzero(as_tuple=True)
            self._park(w, k)

        # catch test for every (socket k, leg j): tip in socket frame, axis tilt
        ps = self.xpos[:, self.sock]                        # N, 4, 3   (parked followers)
        Rs = self.xmat[:, self.sock].view(N, 4, 3, 3)
        tip = self.site_xpos[:, self.tip]                   # N, 4, 3
        rel_p = torch.einsum("nkci,nkjc->nkji", Rs, tip[:, None] - ps[:, :, None])  # N, k, j, 3
        zl = self.xmat[:, self.leg].view(N, 4, 3, 3)[..., 2]  # leg +z (foot -> stub) in world, N, j, 3
        zs = Rs[..., 2]                                     # socket +z (into the socket)
        # the leg enters stub first, so its +z points along the socket's +z
        cos = torch.einsum("nkc,njc->nkj", zs, zl)
        off = rel_p[..., :2].norm(dim=-1)
        dep = rel_p[..., 2]
        # a leg resting in the mouth while being turned out does not thread
        w_rel = self.cvel[:, self.leg, 0:3] - self.cvel[:, self.top, None, 0:3]         # N, j, 3
        spin = torch.einsum("nkc,njc->nkj", zs, w_rel)
        ok = (cos > self.cos_tilt) & (off < CATCH["max_offset"]) & (dep >= CATCH["min_depth"]) \
            & (dep <= CATCH["max_depth"]) & (spin > -0.5)
        busy = torch.zeros(N, 4, dtype=torch.bool, device=dev)
        for k in range(4):
            jj = self.engaged[:, k]
            busy |= torch.nn.functional.one_hot(jj.clamp(min=0), 4).bool() & (jj >= 0)[:, None]
        ok &= idle[:, :, None] & ~busy[:, None, :]
        if not ok.any():
            return
        # at most one leg per socket and one socket per leg per step: lowest index wins
        for k in range(4):
            cand = ok[:, k] & ~busy                         # N, 4
            hit = cand.any(-1)
            if not hit.any():
                continue
            w = hit.nonzero(as_tuple=True)[0]
            j = cand[w].float().argmax(-1)
            z = dep[w, k, j].clamp(0, P["travel"])
            th = z / K_LEAD
            self.qpos[w, self.q_sl[k]] = z
            self.qpos[w, self.q_hi[k]] = th
            # follower pose after the set: p = ps + zs * z, R = Rs Rz(th)
            pf = ps[w, k] + Rs[w, k][..., 2] * z[:, None]
            qz = torch.stack([torch.cos(th / 2), 0 * th, 0 * th, torch.sin(th / 2)], -1)
            qf = quat_mul(self.xquat[w, self.sock[k]], qz)
            Rf = _quat_to_mat(qf)
            pl, ql = self.xpos[w, self.leg[j]], self.xquat[w, self.leg[j]]
            eid = self.eq_catch[k, j]
            ed = self.eq_data[w, eid]
            ed[:, 0:3] = 0.0
            ed[:, 3:6] = torch.einsum("nji,nj->ni", Rf, pl - pf)
            ed[:, 6:10] = quat_mul(quat_conj(qf), ql)
            self.eq_data[w, eid] = ed
            self.eq_active[w, eid] = True
            self.eq_active[w, self.eq_thread[k]] = True
            self.engaged[w, k] = j
            busy[w, j] = True
            self.n_catch[w] += 1


def _quat_to_mat(q):
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
    ], -1).view(*q.shape[:-1], 3, 3)
