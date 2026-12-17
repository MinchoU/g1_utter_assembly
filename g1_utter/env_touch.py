"""Batched "touch the tabletop" task for G1 + Sharpa on MuJoCo Warp.

A first, deliberately simple RL task used to check that the full scene
(fixed-pelvis G1, two Sharpa Wave hands, movable UTTER top and loose legs)
runs under parallel PPO, and how fast.

  action  61 joint position targets (waist 3, arms 14, fingers 44),
          target = home + ACTION_SCALE * a, clipped to the joint range
  obs     joint pos (rel. home) + joint vel + top pose (rel. pelvis)
          + 12 hand points (palm + 5 fingertips per hand, rel. pelvis) + last action
  reward  per hand: exp(-d / 0.1) + 1.0 * [d < 1 cm], d = distance from the
          hand's closest point to the tabletop box; averaged over hands;
          minus a small action-rate penalty
  done    5 s time limit, or the top is knocked off (moved > 0.25 m or tipped > 60 deg)

coupling: "helical" (batched helical_batch, updated after every control step),
"convex" (thread pieces, plain contact) or "simple" (no thread).
"""
import math
import os

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp
from tensordict import TensorDict

from .robot import OUT_DIR, scene_name
from .helical_batch import HelicalBatch, expand_eq_data

DECIMATION = 5           # 0.004 s physics -> 50 Hz control
EP_LEN_S = 5.0
ACTION_SCALE = 0.5
TOP_HALF = (0.29, 0.21, 0.023)  # tabletop box (plate + rim) in the top's frame,
TOP_CENTER = (0.0, 0.0, -0.020)  # centred 2 cm along the top body's -z (world up when upside down)
TIPS = ("thumb", "index", "middle", "ring", "pinky")


class TouchTopEnv:
    def __init__(self, num_envs=1024, device="cuda:0", nconmax=None, njmax=None, seed=0, graph=True,
                 coupling="helical"):
        self.device = torch.device(device)
        self.num_envs = N = num_envs
        self.coupling = coupling
        if nconmax is None:
            # convex: the 20-degree thread pieces give hundreds of broadphase pairs per engaged leg;
            # a smaller nconmax overflows silently-ish and legs pass through (then NaN)
            nconmax, njmax = (1024, 2048) if coupling == "convex" else (64, 448)
        self.mjm = m = mujoco.MjModel.from_xml_path(os.path.join(OUT_DIR, scene_name(coupling)))
        mjd = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, mjd, 0)
        mujoco.mj_forward(m, mjd)
        self.cfg = {"num_envs": N}

        wp.init()
        self.wdev = wp.get_device(str(self.device))
        with wp.ScopedDevice(self.wdev):
            self.m = mjw.put_model(m)
            if coupling == "helical":
                expand_eq_data(self.m, m, N)   # before graph capture: the graph keeps array pointers
            self.d = mjw.put_data(m, mjd, nworld=N, nconmax=nconmax, njmax=njmax)
        self.helical = HelicalBatch(m, self.m, self.d) if coupling == "helical" else None
        T = lambda a: wp.to_torch(a)
        self.qpos, self.qvel, self.ctrl = T(self.d.qpos), T(self.d.qvel), T(self.d.ctrl)
        self.xpos, self.xquat = T(self.d.xpos), T(self.d.xquat)
        self.geom_xpos = T(self.d.geom_xpos)

        # indices
        self.act_qadr = torch.tensor(m.jnt_qposadr[m.actuator_trnid[:, 0]], device=self.device)
        self.act_vadr = torch.tensor(m.jnt_dofadr[m.actuator_trnid[:, 0]], device=self.device)
        self.num_actions = m.nu
        self.lo = torch.tensor(m.actuator_ctrlrange[:, 0], device=self.device, dtype=torch.float32)
        self.hi = torch.tensor(m.actuator_ctrlrange[:, 1], device=self.device, dtype=torch.float32)
        self.home_qpos = torch.tensor(m.key_qpos[0], device=self.device, dtype=torch.float32)
        self.home = self.home_qpos[self.act_qadr]
        self.pelvis = m.body("pelvis").id
        self.top = m.body("top").id
        self.top_qadr = m.jnt_qposadr[m.joint("top").id]

        def geom_of(body):
            b = m.body(body).id
            gs = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_contype[g]]
            return gs[0]
        pts = []
        for side in ("left", "right"):
            pts += [geom_of(f"{side}_hand_C_MC")] + [geom_of(f"{side}_{f}_elastomer") for f in TIPS]
        self.pts = torch.tensor(pts, device=self.device)
        self.top_half = torch.tensor(TOP_HALF, device=self.device)
        self.top_center = torch.tensor(TOP_CENTER, device=self.device)

        self.max_episode_length = int(EP_LEN_S / (m.opt.timestep * DECIMATION))
        self.episode_length_buf = torch.zeros(N, dtype=torch.long, device=self.device)
        self.last_action = torch.zeros(N, m.nu, device=self.device)
        self.top0 = torch.zeros(N, 3, device=self.device)
        self.gen = torch.Generator(device=self.device).manual_seed(seed)
        self.ep_sum = {k: torch.zeros(N, device=self.device) for k in ("reach", "touch", "rate")}

        self.graph = None
        if graph and self.device.type == "cuda":
            with wp.ScopedDevice(self.wdev):
                mjw.step(self.m, self.d)  # compile kernels before capture
                with wp.ScopedCapture() as cap:
                    for _ in range(DECIMATION):
                        mjw.step(self.m, self.d)
                self.graph = cap.graph
        self.reset(torch.arange(N, device=self.device))
        self._physics()

    # ------------------------------------------------------------------ sim
    def _physics(self):
        with wp.ScopedDevice(self.wdev):
            if self.graph is not None:
                wp.capture_launch(self.graph)
            else:
                for _ in range(DECIMATION):
                    mjw.step(self.m, self.d)

    def reset(self, ids):
        if len(ids) == 0:
            return
        n = len(ids)
        q = self.home_qpos.expand(n, -1).clone()
        noise = 0.1 * (torch.rand(n, self.num_actions, device=self.device, generator=self.gen) * 2 - 1)
        q[:, self.act_qadr] = torch.clamp(self.home + noise, self.lo, self.hi)
        # top: random shift on the table and yaw jitter
        dxy = 0.05 * (torch.rand(n, 2, device=self.device, generator=self.gen) * 2 - 1)
        q[:, self.top_qadr:self.top_qadr + 2] += dxy
        self.qpos[ids] = q
        self.qvel[ids] = 0.0
        self.ctrl[ids] = q[:, self.act_qadr]
        self.top0[ids] = q[:, self.top_qadr:self.top_qadr + 3]
        self.last_action[ids] = 0.0
        self.episode_length_buf[ids] = 0
        if self.helical is not None:
            self.helical.reset(ids)

    # ------------------------------------------------------------------ task
    def _hand_dist(self):
        p = self.geom_xpos[:, self.pts]                       # N, 12, 3
        x = self.xpos[:, self.top].unsqueeze(1)               # N, 1, 3
        R = _quat_to_mat(self.xquat[:, self.top])             # N, 3, 3
        local = torch.einsum("nji,nkj->nki", R, p - x) - self.top_center
        out = torch.clamp(local.abs() - self.top_half, min=0.0)
        d = out.norm(dim=-1)                                  # N, 12
        return d.view(-1, 2, 6).min(dim=-1).values            # N, 2 (left, right)

    def get_observations(self):
        pel = self.xpos[:, self.pelvis].unsqueeze(1)
        obs = torch.cat([
            self.qpos[:, self.act_qadr] - self.home,
            0.1 * self.qvel[:, self.act_vadr],
            self.xpos[:, self.top] - pel[:, 0],
            self.xquat[:, self.top],
            (self.geom_xpos[:, self.pts] - pel).reshape(self.num_envs, -1),
            self.last_action,
        ], dim=-1)
        obs = torch.nan_to_num(obs, 0.0, 10.0, -10.0).clamp(-10, 10)
        return TensorDict({"policy": obs}, batch_size=[self.num_envs])

    def step(self, actions):
        a = actions.clamp(-1.0, 1.0)
        self.ctrl[:] = torch.clamp(self.home + ACTION_SCALE * a, self.lo, self.hi)
        self._physics()
        if self.helical is not None:
            self.helical.update()
        self.episode_length_buf += 1

        d = self._hand_dist()
        reach = torch.exp(-d / 0.1).mean(-1)
        touch = (d < 0.01).float().mean(-1)
        rate = ((a - self.last_action) ** 2).sum(-1)
        rew = reach + 1.0 * touch - 0.005 * rate
        self.last_action = a

        top_p = self.xpos[:, self.top]
        up = _quat_to_mat(self.xquat[:, self.top])[:, 2, 2]   # top's z axis . world z (-1 upright)
        bad = ((top_p - self.top0).norm(dim=-1) > 0.25) | (up > -0.5) | ~torch.isfinite(self.qpos).all(-1)
        time_out = self.episode_length_buf >= self.max_episode_length
        done = bad | time_out
        rew = torch.where(torch.isfinite(rew), rew, torch.zeros_like(rew))

        for k, v in (("reach", reach), ("touch", touch), ("rate", rate)):
            self.ep_sum[k] += v
        extras = {"time_outs": time_out}
        ids = done.nonzero(as_tuple=False).flatten()
        if len(ids):
            L = self.episode_length_buf[ids].float().clamp(min=1)
            extras["log"] = {f"Episode/{k}": (v[ids] / L).mean() for k, v in self.ep_sum.items()}
            extras["log"]["Episode/top_knocked"] = bad[ids].float().mean()
            for v in self.ep_sum.values():
                v[ids] = 0.0
            self.reset(ids)
        return self.get_observations(), rew, done.long(), extras


def _quat_to_mat(q):
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
    ], -1).view(*q.shape[:-1], 3, 3)
