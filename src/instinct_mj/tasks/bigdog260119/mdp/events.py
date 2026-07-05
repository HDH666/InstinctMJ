"""Bigdog260119 source-task domain randomization events."""

from __future__ import annotations

import torch
from mjlab.envs.mdp.events import resolve_env_ids
from mjlab.managers import SceneEntityCfg
from mjlab.utils.lab_api.math import sample_uniform


def reset_joints_by_source_scale(
    env,
    env_ids: torch.Tensor | None,
    position_scale_range: tuple[float, float],
    velocity_range: tuple[float, float],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
    """Reset joints using source `default_joint_pos * uniform(0.5, 1.5)` semantics."""
    env_ids = resolve_env_ids(env, env_ids)
    asset = env.scene[asset_cfg.name]
    default_joint_pos = asset.data.default_joint_pos[env_ids][:, asset_cfg.joint_ids]
    default_joint_vel = asset.data.default_joint_vel[env_ids][:, asset_cfg.joint_ids]
    scale = sample_uniform(*position_scale_range, default_joint_pos.shape, env.device)
    joint_pos = default_joint_pos * scale
    joint_vel = default_joint_vel + sample_uniform(*velocity_range, default_joint_vel.shape, env.device)
    joint_ids = asset_cfg.joint_ids
    if isinstance(joint_ids, list):
        joint_ids = torch.tensor(joint_ids, device=env.device)
    asset.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids, joint_ids=joint_ids)


class apply_source_disturbance:
    """Apply and expose the source disturbance force vector every N env steps."""

    def __init__(self, cfg, env):
        self._asset = env.scene[cfg.params["asset_cfg"].name]
        self._body_ids = cfg.params["asset_cfg"].body_ids
        self._interval_steps = int(cfg.params["interval_steps"])
        self._counter = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
        self._force = torch.zeros(env.num_envs, 3, device=env.device)
        setattr(env, "_bigdog260119_disturbance", self._force)

    def __call__(
        self,
        env,
        env_ids: torch.Tensor | None,
        force_range: tuple[float, float],
        interval_steps: int,
        asset_cfg: SceneEntityCfg,
    ) -> None:
        del env_ids, interval_steps, asset_cfg
        self._counter += 1
        trigger = (self._counter % self._interval_steps) == 0
        self._force.zero_()
        if trigger.any():
            trigger_ids = trigger.nonzero(as_tuple=False).squeeze(-1)
            self._force[trigger_ids] = sample_uniform(*force_range, (len(trigger_ids), 3), env.device)

        forces = self._force.unsqueeze(1)
        torques = torch.zeros_like(forces)
        self._asset.write_external_wrench_to_sim(forces, torques, body_ids=self._body_ids)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        self._counter[env_ids] = 0
        self._force[env_ids] = 0.0
        if isinstance(env_ids, slice):
            num_envs = self._force.shape[0]
            ids = torch.arange(num_envs, device=self._force.device)
        else:
            ids = env_ids
        zeros = torch.zeros((len(ids), 1, 3), device=self._force.device)
        self._asset.write_external_wrench_to_sim(zeros, zeros, env_ids=ids, body_ids=self._body_ids)
