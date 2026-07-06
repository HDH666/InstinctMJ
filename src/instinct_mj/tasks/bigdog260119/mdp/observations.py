"""Bigdog260119 source-task observation terms."""

from __future__ import annotations

import mjlab.envs.mdp as mjlab_mdp
import torch
from mjlab.managers import ObservationTermCfg
from mjlab.envs import ManagerBasedRlEnv


def _base_velocity_command(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    command = env.command_manager.get_command(command_name)
    return command[:, :3]


def _zero_term(env: ManagerBasedRlEnv, width: int) -> torch.Tensor:
    return torch.zeros(env.num_envs, width, device=env.device)


def bigdog260119_disturbance(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Current source disturbance force exposed to the privileged critic."""
    disturbance = getattr(env, "_bigdog260119_disturbance", None)
    if disturbance is None:
        return _zero_term(env, 3)
    return disturbance


def bigdog260119_height_scan(env: ManagerBasedRlEnv, sensor_name: str = "height_scanner") -> torch.Tensor:
    """Source height-measurement order and scaling for the privileged critic."""
    heights = mjlab_mdp.height_scan(env, sensor_name=sensor_name, offset=0.5)
    heights = heights.view(env.num_envs, 11, 17).transpose(1, 2).reshape(env.num_envs, 187)
    return torch.clip(heights, -1.0, 1.0) * 5.0


def bigdog260119_policy_frame(env: ManagerBasedRlEnv, command_name: str = "base_velocity") -> torch.Tensor:
    """Source policy single-frame order before six-frame history stacking."""
    robot = env.scene["robot"]
    command_scale = torch.tensor((2.0, 2.0, 0.25), device=env.device)

    return torch.cat(
        (
            _base_velocity_command(env, command_name) * command_scale,
            robot.data.root_link_ang_vel_b * 0.25,
            robot.data.projected_gravity_b,
            robot.data.joint_pos - robot.data.default_joint_pos,
            (robot.data.joint_vel - robot.data.default_joint_vel) * 0.05,
            env.action_manager.action,
        ),
        dim=-1,
    )


class Bigdog260119SourcePolicyHistory:
    """Six-frame source policy history in him_parkour order: newest frame first."""

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRlEnv):
        self._env = env
        self._command_name = cfg.params.get("command_name", "base_velocity")
        self._history_length = cfg.params.get("history_length", 6)
        self._frame_width = 45
        self._history = torch.zeros(
            env.num_envs,
            self._history_length,
            self._frame_width,
            device=env.device,
        )
        self._initialized = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if env_ids is None or isinstance(env_ids, slice):
            self._history.zero_()
            self._initialized.zero_()
            return
        self._history[env_ids] = 0.0
        self._initialized[env_ids] = False

    def __call__(self, env: ManagerBasedRlEnv, **_kwargs) -> torch.Tensor:
        frame = bigdog260119_policy_frame(env, command_name=self._command_name)
        uninitialized = ~self._initialized
        if uninitialized.any():
            self._history[uninitialized] = frame[uninitialized].unsqueeze(1).expand(
                -1,
                self._history_length,
                -1,
            )
            self._initialized[uninitialized] = True

        initialized = self._initialized
        if initialized.any():
            self._history[initialized, 1:] = self._history[initialized, :-1].clone()
            self._history[initialized, 0] = frame[initialized]
        return self._history.reshape(env.num_envs, self._history_length * self._frame_width)


def bigdog260119_privileged_frame(
    env: ManagerBasedRlEnv,
    command_name: str = "base_velocity",
    height_sensor_name: str = "height_scanner",
) -> torch.Tensor:
    """Source privileged critic single-frame order."""
    robot = env.scene["robot"]
    return torch.cat(
        (
            bigdog260119_policy_frame(env, command_name),
            robot.data.root_link_lin_vel_b * 2.0,
            bigdog260119_disturbance(env),
            bigdog260119_height_scan(env, sensor_name=height_sensor_name),
        ),
        dim=-1,
    )
