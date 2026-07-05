"""Bigdog260119 source-task observation terms."""

from __future__ import annotations

import mjlab.envs.mdp as mjlab_mdp
import torch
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
