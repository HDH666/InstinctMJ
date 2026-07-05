"""Bigdog260119 source-task observation terms."""

from __future__ import annotations

import torch
from mjlab.envs import ManagerBasedRlEnv


def _base_velocity_command(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    command = env.command_manager.get_command(command_name)
    return command[:, :3]


def _zero_term(env: ManagerBasedRlEnv, width: int) -> torch.Tensor:
    return torch.zeros(env.num_envs, width, device=env.device)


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


def bigdog260119_privileged_frame(env: ManagerBasedRlEnv, command_name: str = "base_velocity") -> torch.Tensor:
    """Source privileged critic single-frame order."""
    robot = env.scene["robot"]
    return torch.cat(
        (
            bigdog260119_policy_frame(env, command_name),
            robot.data.root_link_lin_vel_b * 2.0,
            _zero_term(env, 3),
            _zero_term(env, 187),
        ),
        dim=-1,
    )
