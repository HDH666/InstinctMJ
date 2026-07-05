"""Bigdog260119 source-task reward terms."""

from __future__ import annotations

import torch
from mjlab.managers import SceneEntityCfg
from mjlab.sensor import ContactSensor, RayCastSensor
from mjlab.utils.lab_api.math import quat_apply_inverse


def tracking_lin_vel(
    env,
    command_name: str,
    tracking_sigma: float = 0.25,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    lin_vel_error = torch.sum(torch.square(command[:, :2] - asset.data.root_link_lin_vel_b[:, :2]), dim=1)
    return torch.exp(-lin_vel_error / tracking_sigma)


def tracking_ang_vel(
    env,
    command_name: str,
    tracking_sigma: float = 0.25,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    ang_vel_error = torch.square(command[:, 2] - asset.data.root_link_ang_vel_b[:, 2])
    return torch.exp(-ang_vel_error / tracking_sigma)


def lin_vel_z(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    return torch.square(asset.data.root_link_lin_vel_b[:, 2])


def ang_vel_xy(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.root_link_ang_vel_b[:, :2]), dim=1)


def orientation(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.projected_gravity_b[:, :2]), dim=1)


def dof_acc(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.joint_acc[:, asset_cfg.joint_ids]), dim=1)


def _joint_torque(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    return asset.data.qfrc_actuator[:, asset_cfg.joint_ids]


def joint_power(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    joint_vel = asset.data.joint_vel[:, asset_cfg.joint_ids]
    return torch.sum(torch.abs(joint_vel) * torch.abs(_joint_torque(env, asset_cfg)), dim=1)


def base_height(
    env,
    sensor_name: str,
    base_height_target: float = 0.55,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    sensor: RayCastSensor = env.scene[sensor_name]
    hit_z = sensor.data.hit_pos_w[..., 2]
    hit_z = torch.where(sensor.data.distances < 0.0, 0.0, hit_z)
    terrain_height = hit_z.mean(dim=1)
    measured_height = asset.data.root_link_pos_w[:, 2] - terrain_height
    return torch.square(measured_height - base_height_target)


def foot_clearance(
    env,
    clearance_height_target: float = -0.35,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    foot_pos = asset.data.body_link_pos_w[:, asset_cfg.body_ids, :]
    foot_vel = asset.data.body_link_lin_vel_w[:, asset_cfg.body_ids, :]
    root_pos = asset.data.root_link_pos_w.unsqueeze(1)
    root_vel = asset.data.root_link_lin_vel_w.unsqueeze(1)
    root_quat = asset.data.root_link_quat_w

    rel_pos = foot_pos - root_pos
    rel_vel = foot_vel - root_vel
    num_envs, num_feet = rel_pos.shape[:2]
    quat = root_quat.unsqueeze(1).expand(-1, num_feet, -1).reshape(-1, 4)
    foot_pos_b = quat_apply_inverse(quat, rel_pos.reshape(-1, 3)).reshape(num_envs, num_feet, 3)
    foot_vel_b = quat_apply_inverse(quat, rel_vel.reshape(-1, 3)).reshape(num_envs, num_feet, 3)

    height_error = torch.square(foot_pos_b[:, :, 2] - clearance_height_target)
    lateral_vel = torch.sqrt(torch.sum(torch.square(foot_vel_b[:, :, :2]), dim=2))
    return torch.sum(height_error * lateral_vel, dim=1)


def action_rate(env) -> torch.Tensor:
    return torch.sum(torch.square(env.action_manager.prev_action - env.action_manager.action), dim=1)


def smoothness(env) -> torch.Tensor:
    action_acc = env.action_manager.action - 2.0 * env.action_manager.prev_action + env.action_manager.prev_prev_action
    return torch.sum(torch.square(action_acc), dim=1)


def collision(env, sensor_name: str, threshold: float = 0.1) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene[sensor_name]
    force_history = contact_sensor.data.force_history
    if force_history is not None:
        force_norm = torch.max(torch.linalg.vector_norm(force_history, dim=-1), dim=2)[0]
    else:
        force = contact_sensor.data.force
        assert force is not None
        force_norm = torch.linalg.vector_norm(force, dim=-1)
    return torch.sum((force_norm > threshold).float(), dim=1)


def dof_pos_limits(
    env,
    soft_hip_pos_limit: tuple[float, float],
    soft_thigh_pos_limit: tuple[float, float],
    soft_calf_pos_limit: tuple[float, float],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    joint_pos = asset.data.joint_pos[:, asset_cfg.joint_ids]
    limit_values = (
        soft_hip_pos_limit,
        soft_thigh_pos_limit,
        soft_calf_pos_limit,
        soft_hip_pos_limit,
        soft_thigh_pos_limit,
        soft_calf_pos_limit,
        soft_hip_pos_limit,
        soft_thigh_pos_limit,
        soft_calf_pos_limit,
        soft_hip_pos_limit,
        soft_thigh_pos_limit,
        soft_calf_pos_limit,
    )
    limits = torch.tensor(limit_values, device=env.device, dtype=joint_pos.dtype).unsqueeze(0)
    out_of_limits = -(joint_pos - limits[..., 0]).clip(max=0.0)
    out_of_limits += (joint_pos - limits[..., 1]).clip(min=0.0)
    return torch.sum(out_of_limits, dim=1)


def torque_var(
    env,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    torques = _joint_torque(env, asset_cfg)
    command = env.command_manager.get_command(command_name)
    standing = (torch.norm(command[:, :2], dim=1) < 0.05) & (torch.abs(command[:, 2]) < 0.05)
    hip_var = torch.var(torch.abs(torques[:, [0, 3, 6, 9]]), dim=1)
    thigh_var = torch.var(torques[:, [1, 4, 7, 10]], dim=1)
    calf_var = torch.var(torques[:, [2, 5, 8, 11]], dim=1)
    return (hip_var + thigh_var + calf_var) * standing.float()


def hip_pos(
    env,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    moving = (torch.norm(command[:, :2], dim=1) > 0.2) | (torch.abs(command[:, 2]) > 0.2)
    hip_error = torch.sum(
        torch.square(asset.data.joint_pos[:, [0, 3, 6, 9]] - asset.data.default_joint_pos[:, [0, 3, 6, 9]]),
        dim=1,
    )
    return hip_error * moving.float()
