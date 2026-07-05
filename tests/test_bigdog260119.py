from __future__ import annotations

from pathlib import Path

import torch

import instinct_mj.tasks  # noqa: F401
from instinct_mj.assets.bigdog260119 import (
    BIGDOG260119_JOINT_NAMES,
    BIGDOG260119_MJCF_PATH,
)
from instinct_mj.tasks.registry import list_tasks, load_env_cfg
from mjlab.actuator import BuiltinPdActuatorCfg
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.actions import JointPositionActionCfg


def test_bigdog260119_tasks_are_registered() -> None:
    assert "Instinct-Bigdog260119-Rough-v0" in list_tasks()
    assert "Instinct-Bigdog260119-Rough-Play-v0" in list_tasks()


def test_bigdog260119_cfg_uses_builtin_asset_and_position_pd_contract() -> None:
    cfg = load_env_cfg("Instinct-Bigdog260119-Rough-v0")

    assert cfg.decimation == 4
    assert cfg.sim.mujoco.timestep == 0.001

    robot_cfg = cfg.scene.entities["robot"]
    assert "him_parkour" not in str(BIGDOG260119_MJCF_PATH)
    assert Path(BIGDOG260119_MJCF_PATH).exists()

    spec = robot_cfg.spec_fn()
    assert len(spec.actuators) == 0
    assert tuple(joint.name for joint in spec.joints[1:]) == BIGDOG260119_JOINT_NAMES

    assert robot_cfg.articulation is not None
    assert len(robot_cfg.articulation.actuators) == 1
    actuator_cfg = robot_cfg.articulation.actuators[0]
    assert isinstance(actuator_cfg, BuiltinPdActuatorCfg)
    assert actuator_cfg.target_names_expr == BIGDOG260119_JOINT_NAMES
    assert actuator_cfg.stiffness == 80.0
    assert actuator_cfg.damping == 4.0

    action_cfg = cfg.actions["joint_pos"]
    assert isinstance(action_cfg, JointPositionActionCfg)
    assert action_cfg.actuator_names == BIGDOG260119_JOINT_NAMES
    assert action_cfg.scale == 0.25
    assert action_cfg.use_default_offset is True


def test_bigdog260119_play_env_initializes_and_steps_zero_action() -> None:
    cfg = load_env_cfg("Instinct-Bigdog260119-Rough-Play-v0")
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    try:
        obs, _extras = env.reset()
        assert "policy" in obs
        assert env.action_space.shape == (1, 12)

        zero_action = torch.zeros(env.num_envs, 12)
        next_obs, reward, terminated, truncated, _extras = env.step(zero_action)

        assert "policy" in next_obs
        assert reward.shape == (1,)
        assert terminated.shape == (1,)
        assert truncated.shape == (1,)
    finally:
        env.close()
