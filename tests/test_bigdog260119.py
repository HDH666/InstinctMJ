from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import torch
from instinct_rl.utils.ckpt_manipulator import (
    bigdog260119_source_to_mjcf_action_permutation,
    bigdog260119_source_to_mjcf_policy_frame_permutation,
)
from instinct_rl.runners.on_policy_runner import OnPolicyRunner
from instinct_rl.storage import HIMRolloutStorage
from mjlab.actuator import BuiltinPdActuatorCfg
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.terrains.terrain_generator import TerrainGenerator

import instinct_mj.tasks  # noqa: F401
from instinct_mj.assets.bigdog260119 import (
    BIGDOG260119_JOINT_NAMES,
    BIGDOG260119_MJCF_PATH,
)
from instinct_mj.envs import InstinctRlEnv
from instinct_mj.rl import InstinctRlVecEnvWrapper
from instinct_mj.scripts.instinct_rl.play import PlayConfig, run_play
from instinct_mj.tasks.bigdog260119 import mdp as bigdog_mdp
from instinct_mj.tasks.bigdog260119.config.rough_env_cfg import (
    BIGDOG260119_ROUGH_TERRAINS_CFG,
)
from instinct_mj.tasks.bigdog260119.mdp import observations as bigdog_observations
from instinct_mj.tasks.registry import list_tasks, load_env_cfg, load_instinct_rl_cfg

SOURCE_BIGDOG260119_URDF_PATH = (
    Path(__file__).resolve().parents[2]
    / "him_parkour/legged_gym/resources/robots/bigdog260119/urdf/bigdog260119.urdf"
)


def _source_bigdog260119_dof_names() -> tuple[str, ...]:
    root = ET.parse(SOURCE_BIGDOG260119_URDF_PATH).getroot()
    return tuple(
        joint.attrib["name"]
        for joint in root.findall("joint")
        if joint.attrib.get("type") != "fixed"
    )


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
    assert BIGDOG260119_JOINT_NAMES != _source_bigdog260119_dof_names()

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
    assert action_cfg.preserve_order is False


def test_bigdog260119_action_target_order_matches_mjcf_contract() -> None:
    cfg = load_env_cfg("Instinct-Bigdog260119-Rough-Play-v0")
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    try:
        env.reset()
        action_term = env.action_manager.get_term("joint_pos")
        assert tuple(action_term.target_names) == BIGDOG260119_JOINT_NAMES
    finally:
        env.close()


def test_bigdog260119_source_checkpoint_permutation_maps_to_mjcf_contract() -> None:
    source_joint_names = _source_bigdog260119_dof_names()
    action_permutation = bigdog260119_source_to_mjcf_action_permutation()

    assert tuple(source_joint_names[index] for index in action_permutation) == BIGDOG260119_JOINT_NAMES

    source_frame = torch.arange(45)
    mjcf_frame = source_frame[bigdog260119_source_to_mjcf_policy_frame_permutation()]

    assert torch.equal(mjcf_frame[:9], source_frame[:9])
    assert (
        tuple(source_joint_names[index - 9] for index in mjcf_frame[9:21].tolist())
        == BIGDOG260119_JOINT_NAMES
    )
    assert (
        tuple(source_joint_names[index - 21] for index in mjcf_frame[21:33].tolist())
        == BIGDOG260119_JOINT_NAMES
    )
    assert (
        tuple(source_joint_names[index - 33] for index in mjcf_frame[33:45].tolist())
        == BIGDOG260119_JOINT_NAMES
    )


def test_bigdog260119_instinct_rl_cfg_uses_him_training_semantics() -> None:
    cfg = load_instinct_rl_cfg("Instinct-Bigdog260119-Rough-v0")

    assert cfg.policy.class_name == "HIMActorCritic"
    assert cfg.policy.num_one_step_obs == 45
    assert cfg.policy.actor_hidden_dims == (512, 256, 128)
    assert cfg.policy.critic_hidden_dims == (512, 256, 128)
    assert cfg.policy.estimator == {
        "enc_hidden_dims": (128, 64, 16),
        "tar_hidden_dims": (128, 64),
        "num_prototype": 32,
        "learning_rate": 1.0e-3,
    }
    assert cfg.algorithm.class_name == "HIMPPO"
    assert cfg.algorithm.optimizer_class_name == "Adam"
    assert cfg.num_steps_per_env == 100
    assert cfg.max_iterations == 200_000
    assert cfg.ckpt_manipulator == "strict_him_source_checkpoint"
    assert cfg.policy_observation_group == "policy"
    assert cfg.critic_observation_group == "critic"

    cfg_dict = cfg.to_dict()
    assert cfg_dict["policy"]["class_name"] == "HIMActorCritic"
    assert cfg_dict["policy"]["estimator"]["enc_hidden_dims"] == [128, 64, 16]
    assert cfg_dict["algorithm"]["class_name"] == "HIMPPO"
    assert cfg_dict["ckpt_manipulator"] == "strict_him_source_checkpoint"


def test_bigdog260119_rough_tasks_use_source_mapped_training_terrain() -> None:
    expected_columns = (
        ("smooth_slope", "smooth slope"),
        ("rough_slope_up", "rough slope up"),
        ("rough_slope_down", "rough slope down"),
        ("rough_stairs_up_0", "rough stairs up"),
        ("rough_stairs_up_1", "rough stairs up"),
        ("rough_stairs_up_2", "rough stairs up"),
        ("rough_stairs_down_0", "rough stairs down"),
        ("rough_stairs_down_1", "rough stairs down"),
        ("rough_stairs_down_2", "rough stairs down"),
        ("discrete", "discrete"),
    )

    for task_name in ("Instinct-Bigdog260119-Rough-v0", "Instinct-Bigdog260119-Rough-Play-v0"):
        cfg = load_env_cfg(task_name)
        terrain = cfg.scene.terrain
        assert terrain.terrain_type == "generator"
        assert terrain.max_init_terrain_level == 0
        assert terrain.terrain_generator is not None
        assert terrain.terrain_generator.size == (10.0, 10.0)
        assert terrain.terrain_generator.num_rows == 10
        assert terrain.terrain_generator.num_cols == 10

        sub_terrains = terrain.terrain_generator.sub_terrains
        assert tuple(sub_terrains) == tuple(
            column_name for column_name, _source_name in expected_columns
        )
        for column_name, _source_name in expected_columns:
            assert sub_terrains[column_name].proportion == 0.1

        sensor = next(sensor for sensor in cfg.scene.sensors if sensor.name == "height_scanner")
        assert sensor.pattern.size == (1.6, 1.0)
        assert sensor.pattern.resolution == 0.1


def test_bigdog260119_terrain_cell_spacing_matches_source_task() -> None:
    spec = mujoco.MjSpec()
    generator = TerrainGenerator(BIGDOG260119_ROUGH_TERRAINS_CFG, device="cpu")
    generator.compile(spec)

    origins = generator.terrain_origins
    assert origins.shape[:2] == (10, 10)
    assert origins[1, 0, 0] - origins[0, 0, 0] == 10.0
    assert origins[0, 1, 1] - origins[0, 0, 1] == 10.0
    for sub_terrain in BIGDOG260119_ROUGH_TERRAINS_CFG.sub_terrains.values():
        assert sub_terrain.size == (10.0, 10.0)
        assert sub_terrain.border_width == 1.0


def test_bigdog260119_reward_termination_and_randomization_contract() -> None:
    cfg = load_env_cfg("Instinct-Bigdog260119-Rough-v0")

    expected_rewards = {
        "tracking_lin_vel": 1.0,
        "tracking_ang_vel": 0.5,
        "lin_vel_z": -2.0,
        "ang_vel_xy": -0.05,
        "orientation": -0.4,
        "dof_acc": -2.5e-7,
        "joint_power": -2e-6,
        "base_height": -5.0,
        "foot_clearance": -0.01,
        "action_rate": -0.02,
        "smoothness": -0.02,
        "collision": -1.0,
        "dof_pos_limits": -100.0,
        "torque_var": -1e-4,
        "hip_pos": -0.5,
    }
    assert set(cfg.rewards) == set(expected_rewards)
    for reward_name, weight in expected_rewards.items():
        assert cfg.rewards[reward_name].weight == weight

    assert set(cfg.terminations) == {"base_contact", "time_out"}
    assert cfg.terminations["base_contact"].time_out is False
    assert cfg.terminations["time_out"].time_out is True

    expected_events = {
        "payload_mass": "startup",
        "base_com": "startup",
        "friction": "startup",
        "actuator_gains": "reset",
        "torque_limits": "reset",
        "reset_base": "reset",
        "reset_robot_joints": "reset",
        "push_robot": "interval",
        "disturbance": "step",
    }
    assert {name: term.mode for name, term in cfg.events.items()} == expected_events
    assert cfg.events["payload_mass"].params["ranges"] == (-1.0, 2.0)
    assert cfg.events["base_com"].params["ranges"] == (-0.05, 0.05)
    assert cfg.events["friction"].params["ranges"] == (0.2, 1.25)
    assert cfg.events["actuator_gains"].params["kp_range"] == (0.9, 1.1)
    assert cfg.events["actuator_gains"].params["kd_range"] == (0.9, 1.1)
    assert cfg.events["torque_limits"].params["effort_limit_range"] == (0.9, 1.1)
    assert cfg.events["reset_robot_joints"].params["position_scale_range"] == (0.5, 1.5)
    assert cfg.events["disturbance"].params["force_range"] == (-30.0, 30.0)
    assert cfg.events["disturbance"].params["interval_steps"] == 8
    assert cfg.events["push_robot"].interval_range_s == (16.0, 16.0)


def test_bigdog260119_height_scan_uses_source_meshgrid_order(monkeypatch) -> None:
    class FakeEnv:
        num_envs = 1

    raw_grid_pattern_order = torch.linspace(-0.9, 0.9, 187, dtype=torch.float32).reshape(1, 187)
    monkeypatch.setattr(
        bigdog_observations.mjlab_mdp,
        "height_scan",
        lambda env, sensor_name, offset: raw_grid_pattern_order,
    )

    height_scan = bigdog_mdp.bigdog260119_height_scan(FakeEnv())

    expected_source_order = raw_grid_pattern_order.view(1, 11, 17).transpose(1, 2).reshape(1, 187)
    expected_source_order = torch.clip(expected_source_order, -1.0, 1.0) * 5.0
    assert torch.equal(height_scan, expected_source_order)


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


def test_bigdog260119_wrapper_observation_contract() -> None:
    cfg = load_env_cfg("Instinct-Bigdog260119-Rough-Play-v0")
    env = InstinctRlEnv(cfg=cfg, device="cpu")
    wrapper = InstinctRlVecEnvWrapper(env)
    try:
        assert wrapper.num_actions == 12
        assert wrapper.num_obs == 270
        assert wrapper.num_critic_obs == 238

        obs, extras = wrapper.reset()
        assert obs.shape == (1, 270)
        assert extras["observations"]["policy"].shape == (1, 270)
        assert extras["observations"]["critic"].shape == (1, 238)

        obs_format = wrapper.get_obs_format()
        assert obs_format["policy"] == {"source_policy_history": (270,)}
        assert obs_format["critic"] == {"source_privileged_frame": (238,)}

        policy_frames = extras["observations"]["policy"].reshape(1, 6, 45)
        assert torch.allclose(policy_frames[:, 1:], policy_frames[:, :1].expand(-1, 5, -1))

        zero_action = torch.zeros(wrapper.num_envs, wrapper.num_actions, device=wrapper.device)
        next_obs, reward, dones, step_extras = wrapper.step(zero_action)

        assert next_obs.shape == (1, 270)
        assert reward.shape == (1, 1)
        assert dones.shape == (1,)
        assert step_extras["observations"]["critic"].shape == (1, 238)
        height_scan = step_extras["observations"]["critic"][:, -187:]
        assert height_scan.shape == (1, 187)
        assert height_scan.device == wrapper.device
        assert torch.isfinite(height_scan).all()
        disturbance = step_extras["observations"]["critic"][:, 48:51]
        assert disturbance.shape == (1, 3)
        assert disturbance.device == wrapper.device
        assert torch.isfinite(disturbance).all()

        next_frames = step_extras["observations"]["policy"].reshape(1, 6, 45)
        current_frame = bigdog_mdp.bigdog260119_policy_frame(env.unwrapped)
        assert torch.allclose(next_frames[:, 0], current_frame)

        reset_obs, reset_extras = wrapper.reset()
        reset_frames = reset_extras["observations"]["policy"].reshape(1, 6, 45)
        assert reset_obs.shape == (1, 270)
        assert torch.allclose(reset_frames[:, 1:], reset_frames[:, :1].expand(-1, 5, -1))
    finally:
        wrapper.close()


def test_bigdog260119_wrapper_exposes_terminal_critic_observation() -> None:
    cfg = load_env_cfg("Instinct-Bigdog260119-Rough-Play-v0")
    cfg.episode_length_s = cfg.sim.mujoco.timestep * cfg.decimation
    env = InstinctRlEnv(cfg=cfg, device="cpu")
    wrapper = InstinctRlVecEnvWrapper(env)
    try:
        wrapper.reset()
        zero_action = torch.zeros(wrapper.num_envs, wrapper.num_actions, device=wrapper.device)
        _obs, _reward, dones, extras = wrapper.step(zero_action)

        assert dones.tolist() == [1]
        terminal_critic = extras["terminal_observations"]["critic"]
        assert terminal_critic.shape == (1, 238)
        assert terminal_critic.device == wrapper.device
    finally:
        wrapper.close()


def test_bigdog260119_him_runner_completes_short_rollout_update(tmp_path) -> None:
    cfg = load_env_cfg("Instinct-Bigdog260119-Rough-v0")
    cfg.scene.num_envs = 1
    cfg.episode_length_s = cfg.sim.mujoco.timestep * cfg.decimation

    agent_cfg = load_instinct_rl_cfg("Instinct-Bigdog260119-Rough-v0")
    agent_cfg.device = "cpu"
    agent_cfg.num_steps_per_env = 2
    agent_cfg.max_iterations = 1
    agent_cfg.algorithm.num_learning_epochs = 1
    agent_cfg.algorithm.num_mini_batches = 1

    env = InstinctRlEnv(cfg=cfg, device="cpu")
    wrapper = InstinctRlVecEnvWrapper(env)
    try:
        runner = OnPolicyRunner(wrapper, agent_cfg.to_dict(), log_dir=str(tmp_path), device="cpu")
        assert isinstance(runner.alg.storage, HIMRolloutStorage)
        assert runner.alg.storage.critic_observations.shape == (2, 1, 238)
        assert runner.alg.storage.next_privileged_observations.shape == (2, 1, 238)

        obs, extras = wrapper.get_observations()
        critic_obs = extras["observations"]["critic"]
        first_terminal_critic = None
        for rollout_step in range(agent_cfg.num_steps_per_env):
            obs, critic_obs, _rewards, _dones, infos = runner.rollout_step(obs, critic_obs)
            if rollout_step == 0:
                first_terminal_critic = infos["terminal_observations"]["critic"].clone()

        assert first_terminal_critic is not None
        assert torch.allclose(
            runner.alg.storage.next_privileged_observations[0],
            first_terminal_critic,
        )

        runner.alg.compute_returns(critic_obs)
        losses, stats = runner.alg.update(0)
        assert torch.isfinite(losses["surrogate_loss"])
        assert torch.isfinite(losses["value_loss"])
        assert torch.isfinite(stats["estimation_loss"])
        assert torch.isfinite(stats["swap_loss"])
    finally:
        wrapper.close()


def test_bigdog260119_play_entrypoint_starts_on_rough_terrain_headless() -> None:
    run_play(
        "Instinct-Bigdog260119-Rough-Play-v0",
        PlayConfig(
            agent="zero",
            viewer="none",
            max_steps=2,
            num_envs=1,
            device="cpu",
        ),
    )


def test_bigdog260119_play_entrypoint_loads_source_him_checkpoint(tmp_path) -> None:
    cfg = load_env_cfg("Instinct-Bigdog260119-Rough-v0")
    cfg.scene.num_envs = 1

    agent_cfg = load_instinct_rl_cfg("Instinct-Bigdog260119-Rough-v0")
    agent_cfg.device = "cpu"
    agent_cfg.num_steps_per_env = 1

    env = InstinctRlEnv(cfg=cfg, device="cpu")
    wrapper = InstinctRlVecEnvWrapper(env)
    try:
        runner = OnPolicyRunner(wrapper, agent_cfg.to_dict(), log_dir=None, device="cpu")
        source_checkpoint = runner.alg.state_dict()
        source_checkpoint["iter"] = 3
        source_checkpoint["infos"] = {"source": "him_parkour"}
        checkpoint_path = tmp_path / "source_him_model.pt"
        torch.save(source_checkpoint, checkpoint_path)
    finally:
        wrapper.close()

    run_play(
        "Instinct-Bigdog260119-Rough-Play-v0",
        PlayConfig(
            agent="trained",
            viewer="none",
            max_steps=1,
            num_envs=1,
            device="cpu",
            checkpoint_file=str(checkpoint_path),
        ),
    )
