"""Bigdog260119 rough task skeleton."""

from __future__ import annotations

import mjlab.envs.mdp as mdp
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import ObservationGroupCfg as ObsGroup
from mjlab.managers import ObservationTermCfg as ObsTerm
from mjlab.managers import TerminationTermCfg as DoneTerm
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.viewer.viewer_config import ViewerConfig

from instinct_mj.assets.bigdog260119 import BIGDOG260119_JOINT_NAMES, get_bigdog260119_robot_cfg
from instinct_mj.tasks.bigdog260119 import mdp as bigdog_mdp


def _scene_cfg(play: bool) -> SceneCfg:
    return SceneCfg(
        num_envs=1 if play else 4096,
        env_spacing=2.5,
        terrain=TerrainEntityCfg(terrain_type="plane"),
        entities={"robot": get_bigdog260119_robot_cfg()},
        extent=2.0,
    )


def _actions_cfg() -> dict[str, JointPositionActionCfg]:
    return {
        "joint_pos": JointPositionActionCfg(
            entity_name="robot",
            actuator_names=BIGDOG260119_JOINT_NAMES,
            scale=0.25,
            use_default_offset=True,
        )
    }


def _observations_cfg() -> dict[str, ObsGroup]:
    return {
        "policy": ObsGroup(
            terms={
                "source_policy_frame": ObsTerm(
                    func=bigdog_mdp.bigdog260119_policy_frame,
                    params={"command_name": "base_velocity"},
                    history_length=6,
                    flatten_history_dim=True,
                ),
            },
            concatenate_terms=True,
            enable_corruption=False,
        ),
        "critic": ObsGroup(
            terms={
                "source_privileged_frame": ObsTerm(
                    func=bigdog_mdp.bigdog260119_privileged_frame,
                    params={"command_name": "base_velocity"},
                ),
            },
            concatenate_terms=True,
            enable_corruption=False,
        ),
    }


def _terminations_cfg() -> dict[str, DoneTerm]:
    return {
        "time_out": DoneTerm(func=mdp.time_out, time_out=True),
    }


def _commands_cfg() -> dict[str, UniformVelocityCommandCfg]:
    return {
        "base_velocity": UniformVelocityCommandCfg(
            entity_name="robot",
            resampling_time_range=(10.0, 10.0),
            heading_command=True,
            ranges=UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-1.0, 1.0),
                lin_vel_y=(-0.6, 0.6),
                ang_vel_z=(-1.5, 1.5),
                heading=(-3.14, 3.14),
            ),
        )
    }


def bigdog260119_rough_env_cfg(*, play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = ManagerBasedRlEnvCfg(
        scene=_scene_cfg(play=play),
        actions=_actions_cfg(),
        observations=_observations_cfg(),
        rewards={},
        terminations=_terminations_cfg(),
        commands=_commands_cfg(),
        curriculum={},
        viewer=ViewerConfig(
            lookat=(0.0, 0.0, 0.0),
            distance=1.8,
            elevation=-10.0,
            azimuth=45.0,
            origin_type=ViewerConfig.OriginType.ASSET_ROOT,
            entity_name="robot",
        ),
        sim=SimulationCfg(
            mujoco=MujocoCfg(
                timestep=0.001,
                integrator="implicitfast",
                cone="elliptic",
                impratio=100.0,
                solver="newton",
                iterations=10,
                ls_iterations=20,
                ccd_iterations=50,
            ),
        ),
        decimation=4,
        episode_length_s=20.0,
    )
    cfg.monitors = {}
    cfg.run_name = "Bigdog260119Rough"
    return cfg
