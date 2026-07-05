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
from mjlab.terrains import TerrainEntityCfg
from mjlab.viewer.viewer_config import ViewerConfig

from instinct_mj.assets.bigdog260119 import BIGDOG260119_JOINT_NAMES, get_bigdog260119_robot_cfg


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
    policy_terms = {
        "base_ang_vel": ObsTerm(func=mdp.base_ang_vel),
        "projected_gravity": ObsTerm(func=mdp.projected_gravity),
        "joint_pos": ObsTerm(func=mdp.joint_pos_rel),
        "joint_vel": ObsTerm(func=mdp.joint_vel_rel),
        "actions": ObsTerm(func=mdp.last_action),
    }
    critic_terms = {
        "base_lin_vel": ObsTerm(func=mdp.base_lin_vel),
        **policy_terms,
    }
    return {
        "policy": ObsGroup(
            terms=policy_terms,
            concatenate_terms=True,
            enable_corruption=False,
        ),
        "critic": ObsGroup(
            terms=critic_terms,
            concatenate_terms=True,
            enable_corruption=False,
        ),
    }


def _terminations_cfg() -> dict[str, DoneTerm]:
    return {
        "time_out": DoneTerm(func=mdp.time_out, time_out=True),
    }


def bigdog260119_rough_env_cfg(*, play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = ManagerBasedRlEnvCfg(
        scene=_scene_cfg(play=play),
        actions=_actions_cfg(),
        observations=_observations_cfg(),
        rewards={},
        terminations=_terminations_cfg(),
        commands={},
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
