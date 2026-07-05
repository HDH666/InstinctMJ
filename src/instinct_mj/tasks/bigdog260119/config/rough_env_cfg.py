"""Bigdog260119 rough task skeleton."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import mjlab.envs.mdp as mdp
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import ObservationGroupCfg as ObsGroup
from mjlab.managers import ObservationTermCfg as ObsTerm
from mjlab.managers import TerminationTermCfg as DoneTerm
from mjlab.scene import SceneCfg
from mjlab.sensor import GridPatternCfg, ObjRef, RayCastSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg
from mjlab.viewer.viewer_config import ViewerConfig

from instinct_mj.assets.bigdog260119 import BIGDOG260119_JOINT_NAMES, get_bigdog260119_robot_cfg
from instinct_mj.tasks.bigdog260119 import mdp as bigdog_mdp
from instinct_mj.terrains.height_field.hf_terrains_cfg import (
    PerlinDiscreteObstaclesTerrainCfg,
    PerlinPlaneTerrainCfg,
    PerlinPyramidSlopedTerrainCfg,
    PerlinPyramidStairsTerrainCfg,
)


@dataclass(frozen=True)
class SourceTerrainMapping:
    source_name: str
    target_name: str
    source_proportion: float
    source_scale: str


BIGDOG260119_TERRAIN_SOURCE_MAP = (
    SourceTerrainMapping("smooth slope", "smooth_slope", 0.1, "slope = difficulty * 0.4"),
    SourceTerrainMapping(
        "rough slope up", "rough_slope_up", 0.1, "slope = difficulty * 0.4, roughness = 0.01 + 0.07 * difficulty"
    ),
    SourceTerrainMapping(
        "rough slope down",
        "rough_slope_down",
        0.1,
        "slope = -difficulty * 0.4, roughness = 0.01 + 0.07 * difficulty",
    ),
    SourceTerrainMapping(
        "rough stairs up",
        "rough_stairs_up",
        0.3,
        "step_height = 0.05 + 0.18 * difficulty, step_width = 0.3",
    ),
    SourceTerrainMapping(
        "rough stairs down",
        "rough_stairs_down",
        0.3,
        "step_height = -(0.05 + 0.18 * difficulty), step_width = 0.3",
    ),
    SourceTerrainMapping(
        "discrete",
        "discrete",
        0.1,
        "height = 0.05 + 0.12 * difficulty, width = 0.5..2.0, rectangles = 20",
    ),
)


def _roughness_cfg() -> PerlinPlaneTerrainCfg:
    return PerlinPlaneTerrainCfg(
        noise_scale=(0.01, 0.08),
        noise_frequency=20,
        fractal_octaves=1,
        fractal_lacunarity=2.0,
        fractal_gain=0.25,
        centering=True,
    )


BIGDOG260119_ROUGH_TERRAINS_CFG = TerrainGeneratorCfg(
    seed=0,
    curriculum=True,
    size=(8.0, 8.0),
    border_width=30.0,
    num_rows=10,
    num_cols=10,
    add_lights=True,
    sub_terrains={
        "smooth_slope": PerlinPyramidSlopedTerrainCfg(
            proportion=0.1,
            slope_range=(0.0, 0.4),
            platform_width=3.0,
            border_width=0.0,
            horizontal_scale=0.05,
            vertical_scale=0.005,
            slope_threshold=1.5,
        ),
        "rough_slope_up": PerlinPyramidSlopedTerrainCfg(
            proportion=0.1,
            slope_range=(0.0, 0.4),
            platform_width=3.0,
            border_width=0.0,
            horizontal_scale=0.05,
            vertical_scale=0.005,
            slope_threshold=1.5,
            perlin_cfg=_roughness_cfg(),
        ),
        "rough_slope_down": PerlinPyramidSlopedTerrainCfg(
            proportion=0.1,
            slope_range=(0.0, 0.4),
            platform_width=3.0,
            inverted=True,
            border_width=0.0,
            horizontal_scale=0.05,
            vertical_scale=0.005,
            slope_threshold=1.5,
            perlin_cfg=_roughness_cfg(),
        ),
        "rough_stairs_up": PerlinPyramidStairsTerrainCfg(
            proportion=0.3,
            step_height_range=(0.05, 0.23),
            step_width=0.3,
            platform_width=3.0,
            border_width=0.0,
            horizontal_scale=0.05,
            vertical_scale=0.005,
            slope_threshold=1.5,
        ),
        "rough_stairs_down": PerlinPyramidStairsTerrainCfg(
            proportion=0.3,
            step_height_range=(0.05, 0.23),
            step_width=0.3,
            platform_width=3.0,
            inverted=True,
            border_width=0.0,
            horizontal_scale=0.05,
            vertical_scale=0.005,
            slope_threshold=1.5,
        ),
        "discrete": PerlinDiscreteObstaclesTerrainCfg(
            proportion=0.1,
            obstacle_height_mode="fixed",
            obstacle_height_range=(0.05, 0.17),
            obstacle_width_range=(0.5, 2.0),
            num_obstacles=20,
            platform_width=3.0,
            border_width=0.0,
            horizontal_scale=0.05,
            vertical_scale=0.005,
            slope_threshold=1.5,
        ),
    },
)


def _scene_cfg(play: bool) -> SceneCfg:
    return SceneCfg(
        num_envs=1 if play else 4096,
        env_spacing=2.5,
        terrain=TerrainEntityCfg(
            terrain_type="generator",
            terrain_generator=copy.deepcopy(BIGDOG260119_ROUGH_TERRAINS_CFG),
            max_init_terrain_level=0,
        ),
        entities={"robot": get_bigdog260119_robot_cfg()},
        sensors=(
            RayCastSensorCfg(
                name="height_scanner",
                frame=ObjRef(type="body", name="trunk_link", entity="robot"),
                ray_alignment="yaw",
                pattern=GridPatternCfg(size=(1.6, 1.0), resolution=0.1),
                max_distance=5.0,
                exclude_parent_body=True,
                include_geom_groups=(0,),
                debug_vis=False,
            ),
        ),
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
                    params={"command_name": "base_velocity", "height_sensor_name": "height_scanner"},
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
