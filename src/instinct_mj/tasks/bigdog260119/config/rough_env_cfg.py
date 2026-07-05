"""Bigdog260119 rough task skeleton."""

from __future__ import annotations

import copy
from dataclasses import dataclass

from mjlab.envs import ManagerBasedRlEnvCfg
import mjlab.envs.mdp as mdp
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import EventTermCfg as EventTerm
from mjlab.managers import ObservationGroupCfg as ObsGroup
from mjlab.managers import ObservationTermCfg as ObsTerm
from mjlab.managers import RewardTermCfg as RewTerm
from mjlab.managers import SceneEntityCfg
from mjlab.managers import TerminationTermCfg as DoneTerm
from mjlab.scene import SceneCfg
from mjlab.sensor import (
    ContactMatch,
    ContactSensorCfg,
    GridPatternCfg,
    ObjRef,
    RayCastSensorCfg,
)
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg
from mjlab.viewer.viewer_config import ViewerConfig

from instinct_mj.assets.bigdog260119 import (
    BIGDOG260119_FOOT_BODY_NAMES,
    BIGDOG260119_JOINT_NAMES,
    get_bigdog260119_robot_cfg,
)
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
    base_contact_forces = ContactSensorCfg(
        name="base_contact_forces",
        primary=ContactMatch(mode="body", pattern="trunk_link", entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="maxforce",
        history_length=4,
    )
    penalized_contact_forces = ContactSensorCfg(
        name="penalized_contact_forces",
        primary=ContactMatch(
            mode="body",
            pattern=("trunk_link", ".*_thigh_link"),
            entity="robot",
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="maxforce",
        history_length=4,
    )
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
            base_contact_forces,
            penalized_contact_forces,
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
        "base_contact": DoneTerm(
            func=bigdog_mdp.base_contact,
            params={"sensor_name": "base_contact_forces", "threshold": 1.0},
        ),
        "time_out": DoneTerm(func=mdp.time_out, time_out=True),
    }


def _events_cfg() -> dict[str, EventTerm]:
    return {
        "payload_mass": EventTerm(
            func=dr.body_mass,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names="trunk_link"),
                "operation": "add",
                "ranges": (-1.0, 2.0),
            },
        ),
        "base_com": EventTerm(
            func=dr.body_com_offset,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names="trunk_link"),
                "operation": "add",
                "ranges": (-0.05, 0.05),
            },
        ),
        "friction": EventTerm(
            func=dr.geom_friction,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "operation": "abs",
                "ranges": (0.2, 1.25),
                "shared_random": True,
            },
        ),
        "actuator_gains": EventTerm(
            func=dr.pd_gains,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "operation": "scale",
                "kp_range": (0.9, 1.1),
                "kd_range": (0.9, 1.1),
            },
        ),
        "torque_limits": EventTerm(
            func=dr.effort_limits,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "operation": "scale",
                "effort_limit_range": (0.9, 1.1),
            },
        ),
        "reset_base": EventTerm(
            func=mdp.reset_root_state_uniform,
            mode="reset",
            params={
                "pose_range": {"x": (-1.0, 1.0), "y": (-1.0, 1.0)},
                "velocity_range": {
                    "x": (-0.5, 0.5),
                    "y": (-0.5, 0.5),
                    "z": (-0.5, 0.5),
                    "roll": (-0.5, 0.5),
                    "pitch": (-0.5, 0.5),
                    "yaw": (-0.5, 0.5),
                },
            },
        ),
        "reset_robot_joints": EventTerm(
            func=bigdog_mdp.reset_joints_by_source_scale,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    joint_names=BIGDOG260119_JOINT_NAMES,
                    preserve_order=True,
                ),
                "position_scale_range": (0.5, 1.5),
                "velocity_range": (0.0, 0.0),
            },
        ),
        "push_robot": EventTerm(
            func=mdp.push_by_setting_velocity,
            mode="interval",
            interval_range_s=(16.0, 16.0),
            is_global_time=True,
            params={"velocity_range": {"x": (-1.0, 1.0), "y": (-1.0, 1.0)}},
        ),
        "disturbance": EventTerm(
            func=bigdog_mdp.apply_source_disturbance,
            mode="step",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names="trunk_link"),
                "force_range": (-30.0, 30.0),
                "interval_steps": 8,
            },
        ),
    }


def _rewards_cfg() -> dict[str, RewTerm]:
    robot_joints = SceneEntityCfg(
        "robot",
        joint_names=BIGDOG260119_JOINT_NAMES,
        preserve_order=True,
    )
    feet = SceneEntityCfg(
        "robot",
        body_names=BIGDOG260119_FOOT_BODY_NAMES,
        preserve_order=True,
    )
    return {
        "tracking_lin_vel": RewTerm(
            func=bigdog_mdp.tracking_lin_vel,
            weight=1.0,
            params={"command_name": "base_velocity", "tracking_sigma": 0.25},
        ),
        "tracking_ang_vel": RewTerm(
            func=bigdog_mdp.tracking_ang_vel,
            weight=0.5,
            params={"command_name": "base_velocity", "tracking_sigma": 0.25},
        ),
        "lin_vel_z": RewTerm(func=bigdog_mdp.lin_vel_z, weight=-2.0),
        "ang_vel_xy": RewTerm(func=bigdog_mdp.ang_vel_xy, weight=-0.05),
        "orientation": RewTerm(func=bigdog_mdp.orientation, weight=-0.4),
        "dof_acc": RewTerm(
            func=bigdog_mdp.dof_acc,
            weight=-2.5e-7,
            params={"asset_cfg": robot_joints},
        ),
        "joint_power": RewTerm(
            func=bigdog_mdp.joint_power,
            weight=-2e-6,
            params={"asset_cfg": robot_joints},
        ),
        "base_height": RewTerm(
            func=bigdog_mdp.base_height,
            weight=-5.0,
            params={"sensor_name": "height_scanner", "base_height_target": 0.55},
        ),
        "foot_clearance": RewTerm(
            func=bigdog_mdp.foot_clearance,
            weight=-0.01,
            params={"asset_cfg": feet, "clearance_height_target": -0.35},
        ),
        "action_rate": RewTerm(func=bigdog_mdp.action_rate, weight=-0.02),
        "smoothness": RewTerm(func=bigdog_mdp.smoothness, weight=-0.02),
        "collision": RewTerm(
            func=bigdog_mdp.collision,
            weight=-1.0,
            params={"sensor_name": "penalized_contact_forces", "threshold": 0.1},
        ),
        "dof_pos_limits": RewTerm(
            func=bigdog_mdp.dof_pos_limits,
            weight=-100.0,
            params={
                "asset_cfg": robot_joints,
                "soft_hip_pos_limit": (-0.25, 0.25),
                "soft_thigh_pos_limit": (-1.6, 2.35),
                "soft_calf_pos_limit": (-2.8, -1.6),
            },
        ),
        "torque_var": RewTerm(
            func=bigdog_mdp.torque_var,
            weight=-1e-4,
            params={"command_name": "base_velocity", "asset_cfg": robot_joints},
        ),
        "hip_pos": RewTerm(
            func=bigdog_mdp.hip_pos,
            weight=-0.5,
            params={"command_name": "base_velocity", "asset_cfg": robot_joints},
        ),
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
        events=_events_cfg(),
        rewards=_rewards_cfg(),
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
