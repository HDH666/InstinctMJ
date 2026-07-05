"""Bigdog260119 asset definitions."""

from __future__ import annotations

import os

import mujoco
from mjlab.actuator import BuiltinPdActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

__file_dir__ = os.path.dirname(os.path.realpath(__file__))

BIGDOG260119_MJCF_PATH: str = os.path.join(
    __file_dir__,
    "resources/bigdog260119/xml/bigdog260119.xml",
)
BIGDOG260119_MESHES_DIR: str = os.path.join(
    __file_dir__,
    "resources/bigdog260119/meshes_simplify",
)

BIGDOG260119_JOINT_NAMES: tuple[str, ...] = (
    "FR_hip_joint",
    "FR_thigh_joint",
    "FR_calf_joint",
    "FL_hip_joint",
    "FL_thigh_joint",
    "FL_calf_joint",
    "BR_hip_joint",
    "BR_thigh_joint",
    "BR_calf_joint",
    "BL_hip_joint",
    "BL_thigh_joint",
    "BL_calf_joint",
)

BIGDOG260119_BODY_NAMES: tuple[str, ...] = (
    "trunk_link",
    "camera_link",
    "camera_1",
    "FR_hip_link",
    "FR_thigh_link",
    "FR_calf_link",
    "FL_hip_link",
    "FL_thigh_link",
    "FL_calf_link",
    "BR_hip_link",
    "BR_thigh_link",
    "BR_calf_link",
    "BL_hip_link",
    "BL_thigh_link",
    "BL_calf_link",
)

BIGDOG260119_FOOT_BODY_NAMES: tuple[str, ...] = (
    "FR_calf_link",
    "FL_calf_link",
    "BR_calf_link",
    "BL_calf_link",
)

BIGDOG260119_DEFAULT_JOINT_POS: dict[str, float] = {
    "FR_hip_joint": 0.0,
    "FR_thigh_joint": 0.93,
    "FR_calf_joint": -1.8,
    "FL_hip_joint": 0.0,
    "FL_thigh_joint": 0.93,
    "FL_calf_joint": -1.8,
    "BR_hip_joint": 0.0,
    "BR_thigh_joint": 0.93,
    "BR_calf_joint": -1.8,
    "BL_hip_joint": 0.0,
    "BL_thigh_joint": 0.93,
    "BL_calf_joint": -1.8,
}

BIGDOG260119_INIT_STATE = EntityCfg.InitialStateCfg(
    pos=(0.0, 0.0, 0.55),
    joint_pos=BIGDOG260119_DEFAULT_JOINT_POS,
    joint_vel={".*": 0.0},
)

BIGDOG260119_PD_ACTUATOR_CFG = BuiltinPdActuatorCfg(
    target_names_expr=BIGDOG260119_JOINT_NAMES,
    stiffness=80.0,
    damping=4.0,
    effort_limit=320.0,
)

BIGDOG260119_ARTICULATION = EntityArticulationInfoCfg(
    actuators=(BIGDOG260119_PD_ACTUATOR_CFG,),
    soft_joint_pos_limit_factor=1.0,
)


def get_bigdog260119_spec() -> mujoco.MjSpec:
    """Load the package-local Bigdog260119 MJCF and remove source motor controls."""
    spec = mujoco.MjSpec.from_file(BIGDOG260119_MJCF_PATH)
    for actuator in tuple(spec.actuators):
        spec.delete(actuator)
    for keyframe in tuple(spec.keys):
        spec.delete(keyframe)
    return spec


def get_bigdog260119_robot_cfg() -> EntityCfg:
    """Return a fresh Bigdog260119 robot config."""
    return EntityCfg(
        init_state=BIGDOG260119_INIT_STATE,
        spec_fn=get_bigdog260119_spec,
        articulation=BIGDOG260119_ARTICULATION,
    )
