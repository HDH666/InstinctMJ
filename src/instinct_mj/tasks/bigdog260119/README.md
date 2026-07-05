# Bigdog260119 命名对照

本目标任务族使用包内 `assets/resources/bigdog260119/xml/bigdog260119.xml` 作为运行时主资产，mesh 来自同级 `meshes_simplify/`。运行时不引用 `him_parkour` 路径。

## Joint 顺序

目标任务按 MJCF native joint 顺序控制 12 个关节：

```text
FR_hip_joint, FR_thigh_joint, FR_calf_joint,
FL_hip_joint, FL_thigh_joint, FL_calf_joint,
BR_hip_joint, BR_thigh_joint, BR_calf_joint,
BL_hip_joint, BL_thigh_joint, BL_calf_joint
```

源任务默认关节角按名称映射：hip 为 `0.0`，thigh 为 `0.93`，calf 为 `-1.8`。

## Body / Foot / Contact 命名

源 XML 中主 body 为 `trunk_link`；四条腿 body 分别为 `{FR,FL,BR,BL}_hip_link`、`{FR,FL,BR,BL}_thigh_link`、`{FR,FL,BR,BL}_calf_link`。

源任务 `asset.foot_name = "foot"` 对应 MJCF 中 class 为 `foot` 的末端 geom；这些 geom 没有显式 name，因此本 slice 记录脚端 body 为 `{FR,FL,BR,BL}_calf_link`。后续 contact sensor/reward slice 若需要脚端接触，应优先在目标任务内为 foot geom 建立稳定命名，再接入 mjlab `ContactSensorCfg`。

## Observation 顺序

源任务在 `him_parkour/legged_gym/envs/base/legged_robot.py` 中构造单帧 policy observation 的顺序为：

```text
cmd(3), base_ang_vel(3), projected_gravity(3),
joint_pos_rel(12), joint_vel(12), actions(12)
```

其中 `cmd` 使用 `commands[:, :3] * [2.0, 2.0, 0.25]`，`base_ang_vel` 使用 `* 0.25`，`joint_vel` 使用 `* 0.05`。目标任务将该 45 维单帧作为一个 mjlab observation term，并用 `history_length=6` 叠成 270 维 policy observation，保持帧内顺序连续，避免变成 term-major 排列。

源任务 privileged critic 单帧在同一 45 维 policy 单帧后追加：

```text
base_lin_vel(3), disturbance(3), height_scan(187)
```

目标任务当前暴露 238 维 critic observation；`disturbance` 在本 slice 中保留稳定占位，`height_scan(187)` 已接入 `height_scanner` raycast sensor，不得改变上述顺序。

## Rough terrain 对照

源任务 rough terrain 配置来自 `him_parkour/legged_gym/legged_gym/envs/base/legged_robot_config.py` 和 `legged_gym/utils/terrain.py`：

| Source terrain | Source proportion | Source scale | Target sub-terrain |
| --- | ---: | --- | --- |
| `smooth slope` | 0.1 | `slope = difficulty * 0.4`，源实现内部一半概率取反 | `smooth_slope` |
| `rough slope up` | 0.1 | `slope = difficulty * 0.4`，roughness amplitude `0.01 + 0.07 * difficulty` | `rough_slope_up` |
| `rough slope down` | 0.1 | `slope = -difficulty * 0.4`，roughness amplitude `0.01 + 0.07 * difficulty` | `rough_slope_down` |
| `rough stairs up` | 0.3 | `step_height = 0.05 + 0.18 * difficulty`，`step_width = 0.3` | `rough_stairs_up` |
| `rough stairs down` | 0.3 | `step_height = -(0.05 + 0.18 * difficulty)`，`step_width = 0.3` | `rough_stairs_down` |
| `discrete` | 0.1 | obstacle height `0.05 + 0.12 * difficulty`，width `0.5..2.0`，rectangles `20` | `discrete` |

目标任务使用 mjlab `TerrainGeneratorCfg` 和 InstinctMJ 现有 Perlin height-field subterrain cfg 复现上述有效组合；训练任务和 play/smoke 任务都使用 `terrain_type="generator"`、`size=(8.0, 8.0)`、`num_rows=10`、`num_cols=10`、`max_init_terrain_level=0`，不降级为平地。

源任务 height measurement 网格为 `measured_points_x` 17 点乘 `measured_points_y` 11 点，共 187 点。目标任务的 `height_scanner` 使用同等 `1.6m x 1.0m` yaw-aligned grid，`resolution=0.1`；critic 观测中使用 `clip(root_z - 0.5 - hit_z, -1, 1) * 5.0` 对齐源任务 `height_measurements` 缩放。

## Reward / Termination / Randomization 对照

目标任务第一版只迁移源任务权重非零的 reward/penalty；源任务权重为 `0.0` 或 `-0.0` 的项不进入本 slice 行为要求。

| Source item | Source config | Target expression | Known difference |
| --- | --- | --- | --- |
| `tracking_lin_vel` | weight `1.0`, `exp(-xy_error / 0.25)` | `bigdog_mdp.tracking_lin_vel` | 无 |
| `tracking_ang_vel` | weight `0.5`, `exp(-yaw_error / 0.25)` | `bigdog_mdp.tracking_ang_vel` | 无 |
| `lin_vel_z` | weight `-2.0` | root body-frame z linear velocity squared | 无 |
| `ang_vel_xy` | weight `-0.05` | root body-frame xy angular velocity squared | 无 |
| `orientation` | weight `-0.4` | projected gravity xy squared | 无 |
| `dof_acc` | weight `-2.5e-7` | mjlab `joint_acc` squared | mjlab 直接读 MuJoCo `qacc`，源任务用上一帧速度差分 |
| `joint_power` | weight `-2e-6` | `abs(joint_vel) * abs(qfrc_actuator)` | 使用 MuJoCo joint-space actuator force 对齐源 `torques` |
| `base_height` | weight `-5.0`, target `0.55` | root z minus `height_scanner` mean terrain height | 源任务使用独立 base-height sample grid；目标任务复用 raycast terrain samples |
| `foot_clearance` | weight `-0.01`, target `-0.35` in body frame | calf-link body-frame z error times lateral velocity | 源 foot geom 未稳定命名，目标任务用 calf-link body 近似脚端 |
| `action_rate` | weight `-0.02` | raw policy action delta squared | 无 |
| `smoothness` | weight `-0.02` | second-order raw policy action delta squared | 无 |
| `collision` | weight `-1.0`, `penalize_contacts_on=["thigh","base"]`, threshold `0.1` | `penalized_contact_forces` body contact sensor | MuJoCo contact sensor 读 body-terrain contact，不读 PhysX net contact tensor |
| `dof_pos_limits` | weight `-100.0`, hip `[-0.25,0.25]`, thigh `[-1.6,2.35]`, calf `[-2.8,-1.6]` | explicit source soft limit ranges by joint type | 无 |
| `torque_var` | weight `-1e-4`, active only near zero command | per hip/thigh/calf torque variance from `qfrc_actuator` | 使用 MuJoCo joint-space actuator force 对齐源 `torques` |
| `hip_pos` | weight `-0.5`, active only when moving | hip joint default-position squared error | 无 |

| Source termination | Source config | Target expression | Known difference |
| --- | --- | --- | --- |
| Base contact | `terminate_after_contacts_on=["base"]`, force norm `> 1.0` | `base_contact_forces` body contact sensor on `trunk_link` | MuJoCo contact sensor 替代 PhysX net contact tensor |
| Time out | `episode_length_s=20.0`, `time_out_buf` | mjlab `time_out`, `time_out=True` | 无 |

| Source randomization | Source config | Target expression | Known difference |
| --- | --- | --- | --- |
| Payload mass | `payload_mass_range=[-1,2]` on base | startup `dr.body_mass(operation="add")` on `trunk_link` | mjlab 只改 mass，不改 inertia，符合源 payload 语义 |
| COM displacement | `com_displacement_range=[-0.05,0.05]` | startup `dr.body_com_offset(operation="add")` on `trunk_link` | 无 |
| Friction | `friction_range=[0.2,1.25]` | startup `dr.geom_friction(operation="abs")` over robot geoms | 源随机 rigid shape friction；目标任务 geoms 未命名，按 robot geoms 统一随机 |
| Kp/Kd | `kp_range=[0.9,1.1]`, `kd_range=[0.9,1.1]` | reset `dr.pd_gains(operation="scale")` | 无 |
| Torque | `torque_range=[0.9,1.1]` | reset `dr.effort_limits(operation="scale")` | 源乘 torque output；目标任务等价缩放 actuator effort limit |
| Initial joint position | `default_dof_pos * uniform(0.5,1.5)` | reset `reset_joints_by_source_scale` | 无 |
| Disturbance | force range `[-30,30]`, interval `8` steps | step `apply_source_disturbance` on `trunk_link` | 目标任务缓存当前 force 并写入 critic `disturbance(3)` |
| Push robot | `push_interval_s=16`, xy velocity `[-1,1]` | interval `push_by_setting_velocity`, global interval `16s` | 无 |
