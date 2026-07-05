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

目标任务当前暴露 238 维 critic observation；`disturbance` 和 `height_scan` 在本 slice 中保留稳定占位，后续 terrain/domain randomization slice 接入实际数值时不得改变上述顺序。
