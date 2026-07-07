"""Register Instinct Mj locomotion G1 tasks."""

from instinct_mj.tasks.registry import register_instinct_task

from .rl_cfgs import g1_locomotion_instinct_rl_cfg


def _locomotion_flat_env_cfg(play: bool):
    from .flat_env_cfg import instinct_g1_locomotion_flat_env_cfg

    return instinct_g1_locomotion_flat_env_cfg(play=play)


# register_instinct_task 需要的是“无参数 factory 函数”。_locomotion_flat_env_cfg
# 本身需要 play 参数，所以用 lambda 包一层，提前固定 play 的取值；真正的 cfg
# 仍然会等到后续调用 env_cfg_factory() 或 play_env_cfg_factory() 时才创建。
#
# play=False 是训练配置：4096 个并行环境、更高 ccd_iterations，并保留外力/推扰
# 等随机扰动。play=True 是播放/评估配置：1 个环境、较低 ccd_iterations，命令更快
# 重采样，并关闭外力/推扰，方便可视化和稳定复现。
#
# load_env_cfg(task, play=False) 会走 env_cfg_factory；load_env_cfg(task, play=True)
# 会走 play_env_cfg_factory。因此两个 task 的 play_env_cfg_factory 都固定为
# play=True：只要脚本以 play 模式加载，不管 task id 是训练版还是 Play 版，都应该
# 得到播放/评估环境。下面额外注册 "-Play" task，是为了让直接按 task id 加载
# env_cfg_factory 时也默认得到 play=True 配置。
register_instinct_task(
    task_id="Instinct-Locomotion-Flat-G1-v0",
    env_cfg_factory=lambda: _locomotion_flat_env_cfg(play=False),
    play_env_cfg_factory=lambda: _locomotion_flat_env_cfg(play=True),
    instinct_rl_cfg_factory=g1_locomotion_instinct_rl_cfg,
)

register_instinct_task(
    task_id="Instinct-Locomotion-Flat-G1-Play-v0",
    env_cfg_factory=lambda: _locomotion_flat_env_cfg(play=True),
    play_env_cfg_factory=lambda: _locomotion_flat_env_cfg(play=True),
    instinct_rl_cfg_factory=g1_locomotion_instinct_rl_cfg,
)
