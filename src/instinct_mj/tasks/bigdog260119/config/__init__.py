"""Register Bigdog260119 target tasks."""

from instinct_mj.tasks.registry import register_instinct_task

from .rl_cfgs import bigdog260119_instinct_rl_cfg


def _bigdog260119_rough_env_cfg(play: bool):
    from .rough_env_cfg import bigdog260119_rough_env_cfg

    return bigdog260119_rough_env_cfg(play=play)


register_instinct_task(
    task_id="Instinct-Bigdog260119-Rough-v0",
    env_cfg_factory=lambda: _bigdog260119_rough_env_cfg(play=False),
    play_env_cfg_factory=lambda: _bigdog260119_rough_env_cfg(play=True),
    instinct_rl_cfg_factory=bigdog260119_instinct_rl_cfg,
)

register_instinct_task(
    task_id="Instinct-Bigdog260119-Rough-Play-v0",
    env_cfg_factory=lambda: _bigdog260119_rough_env_cfg(play=True),
    play_env_cfg_factory=lambda: _bigdog260119_rough_env_cfg(play=True),
    instinct_rl_cfg_factory=bigdog260119_instinct_rl_cfg,
)
