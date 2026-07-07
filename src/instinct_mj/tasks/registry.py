"""Task registry for Instinct-RL based mjlab tasks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from mjlab.envs import ManagerBasedRlEnvCfg

from instinct_mj.rl import InstinctRlOnPolicyRunnerCfg


# Callable[[], ManagerBasedRlEnvCfg] 表示“一个不接收参数、调用后返回
# ManagerBasedRlEnvCfg 的对象”。这里存的是 factory 函数，而不是已经创建好的
# cfg 对象；这样 import task 模块时只登记“创建方法”，真正 train/play 需要时
# 才会调用 factory 创建 env/rl cfg。
@dataclass
class _TaskCfg:
    env_cfg_factory: Callable[[], ManagerBasedRlEnvCfg]
    play_env_cfg_factory: Callable[[], ManagerBasedRlEnvCfg]
    instinct_rl_cfg_factory: Callable[[], InstinctRlOnPolicyRunnerCfg]
    runner_cls: type | None


_REGISTRY: dict[str, _TaskCfg] = {}


# 注册表模式：把公开的 task id 映射到一组 factory。后续训练/播放脚本只要知道
# task id，就能找到如何创建训练环境 cfg、播放环境 cfg、RL cfg，以及可选 runner。
def register_instinct_task(
    task_id: str,
    env_cfg_factory: Callable[[], ManagerBasedRlEnvCfg],
    play_env_cfg_factory: Callable[[], ManagerBasedRlEnvCfg],
    instinct_rl_cfg_factory: Callable[[], InstinctRlOnPolicyRunnerCfg],
    runner_cls: type | None = None,
) -> None:
    if task_id in _REGISTRY:
        raise ValueError(f"Task '{task_id}' is already registered.")
    _REGISTRY[task_id] = _TaskCfg(
        env_cfg_factory,
        play_env_cfg_factory,
        instinct_rl_cfg_factory,
        runner_cls,
    )


def list_tasks() -> list[str]:
    return sorted(_REGISTRY.keys())


def load_env_cfg(task_name: str, play: bool = False) -> ManagerBasedRlEnvCfg:
    task_cfg = _REGISTRY[task_name]
    return task_cfg.play_env_cfg_factory() if play else task_cfg.env_cfg_factory()


def load_instinct_rl_cfg(task_name: str) -> InstinctRlOnPolicyRunnerCfg:
    return _REGISTRY[task_name].instinct_rl_cfg_factory()


def load_runner_cls(task_name: str) -> type | None:
    return _REGISTRY[task_name].runner_cls
