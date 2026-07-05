"""Instinct-RL config placeholder for Bigdog260119 rough tasks."""

from __future__ import annotations

from instinct_mj.rl import InstinctRlActorCriticCfg, InstinctRlOnPolicyRunnerCfg, InstinctRlPpoAlgorithmCfg
from instinct_mj.tasks.config.rl_utils import default_policy_critic_normalizers


def bigdog260119_instinct_rl_cfg() -> InstinctRlOnPolicyRunnerCfg:
    return InstinctRlOnPolicyRunnerCfg(
        policy=InstinctRlActorCriticCfg(
            class_name="ActorCritic",
            init_noise_std=1.0,
            actor_hidden_dims=(256, 128, 128),
            critic_hidden_dims=(256, 128, 128),
            activation="elu",
        ),
        algorithm=InstinctRlPpoAlgorithmCfg(
            class_name="PPO",
            entropy_coef=0.01,
            num_learning_epochs=5,
            num_mini_batches=4,
            learning_rate=1.0e-3,
        ),
        normalizers=default_policy_critic_normalizers(),
        num_steps_per_env=100,
        max_iterations=5_000,
        save_interval=50,
        log_interval=10,
        experiment_name="rough_bigdog",
        run_name="",
        policy_observation_group="policy",
        critic_observation_group="critic",
    )
