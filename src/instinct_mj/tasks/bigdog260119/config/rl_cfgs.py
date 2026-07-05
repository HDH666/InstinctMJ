"""Instinct-RL HIM config for Bigdog260119 rough tasks."""

from __future__ import annotations

from instinct_mj.rl import InstinctRlHimActorCriticCfg, InstinctRlOnPolicyRunnerCfg, InstinctRlPpoAlgorithmCfg
from instinct_mj.tasks.config.rl_utils import default_policy_critic_normalizers


def bigdog260119_instinct_rl_cfg() -> InstinctRlOnPolicyRunnerCfg:
    return InstinctRlOnPolicyRunnerCfg(
        policy=InstinctRlHimActorCriticCfg(
            init_noise_std=1.0,
            num_one_step_obs=45,
            actor_hidden_dims=(512, 256, 128),
            critic_hidden_dims=(512, 256, 128),
            activation="elu",
            estimator={
                "enc_hidden_dims": (128, 64, 16),
                "tar_hidden_dims": (128, 64),
                "num_prototype": 32,
                "learning_rate": 1.0e-3,
            },
        ),
        algorithm=InstinctRlPpoAlgorithmCfg(
            class_name="HIMPPO",
            entropy_coef=0.01,
            num_learning_epochs=5,
            num_mini_batches=4,
            learning_rate=1.0e-3,
            optimizer_class_name="Adam",
        ),
        normalizers=default_policy_critic_normalizers(),
        num_steps_per_env=100,
        max_iterations=200_000,
        save_interval=50,
        log_interval=10,
        experiment_name="rough_bigdog",
        run_name="",
        ckpt_manipulator="strict_him_source_checkpoint",
        policy_observation_group="policy",
        critic_observation_group="critic",
    )
