"""Smoke test and short demo."""

from __future__ import annotations

import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-gf-screening")

from gymnasium.utils.env_checker import check_env
from stable_baselines3 import PPO

from gf_env import GFEnvironment, ProtectorLayer, RuleBasedReconfigurationPolicy


def main():
    env = GFEnvironment(max_steps=20)
    check_env(env)
    print("check_env passed")

    policy, protector = RuleBasedReconfigurationPolicy(), ProtectorLayer(action_scale=env.action_scale)
    obs, _ = env.reset(seed=7)

    for i in range(10):
        if i == 5:
            protector.player_override("reduce")

        action = protector.filter_action(policy.select_action(obs), env.current_config)
        protector.player_override("resume")
        obs, reward, terminated, truncated, info = env.step(action)

        policy.update(None, action, reward, obs, terminated or truncated)

        print(
            f"{i + 1:02d} action={action.round(2).tolist()} config={[round(x, 2) for x in info['config']]} "
            f"acc={info['result']['accuracy']:.2f} rt={info['result']['rt_normalized']:.2f} "
            f"quality={info['result']['measurement_quality_score']:.2f} reward={reward:.2f}"
        )

        if terminated or truncated:
            break

    PPO("MlpPolicy", env, n_steps=16, batch_size=8, verbose=0)
    print("PPO instantiated")


if __name__ == "__main__":
    main()
