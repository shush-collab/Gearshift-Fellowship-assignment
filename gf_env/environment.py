from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from gf_mock import LatentStateEstimator, MockGFEngine, ParticipantStateManager, TrialConfig, TrialResult


NEUTRAL_OBS = np.array([0.7, 0.5, 1.0, 0.7, 0.5, 0.5, 1.0, 0.5, 0.5, 0.5, 0.5], dtype=np.float32)


class GFEnvironment(gym.Env):
    """One step is one full trial; reward measures trial informativeness."""

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        max_steps: int = 50,
        seed: int | None = None,
        render_mode: str | None = None,
        latent_estimator: LatentStateEstimator | None = None,
    ):
        super().__init__()

        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError("render_mode must be None or 'human'")
        self.render_mode = render_mode
        self.max_steps = max_steps
        self.latent_estimator = latent_estimator

        self.action_scale = 0.10

        # Continuous delta actions match adaptive reconfiguration, the policy nudges the next trial up/down instead of replacing the whole config.
        self.action_space = spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)

        # A flat Box keeps Stable-Baselines3 integration simple. The vector contains last behavior, recent behavior, a swappable latent-state estimate, quality, config.
        self.observation_space = spaces.Box(0.0, 1.0, shape=(11,), dtype=np.float32)

        super().reset(seed=seed)

        self.engine = MockGFEngine(self.np_random)
        self.state_manager = ParticipantStateManager(latent_estimator=self.latent_estimator)
        self.current_config = TrialConfig()
        self.last_result = TrialResult(1.35, 0.5, 0.7, 0.7, True, 1.0)
        self.step_count = 0
        self.last_reward = 0.0

    def reset(self, *, seed: int | None = None, options=None):
        super().reset(seed=seed)
        self.engine = MockGFEngine(self.np_random)
        self.state_manager = ParticipantStateManager(latent_estimator=self.latent_estimator)
        self.current_config = TrialConfig()
        self.last_result = TrialResult(1.35, 0.5, 0.7, 0.7, True, 1.0)
        self.step_count = 0
        self.last_reward = 0.0
        return NEUTRAL_OBS.copy(), self._info()

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        # One environment step is one participant-facing mission/trial.
        self.current_config = TrialConfig.from_array(self.current_config.as_array() + self.action_scale * action)
        self.last_result = self.engine.run_trial(self.current_config)
        self.state_manager.record_trial(self.current_config, self.last_result)
        self.step_count += 1
        self.last_reward = self._compute_reward(action)
        return self._obs(), self.last_reward, False, self.step_count >= self.max_steps, self._info()

    def _compute_reward(self, action) -> float:
        # Reward measurement quality, not raw task success.
        # Assumption: the adaptive system is useful when a trial produces interpretable middle-zone behavior. `performance` is logged, but reward comes from `measurement_quality_score` with a small penalty for abrupt reconfiguration.

        return float(self.last_result.measurement_quality_score - 0.05 * np.mean(np.abs(action)))

    def render(self):
        if self.render_mode != "human":
            return None
        print(
            f"step={self.step_count} config={np.round(self.current_config.as_array(), 2).tolist()} "
            f"acc={self.last_result.accuracy:.2f} rt={self.last_result.rt_normalized:.2f} "
            f"{self.state_manager.latent_state_name()}={self.state_manager.latent_state_estimate():.2f} "
            f"reward={self.last_reward:.2f}"
        )

    def _obs(self) -> np.ndarray:
        r = self.last_result
        obs = np.array(
            [
                r.accuracy,
                r.rt_normalized,
                float(r.completed),
                self.state_manager.recent_accuracy_mean(),
                self.state_manager.recent_rt_normalized_mean(),
                self.state_manager.latent_state_estimate(),
                r.measurement_quality_score,
                *self.current_config.as_array(),
            ],
            dtype=np.float32,
        )
        return np.clip(obs, 0.0, 1.0)

    def _info(self) -> dict:
        r = self.last_result
        return {
            "step_count": self.step_count,
            "config": self.current_config.as_array().tolist(),
            "result": {
                "reaction_time": r.reaction_time,
                "rt_normalized": r.rt_normalized,
                "accuracy": r.accuracy,
                "performance": r.performance,
                "completed": r.completed,
                "measurement_quality_score": r.measurement_quality_score,
            },
            "latent_state_name": self.state_manager.latent_state_name(),
            "latent_state_estimate": self.state_manager.latent_state_estimate(),
        }
