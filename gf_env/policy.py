from abc import ABC, abstractmethod
import numpy as np

class ReconfigurationPolicy(ABC):
    @abstractmethod
    def select_action(self, observation: np.ndarray) -> np.ndarray:
        ...

    @abstractmethod
    def update(self, obs, action, reward, next_obs, done) -> None:
        ...

class RuleBasedReconfigurationPolicy(ReconfigurationPolicy):
    # Baseline policy that reacts to behavioral signs of too easy/too hard

    def __init__(self, step_size: float = 0.35):
        self.step_size = step_size

    def select_action(self, observation: np.ndarray) -> np.ndarray:
        accuracy = float(observation[0])
        rt_norm = float(observation[1])
        recent_accuracy = float(observation[3])
        recent_rt_norm = float(observation[4])
        latent_state = float(observation[5])

        # With the default estimator, a higher latent-state value means higher load.
        too_easy = accuracy > 0.85 and recent_accuracy > 0.80 and rt_norm < 0.40 and latent_state < 0.45
        too_hard = accuracy < 0.55 or recent_accuracy < 0.60 or rt_norm > 0.75 or recent_rt_norm > 0.70 or latent_state > 0.65

        if too_easy:
            delta = self.step_size
        elif too_hard:
            delta = -self.step_size
        else:
            delta = 0.0

        return np.array([delta, delta, delta, 0.6 * delta], dtype=np.float32)

    def update(self, obs, action, reward, next_obs, done) -> None:
        return None
