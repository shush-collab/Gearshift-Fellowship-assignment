import numpy as np


class ProtectorLayer:
    # Class clips raw action values, rate-limits sudden changes, and also checks the resulting config bounds so the policy cannot push mission settings past 0-1.
    

    def __init__(self, max_action_delta: float = 0.25, action_scale: float = 0.10):
        self.max_action_delta = max_action_delta
        self.action_scale = action_scale
        self.previous_action = np.zeros(4, dtype=np.float32)
        self.override_signal = None

    def filter_action(self, proposed_action, current_config=None):
        if self.override_signal == "pause":
            return self._remember(np.zeros(4, dtype=np.float32))

        action = np.clip(np.asarray(proposed_action, dtype=np.float32), -1.0, 1.0)

        if self.override_signal == "reduce":
            action = np.minimum(action, -self.max_action_delta)

        action=np.clip(action, self.previous_action - self.max_action_delta, self.previous_action + self.max_action_delta)

        if current_config is not None:
            current = current_config.as_array()
            safe_next = np.clip(current + action * self.action_scale, 0.0, 1.0)
            action = np.clip((safe_next - current) / self.action_scale, -1.0, 1.0)
        return self._remember(action.astype(np.float32))

    def filter(self, proposed_action, current_config=None):
        return self.filter_action(proposed_action, current_config)

    def player_override(self, signal):
        if signal not in (None, "resume", "pause", "reduce"):
            raise ValueError("signal must be None, resume, pause, or reduce")
        self.override_signal = None if signal in (None, "resume") else signal

    def _remember(self, action):
        self.previous_action = action
        return action
