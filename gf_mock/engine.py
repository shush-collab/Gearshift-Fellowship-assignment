from __future__ import annotations
from dataclasses import dataclass
from typing import Protocol, Sequence
import numpy as np


def score_in_band(value: float, good_min: float, good_max: float) -> float:
    if good_min <= value <= good_max:
        return 1.0
    closest_edge = good_min if value < good_min else good_max
    room_to_edge = good_min if value < good_min else 1.0 - good_max
    if room_to_edge <= 0.0:
        return 0.0
    return float(np.clip(1.0 - abs(value - closest_edge) / room_to_edge, 0.0, 1.0))


def measurement_quality(accuracy: float, rt_normalized: float, completed: bool) -> float:
    # Good measurement is somewhere in the middle
    accuracy_fit = score_in_band(accuracy, 0.65, 0.80)
    timing_fit = score_in_band(rt_normalized, 0.35, 0.65)
    finish_credit = float(completed)

    quality = (0.45 * accuracy_fit) + (0.40 * timing_fit) + (0.15 * finish_credit)
    return float(np.clip(quality, 0.0, 1.0))


@dataclass(frozen=True)
class TrialConfig:
    # mission settings. Each value stays between 0 and 1

    # The four game knobs we can change before each trial.
    difficulty: float = 0.5
    time_pressure: float = 0.5
    distraction: float = 0.5
    context_shift: float = 0.5

    def as_array(self) -> np.ndarray:
        return np.array(
            [self.difficulty, self.time_pressure, self.distraction, self.context_shift],
            dtype=np.float32,
        )

    def clipped(self) -> "TrialConfig":
        return self.from_array(self.as_array())

    @classmethod
    def from_array(cls, values: np.ndarray) -> "TrialConfig":
        safe_values = np.clip(np.asarray(values, dtype=np.float32), 0.0, 1.0)
        return cls(*(float(x) for x in safe_values[:4]))


@dataclass(frozen=True)
class TrialResult:
    reaction_time: float
    rt_normalized: float
    accuracy: float
    performance: float  # raw task success, logged but not maximized
    completed: bool
    measurement_quality_score: float


class LatentStateEstimator(Protocol):
    name: str

    def estimate(self, history: Sequence[tuple[TrialConfig, TrialResult]]) -> float:
        ...


class CognitiveLoadEstimator:
    name = "cognitive_load"

    def estimate(self, history: Sequence[tuple[TrialConfig, TrialResult]]) -> float:
        # Swappable latent construct: this default treats lower accuracy, slower
        # responses, and non-completion as evidence of higher cognitive load.
        if not history:
            return 0.50

        finish_rate = np.mean([float(r.completed) for _, r in history])
        miss_rate = 1.0 - float(np.mean([r.accuracy for _, r in history]))
        slow_down = float(np.mean([r.rt_normalized for _, r in history]))
        drop_rate = 1.0 - finish_rate

        load = 0.25 + (0.35 * miss_rate) + (0.35 * slow_down) + (0.20 * drop_rate)
        return float(np.clip(load, 0.0, 1.0))


class MockGFEngine:
    def __init__(self, rng: np.random.Generator | None = None):
        self.rng = rng or np.random.default_rng()

    def run_trial(self, config: TrialConfig) -> TrialResult:
        difficulty, pace, clutter, switching=config.clipped().as_array()

        # "how hard was the race?" number.
        challenge=float((0.40*difficulty)+(0.25* pace)+(0.20*clutter)+ (0.15*switching))

        # Harder races should lower accuracy.
        base_accuracy=(0.98 -(0.42*challenge)-(0.08*pace)-(0.07*clutter)-(0.05*switching))
        accuracy_jitter= self.rng.normal(0.0, 0.04 + (0.04 * clutter))
        accuracy=np.clip(base_accuracy +accuracy_jitter, 0.0, 1.0)

        # Time pressure sometimes makes the player rush or hesitate.
        timing_swing= 0.0
        if self.rng.random() < 0.25 * pace:
            timing_swing=self.rng.choice([-0.18, 0.18])

        # Harder races should usually take longer.
        base_rt=0.25 +(0.60 * challenge) +(0.08 * switching)
        rt_jitter=self.rng.normal(0.0, 0.06 + (0.08 * pace))
        rt_normalized=np.clip(base_rt + timing_swing + rt_jitter, 0.0, 1.0)

        strain=max(0.0, challenge - 0.55)
        finish_chance=1.0- (0.45 * strain)-(0.10 * (pace + clutter))
        completed=bool(self.rng.random()<np.clip(finish_chance, 0.05, 0.99))

        # Performance is just the visible score. Reward uses measurement quality.
        timing_credit = 1.0 - (0.25 * abs(rt_normalized - 0.5))
        finish_multiplier = 1.0 if completed else 0.45
        performance = float(np.clip(accuracy*timing_credit*finish_multiplier, 0.0, 1.0))

        quality = measurement_quality(float(accuracy), float(rt_normalized), completed)

        return TrialResult(
            reaction_time=float(0.35+ (2.0*rt_normalized)),
            rt_normalized=float(rt_normalized),
            accuracy=float(accuracy),
            performance=performance,
            completed=completed,
            measurement_quality_score=quality,
        )


class ParticipantStateManager:
    def __init__(self, history_window: int = 5, latent_estimator: LatentStateEstimator | None = None):
        self.history_window=history_window
        self.latent_estimator = latent_estimator or CognitiveLoadEstimator()
        self.history: list[tuple[TrialConfig, TrialResult]] = []

    def record_trial(self, config: TrialConfig, result: TrialResult) -> None:
        self.history.append((config.clipped(), result))

    def recent_history(self, n: int | None = None) -> list[tuple[TrialConfig, TrialResult]]:
        return self.history[-(n or self.history_window) :]

    def recent_accuracy_mean(self) -> float:
        recent = self.recent_history()
        return float(np.mean([r.accuracy for _, r in recent])) if recent else 0.70

    def recent_rt_normalized_mean(self) -> float:
        recent = self.recent_history()
        return float(np.mean([r.rt_normalized for _, r in recent])) if recent else 0.50

    def latent_state_name(self) -> str:
        return self.latent_estimator.name

    def latent_state_estimate(self) -> float:
        # Keep the state manager independent of the specific cognitive construct.
        return float(np.clip(self.latent_estimator.estimate(self.recent_history()), 0.0, 1.0))

    def latent_cognitive_load_estimate(self) -> float:
        # Backward-compatible alias for the default estimator used in this scaffold.
        return self.latent_state_estimate()
