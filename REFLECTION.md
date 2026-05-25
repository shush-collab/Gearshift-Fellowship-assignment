# REFLECTION.md

## Section A - Explaining the Reward Function


*Explain what your reward function is doing to someone with deep knowledge of cognitive psychology but no RL background. No jargon without definition. Aim for what you could say out loud in about 10 minutes.*

The reward function scores how informative the latest trial was for estimating the participant's cognitive state.

In this implementation, the measurement-quality score is highest when accuracy is between 65 and 80 percent, normalized reaction time is between 0.35 and 0.65, and the trial is completed. Values outside those ranges are not treated as useless immediately; their score falls off gradually as they move away from the informative band. The idea is that near-perfect performance and collapsed performance are both weak measurement regimes, even though for different reasons.

The environment reward is:

measurement_quality_score - 0.05 * mean(abs(action))
```text
```

The first term is the informativeness score. The second term is a small penalty for large configuration changes, because a participant-facing task should not jump sharply between settings unless the evidence justifies it. The mock engine still logs raw `performance`, but the environment does not optimize it. Optimizing performance directly would push the task toward easier settings, which would make the data less useful for latent-state estimation.

I used cognitive load as the default latent construct. The current estimator treats lower recent accuracy, slower recent responses, and non-completion as evidence of higher load. I kept that layer swappable through `LatentStateEstimator` because the actual construct is intentionally open; another study could replace it with fatigue, arousal, attentional control, or a study-specific state without changing the environment boundary.



*Which assumption in your reward function are you most worried about, and why?*
The assumption I am most worried about is the fixed informative band. Accuracy between 65 and 80 percent and normalized reaction time between 0.35 and 0.65 are defensible for a mock environment, but real participants differ in baseline speed, motor skill, prior familiarity, fatigue, and hardware latency. In a real study, I would want these ranges to be calibrated per participant and tied to uncertainty in the latent-state estimate, rather than treated as universal thresholds.

## Section B - Three Questions

**1. Where did you draw the environment boundary, and why? What counts as one "step" - and what did you almost make a step instead?**

I drew the environment boundary around one complete participant-facing trial. I did almost made the step smaller, either one configuration field change, one browser event, or one individual response inside a trial. I rejected that because that woud've increased the complexity and i wouldn't be able to complete it on time.
This boundary is also why the observation includes the last trial's behavior, recent behavioral means, the current latent-state estimate, measurement quality, and current config. Those are the pieces the next reconfiguration decision would reasonably have.

**2. What is the biggest architectural risk in connecting this Python environment to a real jsPsych frontend running in a participant's browser? How would you mitigate it?**

The biggest risk is synchronization across the browser/Python env boundary. Gymnasium assumes a clean sequence: choose action, run step, receive result, choose next action. A jsPsych frontend does not behave remotely as cleanly. A participant can refresh the page, go idle, lose network connection, submit a result twice, or return a delayed result after the backend has already moved on. If trial results arrive out of order, the Python environment could update the wrong state, estimate the wrong latent value, or send a reconfiguration meant for trial N to trial N+1.

I would mitigate that by making trial identity explicit and immutable. Env should issue a config with a unique participant ID, session ID, trial ID, config version, and timestamp. The browser should submit exactly one result for that trial ID. The backend should reject stale, duplicate, or mismatched results instead of trying to infer intent from arrival order. I would store append-only config/result logs so the session can be reconstructed after a crash or disconnect.


**3. Looking at your own implementation: what is the thing you would most want to redesign if you had another day, and what stopped you from doing it now?**

The first thing I would redesign is the step boundary. In the browser game there may be useful moment level evidence during play, so i would look at those and build a better observation model, that keeps latency into account which the current version doesn't need to worry about. I would explore whether within-trial signals should remain summarized into the next trial decision, or whether the environment should expose a finer-grained step for a real time adaptation. After that, I would improve the mock participant model and make the reward bands participant calibrated instead of fixed.
