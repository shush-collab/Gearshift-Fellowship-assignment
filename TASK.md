# TASK.md — Gearshift Fellowship Screening Task
### Full Specification

**Time estimate:** 4–6 hours  
**Submission:** GitHub repo (public or shared with gearshiftfellowship@gmail.com)  
**Deadline:** [TO BE FILLED IN — recommend 7 days from the date you receive this]  
**One required email before you start:** See Part 0 below.

---

## Background

The Gearshift Fellowship (GF) platform is a Mario Kart-style cognitive research game. The frontend is built in jsPsych (browser-based JavaScript); the backend manages trial configuration files that define the parameters of each game mission — things like difficulty, time pressure, and environmental context.

The platform is designed to track something about a participant's cognitive state over time and use that to reconfigure the game adaptively, trial by trial. We have intentionally not told you what that cognitive construct is. That ambiguity is part of the task.

Your job is to build a **minimal but real** Gymnasium-compatible adaptive environment that wraps a simplified stand-in for this system. The actual GF game is not provided — you will design and build a lightweight mock backend yourself based on the loose specification below. The architectural decisions you make here are the ones we will build on with the real system.

This is not a toy exercise. We are evaluating your judgment about where to draw system boundaries, how to handle the async gap between a browser-based game and a Python RL loop, and whether your code is something a research team can maintain and extend. We are also evaluating whether you can think *with* us — not just implement *for* us.

---

## Part 0 — One Question (required, before you write any code)

Before you start building, email us **one question** at gearshiftfellowship@gmail.com with subject line `[Screening Question]`.

It must be the single most important thing you would need to know in order to make the right design decisions for the observation space, action space, and reward function. We will answer it. Your question is part of the evaluation — we are looking for whether you can identify the crux of an underspecified problem, not just implement around the ambiguity.

Rules for your question:
- One question only. Not two questions disguised as one.
- It must not be answerable by re-reading this document.
- It must be something where getting the wrong answer would cause you to build the wrong system.

We will reply within 24 hours. Do not start coding until you have our answer.

---

## Part 1 — Mock Backend (required, your design)

Implement the `gf_mock/engine.py` module. The spec below is intentionally loose — your design choices are part of what we are evaluating.

**What the mock must do:**

**1. A configuration object**  
Define a configuration object (dataclass or similar) that captures the game parameters you believe matter for an adaptive cognitive task. You decide what fields exist and why. There is no canonical answer — but your choices should be defensible. Document them in a comment.

**2. A task engine**  
A class that accepts a configuration and returns behavioral signals from a simulated participant. Requirements:
- The simulation does not need to be psychologically accurate
- It needs to be plausible enough that an RL policy interacting with it would face a non-trivial optimization problem (i.e., random actions should not perform as well as good ones)
- It must return at minimum: a reaction-time-like signal, an accuracy-like signal, and something representing reward or performance
- It must return a `completed: bool`

**3. A state manager**  
A class that tracks trial history for a participant session. It must expose:
- A method to record each trial (config + result)
- A method to retrieve recent history
- A method that returns at least one estimate of a latent participant variable over time — you decide what that variable is and how to estimate it. Justify the choice in a comment.

**Constraint:** Do not over-engineer this. The mock is scaffolding, not the deliverable. We will know if you spent three hours on it.

---

## Part 2 — Gymnasium Environment (required)

Implement `GFEnvironment(gymnasium.Env)` in `gf_env/environment.py`.

**Observation space**  
Must include at minimum:
- The last trial's behavioral signals
- The current latent estimate from your state manager

Beyond that, your choice — but document the reasoning in a comment. What did you include, and what did you deliberately leave out?

**Action space**  
A space representing changes to your configuration object. You decide whether it is continuous or discrete and at what granularity. Document why — this is a non-trivial decision with real consequences for what policies can be trained.

**`reset()`**  
Initialise or restart a participant session. Return the initial observation.

**`step(action)`**  
Apply the action, run a trial via the task engine, update the state manager, and return:
```python
(observation, reward, terminated, truncated, info)
```

**Reward function**  
Define a reward function that reflects at least one plausible research objective. State your assumption explicitly in a docstring. There is no correct answer — but there are indefensible ones.

**`render()`**  
Optional but appreciated — even a simple text-mode print of current state is useful for debugging.

**Requirements:**
- Must pass `gymnasium.utils.env_checker.check_env(env)` without errors
- Must be compatible with at least one Stable-Baselines3 policy
- Demonstrate both in `example_run.py`

---

## Part 3 — Reconfiguration Policy Hook (required)

Implement a `ReconfigurationPolicy` abstract base class in `gf_env/policy.py`:

```python
from abc import ABC, abstractmethod
import numpy as np

class ReconfigurationPolicy(ABC):
    @abstractmethod
    def select_action(self, observation: np.ndarray) -> np.ndarray:
        ...

    @abstractmethod
    def update(self, obs, action, reward, next_obs, done) -> None:
        ...
```

Then implement one concrete policy. A random baseline is the minimum; a simple rule-based policy that reacts to recent behavioral signals is preferred. The sophistication of the policy is not the point. The cleanliness and swappability of the interface is.

---

## Part 4 — Protector Layer (required)

Implement a `ProtectorLayer` class in `gf_env/protector.py` that sits **between** the policy and the environment `step()` call. It must enforce:

- Hard bounds on all configuration parameters (min/max clipping)
- A maximum rate-of-change per parameter per trial — no jarring sudden reconfiguration between consecutive trials
- A `player_override(signal)` method — stub the implementation if needed, but the interface must exist and be plumbed into the call chain

The protector layer must be impossible to bypass in your `example_run.py`. Show it sitting in the right place.

---

## Part 5 — Reflection (required, and the most important part)

Write `REFLECTION.md`. It has two sections.

**Section A — Explain your reward function to a cognitive scientist**

Write a short explanation of what your reward function is doing — written for someone who has deep knowledge of cognitive psychology but no background in reinforcement learning. No RL jargon without definition. The goal is not to simplify — it is to translate.

Then answer: which assumption in your reward function are you most worried about, and why?

Aim for what you could say out loud in about 10 minutes.

**Section B — Three questions**

Answer each in a paragraph:

1. Where did you draw the environment boundary, and why? What counts as one "step" — and what did you almost make a step instead?

2. What is the biggest architectural risk in connecting this Python environment to a real jsPsych frontend running in a participant's browser? How would you mitigate it?

3. Looking at your own implementation: what is the thing you would most want to redesign if you had another day, and what stopped you from doing it now?

There are no wrong answers. We are evaluating the quality of your thinking, not the polish of your prose.

---

## Evaluation Criteria

| Criterion | Weight | What we look for |
|---|---|---|
| Pre-task question (Part 0) | **High** | Identifies the real crux, not a surface clarification |
| Environment correctness | **High** | Passes `check_env`, clean step/reset, no silent failures |
| Mock backend design | **High** | Defensible choices, appropriate scope, not over-engineered |
| Boundary reasoning | **High** | Action/observation space choices are justified, not arbitrary |
| Modularity | **High** | Policy, protector, and env are genuinely decoupled |
| Reflection — translation | **High** | Can explain RL concepts without RL vocabulary |
| Reflection — self-critique | Medium | Honest about tradeoffs, not defensive |
| Protector layer | Medium | Non-trivial, sits in the right place in the call chain |
| Code quality | Medium | Readable, documented, testable |

---

## Submission Structure

Your submitted repository should contain at minimum:

```
gf_mock/
    __init__.py
    engine.py
gf_env/
    __init__.py
    environment.py
    policy.py
    protector.py
example_run.py
REFLECTION.md
requirements.txt
README.md          ← your own setup instructions
```

A one-command setup (`pip install -r requirements.txt`) is strongly encouraged.

---

## Notes

- Use Python 3.10+, `gymnasium >= 0.29`, `stable-baselines3 >= 2.0`
- If you make a design decision you are uncertain about, say so in a comment — visible uncertainty is better than hidden uncertainty
- Do not over-engineer the mock backend
- The reflection is not optional and will not be skimmed
- If you use an LLM to help write code, that is fine — but your REFLECTION.md must reflect your own thinking, and your Part 0 question must come from you

---

*Gearshift Fellowship — Computational Neuroscience | Adaptive Intelligence | Digital Mental Health*  
*Contact: Dr. Nadja R. Ging-Jehli | gearshiftfellowship@gmail.com*
