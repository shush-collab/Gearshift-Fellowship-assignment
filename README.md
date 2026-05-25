# Gearshift Fellowship — Technical Screening Task
### Research Engineer Intern: Adaptive RL Systems & Simulation Architecture

Welcome. This folder contains everything you need to complete the technical screening task for the Gearshift Fellowship summer internship.

**Read this file in full before doing anything else.**

---

## What Is This?

The Gearshift Fellowship (GF) platform is a Mario Kart-style cognitive research game used in behavioral research studies. The frontend runs in a participant's browser (built with jsPsych); the backend manages trial configuration files that define the parameters of each game mission — things like difficulty, time pressure, and environmental context.

The platform is designed to track something about a participant's cognitive state over time and use that to reconfigure the game adaptively, trial by trial. We have intentionally not told you what that cognitive construct is. That ambiguity is part of the task.

Your job is to build a **minimal but real** Gymnasium-compatible adaptive environment that wraps a simplified stand-in for this system. You will design and build a lightweight mock backend yourself, based on the loose specification in the task document. The architectural decisions you make here are the ones we will build on with the real system.

---

## Folder Contents

```
gf_screening_task/
│
├── README.md                        ← You are here. Read first.
├── TASK.md                          ← Full task specification. Read second.
│
├── gf_mock/                         ← You build this (Part 1)
│   ├── __init__.py                  ← Empty placeholder
│   └── engine.py                    ← You implement this
│
├── gf_env/                          ← You build this (Parts 2–4)
│   ├── __init__.py                  ← Empty placeholder
│   ├── environment.py               ← You implement this
│   ├── policy.py                    ← You implement this
│   └── protector.py                 ← You implement this
│
├── example_run.py                   ← You implement this (10-step demo)
├── Dockerfile                        ← Containerized demo runner
├── .dockerignore                     ← Keeps local env/caches out of Docker
├── REFLECTION.md                    ← You write this (Part 5)
└── requirements.txt                 ← You fill this in
```

The `__init__.py` files and placeholder files are empty — they are there so the folder structure is clear. Everything else you build from scratch.

---

## How To Proceed

**Step 1 — Read TASK.md in full.**

**Step 2 — Send your Part 0 email before writing any code.**
This is required. See TASK.md for details. Email: gearshiftfellowship@gmail.com

**Step 3 — Wait for our reply (within 24 hours), then build.**

**Step 4 — Submit via GitHub.**
Push your completed work to a public GitHub repository (or a private one shared with gearshiftfellowship@gmail.com) within the deadline stated in TASK.md.

---

## Technical Requirements

- Python 3.10+
- `gymnasium >= 0.29`
- `stable-baselines3 >= 2.0`
- Any other dependencies you need — add them to `requirements.txt`

Your environment must pass `gymnasium.utils.env_checker.check_env(env)` without errors.

---

## Questions

After sending your Part 0 email, further questions go to gearshiftfellowship@gmail.com with subject line `[Screening Question — Follow-up]`.

---

*Gearshift Fellowship — Computational Neuroscience | Adaptive Intelligence | Digital Mental Health*
*Contact: Dr. Nadja R. Ging-Jehli | gearshiftfellowship@gmail.com*

# Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python example_run.py
```

The demo runs `check_env`, executes 10 rule-based protected steps, shows a player override, and instantiates Stable-Baselines3 PPO.

## Run With Docker

Build the image:

```bash
docker build -t gf-screening-task .
```

Run the verified demo:

```bash
docker run --rm gf-screening-task
```

The Docker entry point is the same `example_run.py` smoke test used locally. It should print `check_env passed`, run 10 protected trial steps, and finish with `PPO instantiated`.

## System Flow

```text
RuleBasedReconfigurationPolicy
  -> ProtectorLayer
  -> GFEnvironment.step()
  -> MockGFEngine.run_trial()
  -> ParticipantStateManager
  -> observation + reward
```

## Configuration

`TrialConfig` has four normalized mission settings:

- `difficulty`
- `time_pressure`
- `distraction`
- `context_shift`

Actions are deltas over these values, not absolute settings.

## Observation

The environment uses:

```python
Box(low=0.0, high=1.0, shape=(11,), dtype=np.float32)
```

Observation order:

1. `last_accuracy`
2. `last_rt_normalized`
3. `last_completed`
4. `recent_accuracy_mean`
5. `recent_rt_normalized_mean`
6. `latent_state_estimate` (default: cognitive load)
7. `measurement_quality_score`
8. `current_difficulty`
9. `current_time_pressure`
10. `current_distraction`
11. `current_context_shift`

Raw reaction time is logged in `info`
