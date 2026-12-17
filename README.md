# Finding a hole by touch: contact-based localization for robotic peg-in-hole

Semester project, 2026 · Philippe Schaack

A UR5e robot arm holds a round peg and has to insert it into a hole whose position
is known only to within about 15 mm. That is far outside the 0.5 mm the insertion
can tolerate. There is no camera. The hole sits in a block mounted on springs, so the
block tilts slightly when the peg presses on it. The arm presses three times on the
block's flat top face, beside the hole, and reads the tilt from its own tool pose
and wrist force/torque sensor. A physics model of the spring-mounted block then
turns those three readings into an estimate of where the hole is.

In simulation (NVIDIA Isaac Lab), this took a scripted insertion from **0 of 48**
successful insertions to **36 of 48**. On 144 new cases, a single
force-guided retry raised the success rate from **108 to 121**.

## What I built

- **Physics-based estimator** ([`xy_localization/`](xy_localization/)). It models
  the spring-mounted fixture and its tilt under load, fits the hole position to
  three presses by weighted least squares, and runs an acceptance test that
  rejects estimates it can't trust. It also corrects the wrench for the tool's
  own weight.
- **Simulation experiments.** I built a 48-case benchmark and a 144-case
  comparison in Isaac Lab and NVIDIA Isaac Sim. The work included the task, the
  contact sensing and a fixed scoring rule (peg at least 30 mm deep, within
  0.25 mm of the hole's axis and within 3° of alignment for 100 ms), with batch
  runs on the ETH Euler GPU cluster.
- **Reinforcement-learning comparisons.** I trained PPO policies to choose where
  to press and to correct the insertion target, and compared them with the
  scripted baseline on the same cases.
- **Robot data recording** ([`robot_logging/`](robot_logging/)). The recorder logs
  the real UR5e's tool pose and wrist wrench over RTDE in receive-only mode, so it
  can never send a motion command. A checker flags timing gaps, unit errors and
  missing fields before a log is used. I used it for a first hardware pilot on
  the real arm.
- **Reproducibility.** Every reported count can be recomputed from the saved
  runs, and the report's tables were checked automatically against those runs.

## Results (simulation)

| Question | Result |
| --- | --- |
| Hole up to 15 mm off, three presses, scripted insertion | 0/48 at the expected position → **36/48 at the estimated position** (48/48 with the true position) |
| 144 new cases, estimated position | **108/144** scripted; **121/144** with one force-guided 0.5 mm retry (13 gained, none lost); 116/144 with a learned PPO target correction and the same retry |
| Does wrist force/torque help beyond pose alone? | Yes: the error fell in 47 of 48 cases |
| Can a PPO policy choose better press sites? | Not shown: 36/48 against 37/48 for the fixed sites |
| Does a stiffer fixture help? | More precise in clean simulation, but less robust to sensor noise (see below) |

<p align="center">
  <img src="figures/stiffness_vs_noise.png" width="90%" alt="Median localization error against added sensor noise for nominal and three-times-stiffer fixtures">
</p>

*Median estimation error as sensor noise grows. A three-times-stiffer fixture is
more accurate in clean simulation but degrades faster with noise: the curves
cross below 2 µm of position noise, well below what the real UR5e delivers.*

<p align="center">
  <img src="figures/stiffness_mismatch.png" width="90%" alt="Estimation error with nominal, mis-assumed and correctly known fixture stiffness">
</p>

*If the springs vary by ±10% but the estimator assumes the nominal stiffness, the
error grows (red). If the true stiffness is known, the error comes back to the
nominal level (green). Calibrating the fixture's stiffness therefore matters
more than the variation itself.*

## Limits

- All counts above are from simulation. The safety checks and the scoring still
  use the simulator's true hole pose, and the estimator was given the fixture
  stiffness.
- The hardware pilot (December 2026) completed the three presses on the real
  arm, but the estimator rejected its result. Localization and insertion on the
  real robot are not yet validated.

## Try it

You need Python 3.10 or later with NumPy and SciPy. No simulator is needed.

```bash
pip install -r requirements.txt
python xy_localization/demo.py                  # locate 8 random holes from synthetic presses
python -m unittest discover -s xy_localization
python -m unittest discover -s robot_logging
python robot_logging/acquire.py --software-test --samples 40 --out /tmp/rtde_test --qualify
```

## Contents

| Folder | Contents |
| --- | --- |
| [`xy_localization/`](xy_localization/) | Fixture model, estimator, acceptance test, run rescoring, demo and tests |
| [`robot_logging/`](robot_logging/) | Receive-only RTDE recorder for the UR5e, log checker and tests |
| [`figures/`](figures/) | Figures from the project report |

This repository contains only code I wrote. The simulation environment builds
on a UR5e Isaac Lab task by my supervisor and is not included.

Stack: Python, NumPy, SciPy, PyTorch, NVIDIA Isaac Lab / Isaac Sim, skrl (PPO),
Universal Robots RTDE, Slurm on the ETH Euler cluster.

© 2026 Philippe Schaack. All rights reserved; see [LICENSE](LICENSE).
