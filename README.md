# Robots that plug things in by feel

**Three gentle presses tell a robot where the hole is, with no camera and no
precise fixturing.**

<p align="center">
  <img src="figures/press_and_insert.gif" width="80%" alt="Simulated UR5e pressing a peg three times beside a hole, then inserting it at the estimated position">
</p>
<p align="center"><sub>Simulation, 2× speed. Red circles: press sites. Blue dot: the hole estimate.
Green ring: the true hole centre, shown for reference only; the robot doesn't see it.</sub></p>

Plugging in a connector, seating a pin or inserting a shaft is easy for people
and still hard for robots. The hole is rarely exactly where the robot expects it:
parts sit a few millimetres off, fixtures flex, and at the moment of insertion the
gripper hides the hole from any camera. Yet the insertion itself tolerates less
than half a millimetre. Factories close that gap with expensive precision
fixtures or slow search patterns that wiggle the part until it drops in.

This project closes it by touch. The robot presses the part three times on the
surface next to the hole. Each press tilts the compliant mount slightly, and the
arm's own joint and wrist force/torque sensors register that tilt. A physics
model of the mount turns the three readings into the hole's position, and the
robot inserts there.

**Result (simulation, UR5e arm):** with the hole up to **15 mm** from where the
robot expected it, successful insertions rose from **0 of 48 to 36 of 48** after
the three presses. On 144 new cases, a single force-guided retry raised that to
**121 of 144**. It needs no camera, no extra sensor and no training data.

<sub>Semester project, 2026 · Philippe Schaack</sub>

### How it works

1. **Press.** The arm pushes the peg onto the block's flat top face at three
   fixed spots beside the hole, stopping at about 10 N each time.
2. **Read.** The hole sits in a spring-mounted block, so each press tilts the
   block in a direction that depends on where the hole is. The arm records its
   tool pose and wrist force/torque at each press.
3. **Fit.** A model of the springs predicts those readings for any candidate hole
   position. A least-squares fit picks the best match, and an acceptance test
   rejects ambiguous fits instead of guessing.
4. **Insert.** The arm moves to the estimated position and inserts. If it stalls,
   one small force-guided retry follows the contact force; it rescued 13 of
   the 36 failed insertions in the 144-case run.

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
