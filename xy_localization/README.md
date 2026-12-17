# Locating the hole from three presses

The estimator behind the main result. A spring-mounted block holds the hole.
The arm presses the peg on the block's top face at three fixed sites beside the
hole. At each press it records the tool pose and the wrist force and torque. A
small physics model of the block predicts those readings for any candidate hole
position, and a least-squares fit picks the position that explains them best.

## Try it

```bash
python xy_localization/demo.py        # 8 random holes, 5 um height noise
python xy_localization/demo.py 20     # more noise: larger errors, estimates rejected
python -m unittest discover -s xy_localization
```

Example output at 5 um noise: errors of 0.07 to 0.43 mm on offsets of up to 15 mm,
all estimates accepted. At 20 um the acceptance test rejects every estimate
rather than return a target it can't trust.

## Read in this order

1. [`fixture_model.py`](fixture_model.py): `gaps` is the physics model (how far
   the peg tip sits from the tilted top face for a candidate hole position),
   `estimate` runs a coarse grid search and then a weighted least-squares fit,
   `unambiguous` is the acceptance test (enough presses, a well-conditioned fit,
   a clear winner over the second-best solution), and `gravity_corrected_wrench`
   removes the tool's own weight from the wrench.
2. [`test_xy_localization.py`](test_xy_localization.py): `synthetic_presses`
   makes presses with a known answer; the tests check that the fit recovers it.
3. [`rescore.py`](rescore.py): replays a saved simulator run. It turns the logged
   trace into one settled pose and wrench per press, re-runs the estimator,
   recomputes the insertion targets and recounts the successful insertions.
   It needs a saved run folder, which is not part of this repository; two
   tests skip without one.
