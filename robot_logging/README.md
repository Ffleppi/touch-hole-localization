# Recording pose and wrench from the real UR5e

Tools to record TCP pose and wrist wrench from the UR5e over RTDE (receive only,
no motion commands) and to check a saved log before using it.

| File | Purpose |
| --- | --- |
| `acquire.py` | Records an RTDE log; `--software-test` runs it against a fake robot |
| `receive_only.py` | Output-only RTDE subscription; it cannot send commands |
| `qualify.py` | Checks a saved log: timing, gaps, units, missing fields |
| `acquisition_log.py` | The log format |
| `rtde_acquisition_recipe.xml` | The RTDE fields that are recorded |

```bash
python -m unittest discover -s robot_logging
python robot_logging/acquire.py --software-test --samples 40 --out /tmp/rtde_test --qualify
python robot_logging/qualify.py --log saved_log.npz --out new_dir
```

The software test exits with code 2: the log structure passes, and physical
qualification is reported as blocked because no robot was connected.

The recorder has only been tested in software. Three tests need the official RTDE
client files; set `OFFLINE_LOGGING_EVIDENCE` to the folder that contains them
(they are not part of this repository), otherwise those tests skip. A fourth test
checks the lab's robot node, which is also not included, and skips here.
