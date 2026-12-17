"""Offline validation/plots of recorder output; no hardware imports or connection."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

SCHEMA_ID = "rtde_acquisition_v1"
SHAPES = {"timestamp": (), "actual_TCP_pose": (6,), "actual_TCP_force": (6,),
          "host_read_begin_monotonic_ns": (), "host_receipt_monotonic_ns": (),
          "host_receipt_wall_ns": (), "record_index": ()}


def sha(path):
    # Hash the input record for the validation report.
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


#########################
### Record validation ###
#########################

def validate(arrays, parent, archive_path=None):
    # Check recorder files, field shapes, sequence and timestamp evidence.
    checks = []

    def check(name, status, detail):
        checks.append({"check": name, "status": status, "detail": detail})

    n = len(arrays["timestamp"]) if arrays.get("timestamp", np.array(0)).ndim == 1 else None
    numeric_valid = True
    for name, trailing in SHAPES.items():
        a = arrays.get(name)
        good = (a is not None and n is not None and a.shape == (n,) + trailing
                and a.dtype.kind in "fiu" and np.isfinite(a).all())
        if name.startswith("host_") or name == "record_index":
            good = good and a.dtype.kind in "iu"
        check(name, "PASS" if good else "FAIL", "finite complete source channels and dimensions" if good
              else "missing/nonfinite/malformed channel or timestamp dtype")
        numeric_valid = numeric_valid and good
    native_dt = None
    host_summary = None
    if numeric_valid and n:
        dt = np.diff(arrays["timestamp"])
        check("native_order", "PASS" if (dt > 0).all() and (arrays["timestamp"] >= 0).all() else "FAIL",
              {"duplicates": int((dt == 0).sum()), "backwards": int((dt < 0).sum())})
        begin, receipt = arrays["host_read_begin_monotonic_ns"], arrays["host_receipt_monotonic_ns"]
        ordered = (receipt >= begin).all() and (begin[1:] >= receipt[:-1]).all()
        check("host_monotonic_order", "PASS" if ordered else "FAIL", "read begin <= decoded return <= next read begin")
        check("local_indices", "PASS" if np.array_equal(arrays["record_index"], np.arange(n)) else "FAIL",
              "local writer index; NOT a native RTDE sequence number")
        if len(dt):
            native_dt = {"min_s": float(dt.min()), "median_s": float(np.median(dt)), "max_s": float(dt.max())}
        host_summary = {"min_read_duration_ns": int((receipt - begin).min()),
                        "max_read_duration_ns": int((receipt - begin).max()),
                        "wall_clock_backward_intervals": int((np.diff(arrays["host_receipt_wall_ns"]) < 0).sum())}
    else:
        check("nonempty", "FAIL", "no complete finite samples; preserve partial evidence")
    provenance = {}
    capture_status = {}
    try:
        parent = Path(parent)
        provenance = json.loads((parent / "provenance.json").read_text())
        capture_status = json.loads((parent / "status.json").read_text())
        if provenance.get("schema") != SCHEMA_ID:
            raise ValueError("provenance schema mismatch")
        if capture_status.get("samples_sha256") != sha(archive_path or parent / "samples.npz"):
            raise ValueError("sample archive hash mismatch")
        if capture_status.get("journal_sha256") != sha(parent / "packets.jsonl"):
            raise ValueError("journal hash mismatch")
        lines = (parent / "packets.jsonl").read_text().splitlines(keepends=True)
        if any(not line.endswith('\n') for line in lines):
            raise ValueError("truncated journal line; no silent discard")
        rows = [json.loads(line) for line in lines]
        if len(rows) != capture_status.get("received_records"):
            raise ValueError("journal/status received count mismatch")
        if capture_status.get("valid_samples") != n:
            raise ValueError("archive/status valid count mismatch")
        extra_types = provenance.get("extra_output_types", {})
        for field, kind in extra_types.items():
            trailing = {"DOUBLE": (), "INT32": (), "UINT32": (), "VECTOR3D": (3,), "VECTOR6D": (6,)}.get(kind)
            a = arrays.get(field)
            if trailing is None or a is None or a.shape != (n,)+trailing or a.dtype.kind not in "fiu" or not np.isfinite(a).all():
                raise ValueError(f"missing/malformed/nonfinite declared output {field}")
        check("additional_native_outputs", "PASS", extra_types)
        for i, row in enumerate(rows[:n]):
            if row["record_index"] != i:
                raise ValueError("journal index mismatch")
            for name in ("timestamp", "actual_TCP_pose", "actual_TCP_force", *extra_types):
                expected = np.asarray(row["native"][name], dtype=np.float64)
                actual = np.asarray(arrays[name][i], dtype=np.float64)
                if expected.shape != actual.shape or not np.array_equal(expected.view(np.uint64), actual.view(np.uint64)):
                    raise ValueError(f"journal/archive mismatch: {name} at {i}")
            for name in ("host_read_begin_monotonic_ns", "host_receipt_monotonic_ns", "host_receipt_wall_ns"):
                if row[name] != arrays[name][i]:
                    raise ValueError("host timestamp journal/archive mismatch")
        check("durable_journal_and_archive", "PASS", {"received_records": len(rows), "valid_samples": n,
                                                       "invalid_terminal_records_preserved": len(rows) - n})
        complete = (capture_status.get("state") == "COMPLETE" and capture_status.get("expected_samples") == n
                    and len(rows) == n and arrays.get("capture_complete", np.array(False)).shape == ()
                    and arrays["capture_complete"].dtype.kind == "b" and bool(arrays["capture_complete"]))
        check("capture_completion", "PASS" if complete else "FAIL", capture_status)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        check("durable_journal_and_archive", "FAIL", str(exc))
    check("native_timing_and_alignment", "UNVERIFIABLE",
          "timestamp is controller uptime, not independent sensor acquisition epoch; host receipt after buffered decode; no clock mapping or latency bound")
    check("sampling_gaps", "UNVERIFIABLE", "intervals reported; controller may skip outputs; no invented loss/gap tolerance or overflow guarantee")
    check("wrench_conventions", "UNVERIFIABLE",
          "unchanged actual_TCP_force is controller-provided, may be payload compensated; sensor calibration, axis/sign/reference and current payload/zero unknown")
    check("independent_entrance_metrology_and_operating_readiness", "UNVERIFIABLE",
          "no labels manufactured; resting correction and loaded deflection stay outside robot measurements")
    return {"schema": SCHEMA_ID, "checks": checks, "source_meanings": {
        "timestamp": "controller uptime seconds; separate clock domain",
        "actual_TCP_pose": "full native configured TCP x,y,z,rx,ry,rz; rotation vector, not Euler/quaternion",
        "actual_TCP_force": "unchanged decoded interface wrench BEFORE OUR baseline; NOT raw transducer output",
        "host_receipt_monotonic_ns": "readback availability stamp after buffered packet return; NOT wire-arrival timestamp"},
        "timing": {"native_intervals": native_dt, "host_observations": host_summary,
                   "alignment_uncertainty_s": None, "native_sensor_acquisition_epoch": None},
        "recording_provenance": provenance, "capture_status": capture_status,
        "structural_status": "FAIL" if any(c["status"] == "FAIL" for c in checks) else "PASS",
        "physical_collection": "BLOCKED", "measurement_qualification": "INCOMPLETE",
        "evidence_kind": provenance.get("evidence_kind", "UNVERIFIED session provenance")}


#####################
### Offline plots ###
#####################

def plots(arrays, out, evidence_kind):
    # Plot the saved state and wrench channels without connecting hardware.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = arrays.get("timestamp")
    if t is None or t.ndim != 1 or t.dtype.kind not in 'fiu' or not len(t) or not np.isfinite(t).all():
        return ["No plottable complete controller timestamp prefix"]
    x = t - t[0]
    paths = []
    for field, columns, label in [("actual_TCP_pose", (0, 1, 2), "Native TCP translation (documented m)"),
                                   ("actual_TCP_pose", (3, 4, 5), "Native TCP rotation vector (documented rad)"),
                                   ("actual_TCP_force", (0, 1, 2), "Unchanged interface force\n(nominal SI N)"),
                                   ("actual_TCP_force", (3, 4, 5), "Unchanged interface moment\n(nominal SI Nm)")]:
        a = arrays.get(field)
        if a is None or a.shape != (len(t), 6) or a.dtype.kind not in 'fiu':
            continue
        fig, ax = plt.subplots(figsize=(9, 3.5))
        for j in columns:
            ax.plot(x, a[:, j], label=f"channel[{j}]")
        ax.set(xlabel="Controller-uptime difference (s); not sensor epoch", ylabel=label,
               title=f"{evidence_kind} — frame/calibration NOT certified")
        ax.legend()
        fig.tight_layout()
        path = f"{field}_{columns[0]}.png"
        fig.savefig(out / path, dpi=130)
        plt.close(fig)
        paths.append(path)
    return paths
