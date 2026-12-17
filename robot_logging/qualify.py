"""Offline inspection of the source-documented sim2real NPZ. Never connects hardware."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

SCHEMA = {"t": (), "raw_action": (6,), "command_action": (6,), "tau": (6,),
          "tcp_pos_w": (3,), "ft_world": (6,)}
MEANINGS = {
    "t": "host time.time(), appended after con.send; not native acquisition time",
    "tcp_pos_w": "model FK translation; not native configured TCP pose; orientation absent",
    "ft_world": "actual_TCP_force minus unsaved self.ft_bias; not raw sensor wrench",
    "raw_action": "policy output before action smoothing",
    "command_action": "smoothed policy action, not submitted Cartesian target",
    "tau": "software task torque written to RTDE registers; not measured applied torque",
}


def sha(path):
    # Hash each input retained in the qualification report.
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


########################
### Saved-log inputs ###
########################

def read_log(path):
    # No pickle, no sim2real imports: those modules can construct hardware clients.
    # Read the saved NPZ arrays without a hardware connection.
    with np.load(path, allow_pickle=False) as z:
        return {key: z[key].copy() for key in z.files}


def causal_baseline(t, wrench, start, end, probe_start):
    """Subtract a fixed past-window mean from saved processed wrench, never raw."""
    t, wrench = np.asarray(t), np.asarray(wrench)
    if (t.ndim != 1 or wrench.shape != (len(t), 6) or not len(t)
            or not np.isfinite(t).all() or not np.isfinite(wrench).all()
            or not (np.diff(t) > 0).all()):
        raise ValueError("baseline requires finite, ordered, unique complete samples")
    if not all(np.isfinite([start, end, probe_start])) or not start < end < probe_start:
        raise ValueError("window must end strictly before probe start in the same clock")
    if start < t[0] or end > t[-1] or probe_start > t[-1]:
        raise ValueError("requested clock window not covered")
    mask = (t >= start) & (t <= end)
    if not mask.any():
        raise ValueError("empty baseline window")
    mean = wrench[mask].mean(axis=0)
    derived = np.full(wrench.shape, np.nan, dtype=np.float64)
    available = t >= probe_start
    derived[available] = wrench[available] - mean
    return mean, derived, int(mask.sum())


def evidence_index(index_path, log_path):
    """Import references only: separate truth files are never joined to robot arrays."""
    index_path = Path(index_path)
    doc = json.loads(index_path.read_text())
    result = {"index_path": str(index_path.resolve()), "sha256": sha(index_path), "records": []}
    for role in ("unloaded_resting_entrance", "loaded_entrance_motion"):
        row = doc.get(role)
        if not isinstance(row, dict):
            result[role] = "MISSING"
            continue
        p = (index_path.parent / row["path"]).resolve()
        if p == Path(log_path).resolve():
            raise ValueError("robot log cannot serve as independent entrance metrology")
        actual = sha(p)
        if actual != row.get("sha256"):
            raise ValueError(f"metrology hash mismatch: {role}")
        result["records"].append({"role": role, "path": str(p), "sha256": actual,
                                  "declared_metadata": row.get("metadata", {}),
                                  "qualification": "UNVERIFIABLE: independent producer/calibration/timing not established"})
    return result


def validate(arrays, metadata=None, parent=None, archive_path=None):
    # Check the expected fields, shapes, timing and finite measurements.
    if "recording_schema" in arrays:
        from acquisition_log import SCHEMA_ID, validate as validate_acquisition
        marker = arrays["recording_schema"]
        if marker.shape != () or str(marker.item()) != SCHEMA_ID:
            raise ValueError("unsupported acquisition recording schema")
        if parent is None:
            raise ValueError("acquisition validation requires journal/provenance directory")
        return validate_acquisition(arrays, parent, archive_path)
    metadata = {} if metadata is None else metadata
    checks = []

    def check(name, status, detail):
        checks.append({"check": name, "status": status, "detail": detail})

    t = arrays.get("t")
    n = len(t) if t is not None and t.ndim == 1 else None
    for key, trailing in SCHEMA.items():
        a = arrays.get(key)
        if a is None:
            check(key, "FAIL", "missing source-documented channel")
        elif n is None or a.shape != (n,) + trailing:
            check(key, "FAIL", f"shape {a.shape}; expected (N,{trailing}), shared N")
        elif a.dtype.kind not in "fiu" or not np.isfinite(a).all():
            check(key, "FAIL", "nonnumeric or nonfinite values")
        else:
            check(key, "PASS", {"shape": list(a.shape), "dtype": str(a.dtype)})
    timing = {"native_acquisition_epoch": None, "alignment_uncertainty_s": None,
              "source_clock": "host time.time() after command send", "recorded_samples": n}
    if n is not None and n > 0 and t.dtype.kind in "fiu" and np.isfinite(t).all():
        dt = np.diff(t)
        check("timestamp_order", "PASS" if (dt > 0).all() else "FAIL",
              {"duplicate_intervals": int((dt == 0).sum()), "backward_intervals": int((dt < 0).sum())})
        if len(dt):
            timing["interval_summary_s"] = {"minimum": float(dt.min()), "median": float(np.median(dt)),
                                             "maximum": float(dt.max()), "all_intervals_saved": "preserved_arrays.npz:t"}
    else:
        check("timestamp_order", "FAIL", "empty, nonfinite, missing or malformed time channel")
    check("gaps_and_acquisition_alignment", "UNVERIFIABLE",
          "intervals reported without invented gap tolerance; no native stamps/sequence saved; stale repeated acquisition cannot be detected")
    check("raw_wrench_and_native_full_pose", "UNVERIFIABLE",
          "source saves processed ft_world and FK translation only; raw wrench/bias/native TCP orientation unrecoverable")
    check("conventions", "UNVERIFIABLE", {
        "source_claims": {"position": "m, software world/base, wrist local offset [0,0,0.2215]m",
                          "force_moment": "N,Nm; software assumes base frame, native meaning unverified"},
        "supplied_metadata_not_certification": metadata,
        "missing_verification": ["sensor sign/reference origin", "payload/internal compensation", "physical TCP survey", "clock mapping", "independent metrology"]})
    return {"schema": "sim2real_node.save_log NPZ source-v1", "checks": checks,
            "timing": timing, "source_meanings": MEANINGS,
            "structural_status": "FAIL" if any(c["status"] == "FAIL" for c in checks) else "PASS",
            "physical_collection": "BLOCKED", "measurement_qualification": "INCOMPLETE",
            "evidence_kind": metadata.get("evidence_kind", "UNVERIFIED provenance"),
            "no_hardware_readiness_claim": True}


def plots(arrays, out, evidence_kind):
    # Plot the saved pose and wrench channels for inspection.
    os.environ.setdefault("MPLCONFIGDIR", str(out / "mpl-cache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = arrays.get("t")
    if t is None or t.ndim != 1 or t.dtype.kind not in "fiu" or not np.isfinite(t).all() or not len(t):
        return ["Plots unavailable: malformed time array"]
    x = t - t[0]
    names = []
    for name, columns, ylabel in [("tcp_pos_w", (0, 1, 2), "FK position (source-declared m)"),
                                  ("ft_world", (0, 1, 2), "Saved bias-subtracted force (source-declared N)"),
                                  ("ft_world", (3, 4, 5), "Saved bias-subtracted moment (source-declared Nm)")]:
        a = arrays.get(name)
        if a is None or a.dtype.kind not in "fiu" or a.shape != (len(t), SCHEMA[name][0]):
            names.append(f"Skipped {name}: malformed array")
            continue
        fig, ax = plt.subplots(figsize=(9, 3.5))
        for j in columns:
            ax.plot(x, a[:, j], label=f"{name}[{j}]")
        ax.set(xlabel="Host control-log time relative to first record (s); NOT acquisition time", ylabel=ylabel)
        ax.set_title(f"{evidence_kind} — conventions not independently verified")
        ax.legend()
        fig.tight_layout()
        filename = f"{name}_{columns[0]}.png"
        fig.savefig(out / filename, dpi=130)
        plt.close(fig)
        names.append(filename)
    fig, ax = plt.subplots(figsize=(9, 3))
    ax.plot(np.arange(1, len(t)), np.diff(t), marker=".")
    ax.set(xlabel="Logged interval index", ylabel="Host timestamp difference (s)")
    ax.set_title(f"{evidence_kind} — host logging intervals only")
    fig.tight_layout()
    fig.savefig(out / "host_intervals.png", dpi=130)
    plt.close(fig)
    return names + ["host_intervals.png"]


############################
### Qualification report ###
############################

def run(log_path, out, metadata_path=None, metrology_index=None):
    # Validate one saved log and write its evidence report.
    log_path, out = Path(log_path).resolve(), Path(out).resolve()
    # Fresh output only: no source/log/report overwrite.
    out.mkdir(parents=True, exist_ok=False)
    report = {"physical_collection": "BLOCKED"}
    try:
        before = sha(log_path)
        metadata = json.loads(Path(metadata_path).read_text()) if metadata_path else {}
        if not isinstance(metadata, dict):
            raise ValueError("metadata must be a JSON object")
        arrays = read_log(log_path)
        report = validate(arrays, metadata, parent=log_path.parent, archive_path=log_path)
        native_acquisition = "recording_schema" in arrays
        report["input"] = {"path": str(log_path), "sha256": before}
        report["tool_sha256"] = sha(__file__)
        report["numpy_version"] = np.__version__
        if metadata_path:
            report["metadata_source"] = {"path": str(Path(metadata_path).resolve()), "sha256": sha(metadata_path)}
        report["independent_metrology"] = (evidence_index(metrology_index, log_path) if metrology_index
                                              else {"status": "MISSING; robot pose is not a substitute"})
        # Preserve source arrays byte/value faithfully, without calling processed data raw wrench.
        np.savez(out / "preserved_arrays.npz", **arrays)
        if "baseline" in metadata:
            b = metadata["baseline"]
            expected_clock = "controller_uptime_s" if native_acquisition else "host_time.time"
            if b.get("clock_domain") != expected_clock:
                raise ValueError(f"baseline clock must match {expected_clock}; no implicit mapping")
            time_key = "timestamp" if native_acquisition else "t"
            wrench_key = "actual_TCP_force" if native_acquisition else "ft_world"
            mean, derived, count = causal_baseline(arrays[time_key], arrays[wrench_key],
                                                   b["start"], b["end"], b["probe_start"])
            np.savez(out / "derived_saved_wrench.npz", timestamp=arrays[time_key],
                     mean=mean, saved_wrench_minus_past_mean=derived)
            report["baseline"] = {"window": b, "samples": count, "frozen_mean": mean.tolist(),
                                  "status": "ARITHMETIC ONLY; contact-free and phase provenance UNVERIFIED",
                                  "meaning": ("baseline of unchanged interface wrench; original preserved" if native_acquisition
                                              else "additional baseline of already processed ft_world; no raw wrench reconstruction"),
                                  "availability": "derived values null/NaN before declared probe_start; no retroactive correction"}
        else:
            report["baseline"] = {"status": "UNVERIFIABLE", "reason": "no recorded precontact window/probe witness supplied; no baseline invented"}
        if native_acquisition:
            from acquisition_log import plots as acquisition_plots
            os.environ.setdefault("MPLCONFIGDIR", str(out / "mpl-cache"))
            report["plots"] = acquisition_plots(arrays, out, report["evidence_kind"])
        else:
            report["plots"] = plots(arrays, out, report["evidence_kind"])
        report["input_unchanged"] = sha(log_path) == before
        if not report["input_unchanged"]:
            raise ValueError("source changed while reading")
        code = 1 if report["structural_status"] == "FAIL" else 2
    except Exception as exc:
        report["fatal_error"] = f"{type(exc).__name__}: {exc}"
        report["structural_status"] = "FAIL"
        code = 1
    report["exit_code"] = code
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    lines = ["# Offline hardware-log qualification", "", f"Structural status: {report.get('structural_status')}",
             "Physical collection: **BLOCKED**. Sensor conventions, timing, independent metrology and operating readiness remain unverified.",
             f"Evidence kind: {report.get('evidence_kind', 'unknown')}", ""]
    for row in report.get("checks", []):
        lines.append(f"- {row['status']}: {row['check']} — {json.dumps(row['detail'])}")
    if "fatal_error" in report:
        lines += ["", report["fatal_error"]]
    lines += ["", "No interpolation, filtering, invented tolerances, metrology reconstruction or hardware connection.",
              "See report.json for baseline, provenance, missing conventions and metrology references."]
    (out / "report.md").write_text("\n".join(lines) + "\n")
    return code


def main():
    # Read CLI paths and run the offline log qualification.
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--log", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="new output directory; existing paths refused")
    p.add_argument("--metadata", type=Path, help="optional separately supplied conventions/window evidence, never certification")
    p.add_argument("--metrology-index", type=Path, help="separate hashed independent evidence references; no robot/label merge")
    args = p.parse_args()
    return run(args.log, args.out, args.metadata, args.metrology_index)


if __name__ == "__main__":
    raise SystemExit(main())
