"""Source-backed RTDE output recorder; CLI is SOFTWARE TEST ONLY, no robot endpoint."""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import struct
import time
from types import SimpleNamespace

import numpy as np

SCHEMA_ID = "rtde_acquisition_v1"
FIELDS = ("timestamp", "actual_TCP_pose", "actual_TCP_force")
TYPES = ("DOUBLE", "VECTOR6D", "VECTOR6D")
REFERENCE_COMMIT = "28db033e2cde98f782431452eb810fb76ebad17c"
REFERENCE_SHA256 = "f5c740b44dad4cbf10f2393ea7b3fd19bc10e658bb5cb1914419811a2b96402d"


def sha(path):
    # Hash a source/evidence file for its acquisition record.
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def safe_json(value):
    """Preserve nonfinite failure values reversibly, without emitting invalid JSON."""
    if isinstance(value, dict):
        return {str(k): safe_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe_json(v) for v in value]
    if isinstance(value, np.ndarray):
        return safe_json(value.tolist())
    if isinstance(value, np.generic):
        return safe_json(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return {"nonfinite_float64_bits_be": struct.pack(">d", value).hex()}
    return value


def write_json(path, obj):
    """Atomic status/provenance replacement inside a NEW capture directory only."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w") as f:
        json.dump(safe_json(obj), f, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class HostClock:
    monotonic_ns = staticmethod(time.monotonic_ns)
    wall_ns = staticmethod(time.time_ns)


class BufferedRTDESource:
    """Adapter for an ALREADY configured output-only official Python RTDE client.

    No connect, recipe setup, start, pause, send, register write or motion method.
    Preparing an actual client/session is outside this offline-only authorization.
    Caller must supply observed negotiation/version evidence, not assumed defaults.
    """

    def __init__(self, client, session_provenance):
        self.client = client
        self.session = dict(session_provenance)
        signature = inspect.signature(client.receive_buffered)
        signature.bind(binary=False, buffer_limit=None)

    def describe(self):
        source = inspect.getsourcefile(type(self.client))
        return {"adapter": "official Python RTDE receive_buffered(binary=False, buffer_limit=None)",
                "source_path": source, "source_sha256": sha(source) if source else None,
                "source_matches_pinned_reference": sha(source) == REFERENCE_SHA256 if source else False,
                "reference_commit": REFERENCE_COMMIT, "reference_sha256": REFERENCE_SHA256,
                "session_observations": self.session,
                "version_verification": "caller-supplied session provenance; no robot queried by recorder",
                "buffering": "next decoded buffered packet; host stamp is delivery, not socket arrival or sensor acquisition"}

    def next_packet(self):
        return self.client.receive_buffered(binary=False, buffer_limit=None)


#####################
### Packet checks ###
#####################

def packet_fields(packet, extra_types=None):
    # Select the source-documented fields from a received packet.
    if packet is None:
        raise ValueError("receive returned None; capture incomplete, no sample fabricated")
    return {name: deepcopy(getattr(packet, name, {"missing": True})) for name in (*FIELDS, *(extra_types or {}))}


def validate_packet(native, previous):
    # Reject malformed, nonfinite or out-of-order sensor packets.
    timestamp = native["timestamp"]
    if isinstance(timestamp, (bool, str, dict)) or not np.isscalar(timestamp):
        raise ValueError("timestamp must be native scalar DOUBLE")
    if not np.isfinite(timestamp) or timestamp < 0:
        raise ValueError("nonfinite/negative controller timestamp")
    if previous is not None and timestamp <= previous:
        raise ValueError("duplicate/backward controller timestamp; restart not silently merged")
    for name in FIELDS[1:]:
        a = np.asarray(native[name])
        if a.shape != (6,) or a.dtype.kind not in "fiu" or not np.isfinite(a).all():
            raise ValueError(f"missing/malformed/nonfinite {name}")


##########################
### Acquisition record ###
##########################

def record(source, output, max_samples, clock=None, max_read_calls=None):
    """Record bounded decoded packets; preserve prefix and causal error on failure.

    Output directory must be new. Journal fsync per received sample precedes
    sample validation. No baseline subtraction or frame conversion occurs here.
    """
    if isinstance(max_samples, bool) or not isinstance(max_samples, int) or max_samples <= 0:
        raise ValueError("positive integer max_samples required")
    max_read_calls = max_samples if max_read_calls is None else max_read_calls
    if isinstance(max_read_calls, bool) or not isinstance(max_read_calls, int) or max_read_calls < max_samples:
        raise ValueError("finite max_read_calls >= max_samples required")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    clock = HostClock() if clock is None else clock
    rows = []
    extra_types = dict(getattr(source, "extra_types", {}))
    status = {"state": "STARTED", "expected_samples": max_samples, "valid_samples": 0,
              "received_records": 0, "physical_collection": "BLOCKED",
              "max_read_calls": max_read_calls, "read_calls": 0, "empty_reads": 0}
    journal = output / "packets.jsonl"
    failure = None
    metadata = {"schema": SCHEMA_ID, "fields": list(FIELDS), "types": list(TYPES),
                "controller_timestamp": "seconds since controller start; NOT independent sensor acquisition epoch",
                "host_timestamps": {"begin": "monotonic_ns immediately before receive_buffered",
                                    "receipt": "monotonic_ns immediately after return of decoded packet",
                                    "wall": "time_ns immediately after receipt stamp; separate host wall clock"},
                "actual_TCP_pose": "native x,y,z,rx,ry,rz; translation m, orientation rotation vector rad; no conversion",
                "actual_TCP_force": "UNCHANGED interface-provided six-channel generalized wrench; NOT raw sensor output",
                "conventions": {"pose_translation": "m", "pose_orientation": "rotation vector rad",
                                "wrench_units": "nominal SI N,Nm; current producer/calibration unverified",
                                "pose_frame": "native controller tool Cartesian frame convention; no transform applied",
                                "wrench_frame_sign_and_moment_origin": None,
                                "controller_payload_compensation": "documented for actual_TCP_force, current settings unverified"},
                "contract_sources": ["https://docs.universal-robots.com/tutorials/communication-protocol-tutorials/rtde-guide.html",
                                     "https://docs.universal-robots.com/tutorials/communication-protocol-tutorials/rtde-python-client-guide.html"],
                "tcp_offset": None, "payload": None, "hardware_zero_bias": None,
                "wrench_axes_sign_moment_origin": None, "native_acquisition_latency_s": None,
                "controller_host_clock_mapping": None, "alignment_uncertainty_s": None,
                "our_baseline_subtracted": False, "recorder_sha256": sha(__file__),
                "python_version": __import__("sys").version, "numpy_version": np.__version__,
                "execution_bound": "finite read-call budget, not a sampling tolerance; native read duration and disk throughput live-unverified"}
    try:
        metadata["extra_output_types"] = extra_types
        metadata["native_setting_sources"] = {name: {"source": "unaltered per-packet native output", "array": name}
                                              for name in ("tcp_offset", "payload", "payload_cog", "payload_inertia") if name in extra_types}
        metadata["producer"] = source.describe()
        metadata["evidence_kind"] = metadata["producer"].get("evidence_kind", "UNVERIFIED session provenance")
        write_json(output / "provenance.json", metadata)
        write_json(output / "status.json", status)
        with journal.open("x") as f:
            for _ in range(max_read_calls):
                if len(rows) == max_samples:
                    break
                index = len(rows)
                begin = clock.monotonic_ns()
                packet = source.next_packet()
                receipt = clock.monotonic_ns()
                wall = clock.wall_ns()
                status["read_calls"] += 1
                if packet is None:
                    status["empty_reads"] += 1
                    continue
                native = packet_fields(packet, extra_types)
                row = {"record_index": index, "host_read_begin_monotonic_ns": begin,
                       "host_receipt_monotonic_ns": receipt, "host_receipt_wall_ns": wall,
                       "native": native}
                # Reversible failure evidence is saved before any rejection.
                f.write(json.dumps(safe_json(row), allow_nan=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
                status["received_records"] += 1
                if receipt < begin or (rows and begin < rows[-1]["host_receipt_monotonic_ns"]):
                    raise ValueError("host monotonic timestamp ordering failed")
                validate_packet(native, rows[-1]["native"]["timestamp"] if rows else None)
                for field, kind in extra_types.items():
                    a = np.asarray(native[field])
                    shape = {"DOUBLE": (), "INT32": (), "UINT32": (), "VECTOR3D": (3,), "VECTOR6D": (6,)}.get(kind)
                    if shape is None or a.shape != shape or a.dtype.kind not in "fiu" or not np.isfinite(a).all():
                        raise ValueError(f"missing/malformed/nonfinite requested output {field}")
                    if kind in ("INT32", "UINT32") and (a.dtype.kind not in "iu" or int(a)<(-2**31 if kind=="INT32" else 0) or int(a)>2**(31 if kind=="INT32" else 32)-1):
                        raise ValueError(f"invalid integer output {field}")
                rows.append(row)
                status["valid_samples"] = len(rows)
        if len(rows) != max_samples:
            raise ValueError("bounded read-call budget exhausted; capture incomplete")
        status["state"] = "COMPLETE"
    except BaseException as exc:
        failure = exc
        status["state"] = "INTERRUPTED" if isinstance(exc, (KeyboardInterrupt, InterruptedError)) else "FAILED"
        status["causal_error"] = f"{type(exc).__name__}: {exc}"
    finally:
        # NPZ is a derived convenience view; the durable journal is authoritative.
        try:
            arrays = {"recording_schema": np.array(SCHEMA_ID),
                      "capture_complete": np.array(status["state"] == "COMPLETE"),
                      "record_index": np.array([r["record_index"] for r in rows], dtype=np.int64)}
            for name in FIELDS:
                shape = (-1,) if name == "timestamp" else (-1, 6)
                arrays[name] = np.array([r["native"][name] for r in rows], dtype=np.float64).reshape(shape)
            for name, kind in extra_types.items():
                trailing = {"DOUBLE": (), "INT32": (), "UINT32": (), "VECTOR3D": (3,), "VECTOR6D": (6,)}[kind]
                dtype = np.int64 if kind in ("INT32", "UINT32") else np.float64
                arrays[name] = np.array([r["native"][name] for r in rows], dtype=dtype).reshape((len(rows),)+trailing)
            for name in ("host_read_begin_monotonic_ns", "host_receipt_monotonic_ns", "host_receipt_wall_ns"):
                arrays[name] = np.array([r[name] for r in rows], dtype=np.int64)
            with (output / "samples.tmp.npz").open("xb") as f:
                np.savez(f, **arrays)
                f.flush()
                os.fsync(f.fileno())
            os.replace(output / "samples.tmp.npz", output / "samples.npz")
            status["samples_sha256"] = sha(output / "samples.npz")
            status["journal_sha256"] = sha(journal) if journal.exists() else None
            write_json(output / "status.json", status)
        except BaseException as preserve_error:
            # Preserve original causal error; never call preservation failure success.
            if failure is not None:
                failure.add_note(f"Additional preservation failure: {preserve_error}")
            else:
                raise
    if failure is not None:
        raise failure
    return status


class SoftwareClient:
    """SOFTWARE TEST ONLY; deterministic DataObject-shaped packets, no networking."""

    def __init__(self, count, interrupt_after=None):
        self.count = count
        self.index = 0
        self.interrupt_after = interrupt_after

    def receive_buffered(self, binary=False, buffer_limit=None):
        if binary is not False or buffer_limit is not None:
            raise ValueError("changed documented receive semantics")
        if self.interrupt_after is not None and self.index == self.interrupt_after:
            raise InterruptedError("SOFTWARE TEST ONLY interrupted capture")
        i = self.index
        if i >= self.count:
            return None
        self.index += 1
        return SimpleNamespace(timestamp=10. + i * .008,
                               actual_TCP_pose=[.1 + i * .00001, .2, .3, 0., .1, -.2],
                               actual_TCP_force=[1. + i * .01, -2., 3., -.04, .05, -.06])


def main():
    # Record the software-test source selected by this offline CLI.
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--software-test", action="store_true", required=True,
                   help="required; there is no robot endpoint/connection option")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--samples", type=int, default=40)
    p.add_argument("--interrupt-after", type=int)
    p.add_argument("--qualify", action="store_true", help="run the existing offline validator on saved output")
    args = p.parse_args()
    if args.out.exists():
        p.error("output path already exists; no capture or inspection overwritten")
    client = SoftwareClient(args.samples, args.interrupt_after)
    source = BufferedRTDESource(client, {"controller_version": None, "protocol_version": None,
                                       "requested_frequency_hz": None, "configuration": "SOFTWARE TEST ONLY"})
    # Label fixture provenance at source, never as a real controller version.
    describe = source.describe
    source.describe = lambda: {**describe(), "evidence_kind": "SOFTWARE TEST ONLY"}
    failed = False
    try:
        record(source, args.out, args.samples)
    except (Exception, KeyboardInterrupt):
        failed = True
    if args.qualify and (args.out / "samples.npz").exists() and not (args.out / "inspection").exists():
        from qualify import run
        result = run(args.out / "samples.npz", args.out / "inspection")
        return 1 if failed else result
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
