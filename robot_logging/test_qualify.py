"""NON-RESEARCH synthetic software fixtures; no hardware readiness evidence."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import qualify as q


def fixture():
    n = 20
    return {"t": 1000. + np.arange(n) * .008,
            **{key: np.ones((n,) + shape) for key, shape in q.SCHEMA.items() if key != "t"}}


class OfflineTests(unittest.TestCase):
    def test_exact_source_documented_shapes(self):
        self.assertEqual(q.validate(fixture())["structural_status"], "PASS")
        self.assertEqual(q.validate(fixture())["physical_collection"], "BLOCKED")

    def test_missing_wrench(self):
        a = fixture()
        del a["ft_world"]
        self.assertEqual(q.validate(a)["structural_status"], "FAIL")

    def test_six_wrench_channels_required(self):
        a = fixture()
        a["ft_world"] = a["ft_world"][:, :5]
        self.assertEqual(q.validate(a)["structural_status"], "FAIL")

    def test_nonfinite_in_any_channel(self):
        for key in q.SCHEMA:
            a = fixture()
            a[key].flat[-1] = np.nan
            self.assertEqual(q.validate(a)["structural_status"], "FAIL", key)

    def test_duplicate_and_backwards_times(self):
        for value in (1000., 999.):
            a = fixture()
            a["t"][1] = value
            self.assertEqual(q.validate(a)["structural_status"], "FAIL")

    def test_empty_log(self):
        self.assertEqual(q.validate({k: v[:0] for k, v in fixture().items()})["structural_status"], "FAIL")

    def test_gaps_reported_without_threshold(self):
        a = fixture()
        a["t"][-1] += 2.
        r = q.validate(a)
        self.assertGreater(r["timing"]["interval_summary_s"]["maximum"], 2.)
        check = next(x for x in r["checks"] if x["check"] == "gaps_and_acquisition_alignment")
        self.assertEqual(check["status"], "UNVERIFIABLE")
        self.assertIsNone(r["timing"]["alignment_uncertainty_s"])

    def test_no_native_pose_or_raw_wrench_invented(self):
        r = q.validate(fixture())
        self.assertIn("not raw", r["source_meanings"]["ft_world"])
        self.assertIn("orientation absent", r["source_meanings"]["tcp_pos_w"])
        self.assertIsNone(r["timing"]["native_acquisition_epoch"])

    def test_causal_baseline_no_future_or_retroactive_values(self):
        t = np.arange(10, dtype=float)
        w = np.tile(t[:, None], (1, 6))
        mean, derived, count = q.causal_baseline(t, w, 1, 3, 4)
        self.assertEqual(count, 3)
        np.testing.assert_array_equal(mean, [2.] * 6)
        self.assertTrue(np.isnan(derived[:4]).all())
        np.testing.assert_array_equal(derived[4], [2.] * 6)
        w[5:] = 999999.
        np.testing.assert_array_equal(q.causal_baseline(t, w, 1, 3, 4)[0], mean)

    def test_baseline_invalid_order_empty_or_mismatch(self):
        a = fixture()
        for start, end, probe in ((1000, 1000.08, 1000.08), (999, 999.1, 1000.1),
                                  (1000.001, 1000.002, 1000.1)):
            with self.assertRaises(ValueError):
                q.causal_baseline(a["t"], a["ft_world"], start, end, probe)

    def test_metrology_separate_hashed_and_never_robot(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            label = d / "independent.csv"
            label.write_text("SYNTHETIC NON-RESEARCH\n")
            log = d / "robot.npz"
            log.write_text("unused")
            index = d / "index.json"
            doc = {"unloaded_resting_entrance": {"path": label.name, "sha256": q.sha(label)}}
            index.write_text(json.dumps(doc))
            self.assertEqual(q.evidence_index(index, log)["records"][0]["role"], "unloaded_resting_entrance")
            self.assertEqual(q.evidence_index(index, log)["loaded_entrance_motion"], "MISSING")
            label.write_text("changed")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                q.evidence_index(index, log)
            doc["unloaded_resting_entrance"] = {"path": log.name, "sha256": q.sha(log)}
            index.write_text(json.dumps(doc))
            with self.assertRaisesRegex(ValueError, "robot log"):
                q.evidence_index(index, log)

    def test_cli_full_path_preserves_raw_and_returns_blocked(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            log = d / "software.npz"
            np.savez(log, **fixture())
            before = q.sha(log)
            meta = d / "metadata.json"
            meta.write_text(json.dumps({"evidence_kind": "SYNTHETIC NON-RESEARCH"}))
            with patch("sys.argv", ["qualify.py", "--log", str(log), "--out", str(d / 'report'), "--metadata", str(meta)]):
                self.assertEqual(q.main(), 2)
            self.assertEqual(q.sha(log), before)
            report = json.loads((d / "report/report.json").read_text())
            self.assertEqual(report["evidence_kind"], "SYNTHETIC NON-RESEARCH")
            for k, v in q.read_log(d / "report/preserved_arrays.npz").items():
                np.testing.assert_array_equal(v, fixture()[k])
            self.assertEqual(len(list((d / "report").glob('*.png'))), 4)
            with self.assertRaises(FileExistsError):
                q.run(log, d / 'report')

    def test_pickle_rejected_and_failure_report_preserved(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            log = d / "bad.npz"
            np.savez(log, t=np.array([object()], dtype=object))
            self.assertEqual(q.run(log, d / 'out'), 1)
            r = json.loads((d / 'out/report.json').read_text())
            self.assertIn('ValueError', r['fatal_error'])

    def test_baseline_clock_mismatch_fails(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            np.savez(d / 'log.npz', **fixture())
            (d / 'm.json').write_text(json.dumps({'baseline': {'clock_domain': 'native'}}))
            self.assertEqual(q.run(d / 'log.npz', d / 'out', d / 'm.json'), 1)

    @unittest.skipUnless((Path(__file__).parents[1] / 'hardware/sim2real_node.py').is_file(), 'lab hardware node not included')
    def test_source_actual_save_log_matches_reader(self):
        import ast
        src = Path(__file__).parents[1] / 'hardware/sim2real_node.py'
        tree = ast.parse(src.read_text())
        method = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == 'save_log')
        call = next(n for n in ast.walk(method) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == 'savez')
        self.assertEqual({k.arg for k in call.keywords}, set(q.SCHEMA))


if __name__ == '__main__':
    unittest.main(verbosity=2)
