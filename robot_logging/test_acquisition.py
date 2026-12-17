"""SOFTWARE TEST ONLY: no hardware, sensor validation or physical-readiness claim."""
import ast
import importlib.util
import json
import os
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np

import acquire
import qualify

EVIDENCE = Path(os.environ.get('OFFLINE_LOGGING_EVIDENCE', ''))


def source(count=8, interrupt_after=None):
    s = acquire.BufferedRTDESource(acquire.SoftwareClient(count, interrupt_after), {
        'controller_version': None, 'protocol_version': None, 'configuration': 'SOFTWARE TEST ONLY'})
    describe = s.describe
    s.describe = lambda: {**describe(), 'evidence_kind': 'SOFTWARE TEST ONLY'}
    return s


class AcquisitionTests(unittest.TestCase):
    def capture(self, folder, count=8, **kwargs):
        return acquire.record(source(count), folder, count, **kwargs)

    def test_mock_capture_saved_output_existing_validator(self):
        with tempfile.TemporaryDirectory() as d, patch('socket.socket', side_effect=AssertionError('NO HARDWARE')):
            p = Path(d)
            self.capture(p / 'capture')
            self.assertEqual(qualify.run(p/'capture/samples.npz', p/'report'), 2)
            r = json.loads((p/'report/report.json').read_text())
            self.assertEqual(r['structural_status'], 'PASS')
            self.assertEqual(r['evidence_kind'], 'SOFTWARE TEST ONLY')
            self.assertEqual(r['physical_collection'], 'BLOCKED')
            self.assertIsNone(r['timing']['alignment_uncertainty_s'])
            self.assertEqual(len(list((p/'report').glob('*.png'))), 4)

    def test_original_wrench_bitwise_unchanged_and_full_pose(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'capture'
            self.capture(p)
            a = qualify.read_log(p/'samples.npz')
            expected = np.array([[1.+i*.01,-2.,3.,-.04,.05,-.06] for i in range(8)])
            np.testing.assert_array_equal(a['actual_TCP_force'].view(np.uint64), expected.view(np.uint64))
            self.assertEqual(a['actual_TCP_pose'].shape, (8, 6))
            self.assertNotIn('ft_world', a)
            self.assertNotIn('t', a)
            self.assertFalse(json.loads((p/'provenance.json').read_text())['our_baseline_subtracted'])

    @unittest.skipUnless((EVIDENCE / "SOURCES/rtde.py").is_file() and (EVIDENCE / "SOURCES/serialize.py").is_file(), "pinned lab RTDE source not available")
    def test_source_fields_recipe_and_real_api_signature(self):
        xml = ET.parse(Path(__file__).with_name('rtde_acquisition_recipe.xml'))
        fields = xml.getroot().find('recipe')
        self.assertEqual([r.attrib['name'] for r in fields], list(acquire.FIELDS))
        self.assertEqual([r.attrib['type'] for r in fields], list(acquire.TYPES))
        tree = ast.parse((EVIDENCE/'SOURCES/rtde.py').read_text())
        receive = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name=='receive_buffered')
        self.assertEqual([a.arg for a in receive.args.args], ['self','binary','buffer_limit'])
        self.assertEqual(acquire.sha(EVIDENCE/'SOURCES/rtde.py'), acquire.REFERENCE_SHA256)

    @unittest.skipUnless((EVIDENCE / "SOURCES/rtde.py").is_file() and (EVIDENCE / "SOURCES/serialize.py").is_file(), "pinned lab RTDE source not available")
    def test_official_decode_float64_to_recorder_to_archive(self):
        path = EVIDENCE/'SOURCES/serialize.py'
        spec = importlib.util.spec_from_file_location('source_checked_ur_serialize', path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)  # struct only; no robot/client construction.
        config = mod.DataConfig.unpack_recipe(b'\x01DOUBLE,VECTOR6D,VECTOR6D')
        config.names = list(acquire.FIELDS)
        values = [12.5,.1,.2,.3,-.4,.5,-.6, -0.,1.234567890123,-2.,3.,1e-12,-1e3]
        packet = config.unpack(struct.pack('>B13d',1,*values))
        class Decoded:
            def describe(self): return {'evidence_kind':'SOFTWARE TEST ONLY', 'source':'official decoded fixture'}
            def next_packet(self): return packet
        with tempfile.TemporaryDirectory() as d:
            acquire.record(Decoded(), Path(d)/'capture',1)
            a = qualify.read_log(Path(d)/'capture/samples.npz')
            np.testing.assert_array_equal(a['actual_TCP_force'][0].view(np.uint64), np.array(values[7:]).view(np.uint64))

    def test_timestamp_duplicate_and_backwards_rejected_with_last_record(self):
        for timestamp in [10.,9.]:
            s = source(3)
            original = s.next_packet
            count = [0]
            def packet():
                p = original()
                count[0] += 1
                if count[0] == 2: p.timestamp=timestamp
                return p
            s.next_packet = packet
            with tempfile.TemporaryDirectory() as d:
                p = Path(d)/'capture'
                with self.assertRaisesRegex(ValueError,'timestamp'):
                    acquire.record(s,p,3)
                self.assertEqual(len((p/'packets.jsonl').read_text().splitlines()),2)
                self.assertEqual(json.loads((p/'status.json').read_text())['valid_samples'],1)
                self.assertEqual(qualify.run(p/'samples.npz',Path(d)/'report'),1)

    def test_missing_nonfinite_and_wrong_shape_preserved_not_qualified(self):
        for fault in ['missing','nan','shape']:
            s=source(2)
            original=s.next_packet
            def packet():
                p=original()
                if fault=='missing':del p.actual_TCP_force
                if fault=='nan':p.actual_TCP_force[2]=float('nan')
                if fault=='shape':p.actual_TCP_pose=[0,0,0]
                return p
            s.next_packet=packet
            with tempfile.TemporaryDirectory() as d:
                p=Path(d)/'capture'
                with self.assertRaises(ValueError):acquire.record(s,p,2)
                text=(p/'packets.jsonl').read_text()
                self.assertEqual(len(text.splitlines()),1)
                if fault=='nan':self.assertIn('nonfinite_float64_bits_be',text)
                self.assertEqual(json.loads((p/'status.json').read_text())['state'],'FAILED')

    def test_interrupted_capture_prefix_preserved_and_validator_fails_complete_admission(self):
        for error in [InterruptedError('injected'),KeyboardInterrupt()]:
            s=source(8)
            original=s.next_packet
            count=[0]
            def packet():
                if count[0]==3:raise error
                count[0]+=1
                return original()
            s.next_packet=packet
            with tempfile.TemporaryDirectory() as d:
                p=Path(d)/'capture'
                with self.assertRaises(type(error)):acquire.record(s,p,8)
                status=json.loads((p/'status.json').read_text())
                self.assertEqual(status['state'],'INTERRUPTED')
                self.assertEqual(status['valid_samples'],3)
                self.assertEqual(len((p/'packets.jsonl').read_text().splitlines()),3)
                self.assertEqual(qualify.run(p/'samples.npz',Path(d)/'report'),1)

    def test_causal_native_baseline_preserves_interface_wrench(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            self.capture(p/'capture')
            meta={'baseline':{'clock_domain':'controller_uptime_s','start':10.,'end':10.016,'probe_start':10.024}}
            (p/'m.json').write_text(json.dumps(meta))
            self.assertEqual(qualify.run(p/'capture/samples.npz',p/'report',p/'m.json'),2)
            original=qualify.read_log(p/'capture/samples.npz')['actual_TCP_force']
            preserved=qualify.read_log(p/'report/preserved_arrays.npz')['actual_TCP_force']
            np.testing.assert_array_equal(original,preserved)
            derived=qualify.read_log(p/'report/derived_saved_wrench.npz')
            self.assertTrue(np.isnan(derived['saved_wrench_minus_past_mean'][:3]).all())
            np.testing.assert_allclose(derived['mean'], original[:3].mean(axis=0),rtol=0,atol=0)

    def test_no_clock_domain_substitution(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            self.capture(p/'capture')
            (p/'m.json').write_text(json.dumps({'baseline':{'clock_domain':'host_time.time'}}))
            self.assertEqual(qualify.run(p/'capture/samples.npz',p/'report',p/'m.json'),1)

    def test_journal_modification_and_truncation_rejected(self):
        for truncate in [True,False]:
            with tempfile.TemporaryDirectory() as d:
                p=Path(d)
                self.capture(p/'capture')
                j=p/'capture/packets.jsonl'
                text=j.read_text()
                j.write_text(text[:-1] if truncate else text.replace('1.0, -2.0','1.5, -2.0',1))
                self.assertEqual(qualify.run(p/'capture/samples.npz',p/'report'),1)

    def test_no_overwrite_existing_capture(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'capture'
            self.capture(p)
            before=acquire.sha(p/'packets.jsonl')
            with self.assertRaises(FileExistsError):self.capture(p)
            self.assertEqual(acquire.sha(p/'packets.jsonl'),before)

    def test_mutable_native_buffers_are_snapshotted(self):
        class Mutable:
            def __init__(self):self.i=0;self.force=[0.]*6
            def describe(self):return {'evidence_kind':'SOFTWARE TEST ONLY'}
            def next_packet(self):
                self.i+=1
                self.force[:]=[float(self.i)]*6
                return SimpleNamespace(timestamp=float(self.i),actual_TCP_pose=[0.]*6,actual_TCP_force=self.force)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'capture'
            acquire.record(Mutable(),p,3)
            np.testing.assert_array_equal(qualify.read_log(p/'samples.npz')['actual_TCP_force'][:,0],[1,2,3])

    def test_empty_polls_bounded_without_fabricated_samples(self):
        s=source(3)
        original=s.next_packet
        count=[0]
        def packet():
            count[0]+=1
            return None if count[0]==1 else original()
        s.next_packet=packet
        with tempfile.TemporaryDirectory() as d:
            status=acquire.record(s,Path(d)/'capture',3,max_read_calls=4)
            self.assertEqual(status['valid_samples'],3)
            self.assertEqual(status['empty_reads'],1)
        with tempfile.TemporaryDirectory() as d:
            s=source(3);s.next_packet=lambda:None
            with self.assertRaisesRegex(ValueError,'budget exhausted'):
                acquire.record(s,Path(d)/'capture',3,max_read_calls=4)

    def test_backend_exception_and_bad_signature_fail_closed(self):
        class Bad:
            def receive_buffered(self):return None
        with self.assertRaises(TypeError):acquire.BufferedRTDESource(Bad(),{})
        s=source(3)
        s.next_packet=lambda:(_ for _ in ()).throw(ConnectionError('SOFTWARE injected'))
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'capture'
            with self.assertRaises(ConnectionError):acquire.record(s,p,3)
            status=json.loads((p/'status.json').read_text())
            self.assertIn('ConnectionError',status['causal_error'])
            self.assertEqual(status['valid_samples'],0)

    def test_cli_mock_to_existing_validator_and_partial_path(self):
        for interrupt in [None, 2]:
            with tempfile.TemporaryDirectory() as d:
                p=Path(d)/'capture'
                argv=['acquire.py','--software-test','--samples','5','--out',str(p),'--qualify']
                if interrupt is not None:argv+=['--interrupt-after',str(interrupt)]
                with patch('sys.argv',argv), patch('socket.socket',side_effect=AssertionError('NO HARDWARE')):
                    self.assertEqual(acquire.main(),2 if interrupt is None else 1)
                report=json.loads((p/'inspection/report.json').read_text())
                self.assertEqual(report['evidence_kind'],'SOFTWARE TEST ONLY')
                self.assertEqual(report['structural_status'],'PASS' if interrupt is None else 'FAIL')

    def test_changed_archive_rejected_even_if_alternate_filename(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            self.capture(p/'capture')
            a=qualify.read_log(p/'capture/samples.npz')
            a['extra_unbound']=np.array(0.)
            np.savez(p/'capture/other.npz',**a)
            self.assertEqual(qualify.run(p/'capture/other.npz',p/'report'),1)

    def test_mock_cli_cannot_accept_robot_endpoint(self):
        with patch('sys.argv',['acquire.py','--software-test','--out','/tmp/unused','--host','NOT_A_ROBOT']), patch('sys.stderr'):
            with self.assertRaises(SystemExit) as exc:acquire.main()
            self.assertEqual(exc.exception.code,2)


if __name__=='__main__':unittest.main(verbosity=2)
