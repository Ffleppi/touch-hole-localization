"""SOFTWARE TEST ONLY: fake clients, no hardware connection/motion/simulation."""
import ast
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import acquire
import qualify
import receive_only as ro

SOURCES=Path(os.environ.get('OFFLINE_LOGGING_EVIDENCE', '')) / 'SOURCES'


class FakeClient:
    def __init__(self,host,port):
        assert port==30004
        self.calls=[];self.index=0;self.connected=True;self.names=[];self.types=[]
        self.fault=None
    def connect(self):self.calls.append('connect')
    def negotiate_protocol_version(self,v):self.calls.append('negotiate_protocol_version');assert v==2;return True
    def get_controller_version(self):self.calls.append('get_controller_version');return (5,12,0,0)
    def send_output_setup(self,names,types,frequency):
        self.calls.append('send_output_setup');self.names=names;self.types=types;return True
    def send_start(self):self.calls.append('send_start');return True
    def is_connected(self):return self.connected and not(self.fault=='disconnect' and self.index==2)
    def disconnect(self):self.calls.append('disconnect');self.connected=False
    def receive_buffered(self,binary=False,buffer_limit=None):
        self.calls.append('receive_buffered');assert binary is False and buffer_limit is None
        i=self.index;self.index+=1
        if self.fault=='interrupt' and i==2:raise KeyboardInterrupt()
        values={'timestamp':10.+i*.008,'actual_TCP_pose':[.1,.2,.3,.4,.5,.6],
                'actual_TCP_force':[1.,-2.,3.,-.1,.2,-.3]}
        for name,kind in zip(self.names,self.types):
            if name not in values:values[name]=([.01]*int(kind[6]) if kind.startswith('VECTOR') else 1)
        if self.fault=='duplicate' and i==2:values['timestamp']=10.008
        if self.fault=='gap' and i>=2:values['timestamp']+=.08
        if self.fault=='missing' and i==2:del values['robot_mode']
        if self.fault=='nan' and i==2:values['payload']=float('nan')
        return SimpleNamespace(**values)
    def __getattr__(self,name):raise AssertionError('Unapproved method accessed: '+name)


class ReceiveOnlyTests(unittest.TestCase):
    def run_fake(self,folder,fault=None):
        holder=[]
        def factory(host,port):
            client=FakeClient(host,port);client.fault=fault;holder.append(client);return client
        result=ro.capture('SOFTWARE_TEST_NOT_A_ROBOT',folder,SOURCES,5,125.,2.,factory=factory)
        return result,holder[0]

    def test_output_only_full_session_to_validator(self):
        with tempfile.TemporaryDirectory() as d,patch('socket.socket',side_effect=AssertionError('NO NETWORK')):
            p=Path(d);receipt,client=self.run_fake(p/'session')
            self.assertEqual(receipt['state'],'COMPLETE')
            self.assertTrue(set(client.calls)<=ro.ALLOWED_CLIENT_METHODS)
            self.assertEqual(qualify.run(p/'session/capture/samples.npz',p/'report'),2)
            a=qualify.read_log(p/'session/capture/samples.npz')
            for field in ['tcp_offset','payload','payload_cog','payload_inertia','ft_raw_wrench','robot_mode','runtime_state','safety_status_bits']:
                self.assertIn(field,a)
            np.testing.assert_array_equal(a['actual_TCP_force'][0],[1,-2,3,-.1,.2,-.3])

    def test_faults_keep_trigger_and_partial_prefix(self):
        for fault in ['interrupt','duplicate','missing','nan','disconnect']:
            with tempfile.TemporaryDirectory() as d:
                p=Path(d)
                with self.assertRaises(BaseException):self.run_fake(p/'session',fault)
                session=json.loads((p/'session/session.json').read_text())
                self.assertIn(session['state'],['FAILED','INTERRUPTED'])
                status=json.loads((p/'session/capture/status.json').read_text())
                self.assertEqual(status['valid_samples'],2)
                self.assertEqual(len((p/'session/capture/packets.jsonl').read_text().splitlines()),2 if fault in ['disconnect','interrupt'] else 3)
                self.assertEqual(qualify.run(p/'session/capture/samples.npz',p/'report'),1)

    def test_gap_reporting_not_new_physical_threshold(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);self.run_fake(p/'session','gap')
            gaps=json.loads((p/'session/gap_diagnostics.json').read_text())
            self.assertTrue(any(e['observed_delta_s']>.08 for e in gaps['events']))
            self.assertEqual(json.loads((p/'session/session.json').read_text())['state'],'COMPLETE')

    @unittest.skipUnless((SOURCES / "rtde.py").is_file() and (SOURCES / "serialize.py").is_file(), "pinned lab RTDE source not available")
    def test_source_pin_and_no_socket_during_library_loading(self):
        with patch.dict(sys.modules),patch('socket.socket',side_effect=AssertionError('NO NETWORK')):
            factory=ro.load_pinned_factory(SOURCES)
            self.assertEqual(factory.__name__,'RTDE')
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'rtde.py').write_text('raise RuntimeError("must not execute")')
            with self.assertRaisesRegex(ValueError,'Unverified'):ro.load_pinned_factory(p)

    def test_motion_capability_static_allowlist(self):
        tree=ast.parse(Path(ro.__file__).read_text())
        methods={n.func.attr for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
                 and ((isinstance(n.func.value,ast.Name) and n.func.value.id=='client') or (isinstance(n.func.value,ast.Attribute) and n.func.value.attr=='client'))}
        self.assertTrue(methods<=ro.ALLOWED_CLIENT_METHODS)
        forbidden={'send','send_input_setup','send_message','zero_ftsensor','movej','speedj','servoj','upload_urscript','go_home_and_stop'}
        self.assertFalse(methods&forbidden)
        imports={n.module for n in ast.walk(tree) if isinstance(n,ast.ImportFrom)}
        imports.update(a.name for n in ast.walk(tree) if isinstance(n,ast.Import) for a in n.names)
        self.assertFalse(any(s and ('sim2real' in s or 'rtde_control' in s or 'rclpy' in s) for s in imports))
        # Adapter's only client call is buffered output receive; no motion path via base.
        base=ast.parse(Path(acquire.__file__).read_text())
        adapter=next(n for n in base.body if isinstance(n,ast.ClassDef) and n.name=='BufferedRTDESource')
        base_methods={n.func.attr for n in ast.walk(adapter) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
                      and isinstance(n.func.value,ast.Attribute) and n.func.value.attr=='client'}
        self.assertEqual(base_methods,{'receive_buffered'})

    def test_version_capabilities_no_silent_unknown_fields(self):
        self.assertNotIn('ft_raw_wrench',ro.output_types((5,8,0,0)))
        self.assertIn('ft_raw_wrench',ro.output_types((5,9,0,0)))
        self.assertNotIn('payload_inertia',ro.output_types((5,10,0,0)))
        self.assertIn('payload_inertia',ro.output_types((5,11,0,0)))
        with self.assertRaises(ValueError):ro.output_types((None,None,None,None))
        with self.assertRaises(ValueError):ro.output_types((3,15,0,0))

    def test_output_setup_failure_no_start_and_retained_receipt(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);holder=[]
            def factory(h,port):
                c=FakeClient(h,port);c.send_output_setup=lambda *a,**kw:False;holder.append(c);return c
            with self.assertRaisesRegex(RuntimeError,'recipe rejected'):
                ro.capture('SOFTWARE_TEST',p/'out',SOURCES,5,125.,2.,factory=factory)
            self.assertNotIn('send_start',holder[0].calls)
            self.assertEqual(json.loads((p/'out/session.json').read_text())['state'],'FAILED')

    def test_actual_cli_path_with_fake_factory_and_interrupt(self):
        for fault in [None,'interrupt']:
            with tempfile.TemporaryDirectory() as d:
                out=Path(d)/'session'
                def factory(host,port):
                    client=FakeClient(host,port);client.fault=fault;return client
                argv=['receive_only.py','--receive-only','--host','SOFTWARE_TEST_NOT_A_ROBOT',
                      '--client-source-dir',str(SOURCES),'--out',str(out),'--samples','5',
                      '--frequency','125','--max-seconds','2']
                with patch('sys.argv',argv),patch.object(ro,'load_pinned_factory',return_value=factory),patch('socket.socket',side_effect=AssertionError('NO NETWORK')):
                    self.assertEqual(ro.main(),0 if fault is None else 1)
                receipt=json.loads((out/'session.json').read_text())
                self.assertEqual(receipt['state'],'COMPLETE' if fault is None else 'INTERRUPTED')


if __name__=='__main__':unittest.main(verbosity=2)
