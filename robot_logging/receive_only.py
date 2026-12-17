"""Receive-only RTDE preparation. Future hardware invocation requires separate approval."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import signal
import sys
import time
from types import ModuleType

import acquire

PINNED = {'rtde.py': acquire.REFERENCE_SHA256,
          'serialize.py': '96a1b1ff3938b1b416221276d8f185a343dea824df41e7bf23ab09a2aba960d7'}
BASE_EXTRA = {'actual_q':'VECTOR6D','actual_qd':'VECTOR6D','actual_TCP_speed':'VECTOR6D','target_TCP_pose':'VECTOR6D',
              'tcp_offset':'VECTOR6D','robot_mode':'INT32','safety_mode':'INT32',
              'runtime_state':'UINT32','robot_status_bits':'UINT32','safety_status_bits':'UINT32',
              'speed_scaling':'DOUBLE','payload':'DOUBLE'}
ALLOWED_CLIENT_METHODS = {'connect','negotiate_protocol_version','get_controller_version',
                          'send_output_setup','send_start','is_connected','receive_buffered','disconnect'}


#############################
### Pinned RTDE interface ###
#############################

def output_types(version):
    # Choose documented RTDE fields for the detected controller version.
    version=tuple(version)
    if len(version)!=4 or any(not isinstance(v,int) or v<0 for v in version) or version[0] not in (5,10):
        raise ValueError('Unestablished controller family/version; no guessed recipe')
    result=dict(BASE_EXTRA)
    if version[0]==10 or version[:2]>=(5,5):result['payload_cog']='VECTOR3D'
    if version[0]==10 or version[:2]>=(5,9):result['ft_raw_wrench']='VECTOR6D'
    if version[0]==10 or version[:2]>=(5,11):result['payload_inertia']='VECTOR6D'
    return result


def load_pinned_factory(directory):
    """Reuse the preserved official library unchanged, no install or protocol reimplementation."""
    directory=Path(directory).resolve()
    for name,digest in PINNED.items():
        if acquire.sha(directory/name)!=digest:raise ValueError(f'Unverified RTDE library source: {name}')
    if any(n=='rtde' or n.startswith('rtde.') for n in sys.modules):
        raise RuntimeError('RTDE already imported; refuse to replace an active library/module')
    package=ModuleType('rtde');package.__path__=[str(directory)]
    sys.modules['rtde']=package
    for name in ('serialize','rtde'):
        spec=importlib.util.spec_from_file_location('rtde.'+name,directory/(name+'.py'))
        mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod
        spec.loader.exec_module(mod)
        setattr(package,name,mod)
    return package.rtde.RTDE


class ReceiveSource(acquire.BufferedRTDESource):
    def __init__(self,client,session,extras,deadline):
        super().__init__(client,session)
        self.extra_types=extras
        self.deadline=deadline
        self.previous=None
        self.gaps=[]
        self.requested_frequency=session['frequency_requested_hz']

    def describe(self):
        return {**super().describe(), 'evidence_kind': self.session['evidence_kind']}

    def next_packet(self):
        # Read a packet and log cadence gaps without inventing acceptance tolerances.
        if time.monotonic()>=self.deadline:raise TimeoutError('Receive-only wall-time budget expired')
        if not self.client.is_connected():raise ConnectionError('RTDE disconnected; no reconnect/recovery')
        packet=super().next_packet()
        if packet is None:
            time.sleep(.001)  # polling backoff, NOT a timing acceptance tolerance
            return None
        timestamp=getattr(packet,'timestamp',None)
        if isinstance(timestamp,(float,int)) and self.previous is not None:
            dt=timestamp-self.previous
            nominal=1./self.requested_frequency
            # Diagnostic only: retain exact dt and nominal cadence; NOT a scientific rejection.
            if dt>nominal:
                self.gaps.append({'after_timestamp':self.previous,'timestamp':timestamp,
                                  'observed_delta_s':dt,'requested_nominal_s':nominal,
                                  'meaning':'interval exceeds requested nominal; not proof of dropped sensor samples'})
        if isinstance(timestamp,(float,int)):self.previous=timestamp
        return packet


####################################
### Bounded receive-only capture ###
####################################

def capture(host,output,source_dir,samples,frequency,max_seconds,settings=None,factory=None):
    """One output subscription to port30004 only. No control/deployment imports or writes."""
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False)
    receipt={'state':'PREFLIGHT','host':host,'port':30004,'mode':'RTDE OUTPUTS ONLY',
             'samples':samples,'frequency_requested_hz':frequency,'max_seconds':max_seconds,
             'evidence_kind':'SOFTWARE TEST ONLY' if factory is not None else 'UNVERIFIED hardware receive-only session',
             'operator_supplied_settings':settings or {},'motions_requested':0,
             'receive_tool_sha256':acquire.sha(__file__),'client_source_hashes':PINNED,
             'field_units':{'timestamp':'s since controller start','actual_TCP_pose':'m,m,m,rad,rad,rad rotation vector',
                            'actual_TCP_force':'N,N,N,Nm,Nm,Nm nominal interface SI',
                            'actual_q':'rad','actual_qd':'rad/s','actual_TCP_speed':'m/s,m/s,m/s,rad/s,rad/s,rad/s',
                            'target_TCP_pose':'m,m,m,rad,rad,rad rotation vector','tcp_offset':'m,m,m,rad,rad,rad rotation vector',
                            'payload':'kg','payload_cog':'m','payload_inertia':'kg*m^2',
                            'ft_raw_wrench':'N,N,N,Nm,Nm,Nm nominal interface SI',
                            'robot_mode':'native integer code','safety_mode':'native integer code',
                            'runtime_state':'native integer code','robot_status_bits':'native bitmask',
                            'safety_status_bits':'native bitmask','speed_scaling':'dimensionless'},
             'fixed_transforms':{'P_from_robot_base':None,'sensor_to_TCP':None,'source':'operator/independent survey required; not applied'},
             'native_settings':{'tcp_offset':'recorded per packet; flange-to-configured-TCP, m and rotation-vector rad',
                                'payload':'recorded per packet, kg',
                                'payload_cog':'recorded if documented version supports it, m',
                                'payload_inertia':'recorded if documented version supports it, kg*m^2'},
             'conventions':{'pose':'unmodified controller Cartesian TCP pose, m and rotation-vector rad',
                            'actual_TCP_force':'unmodified interface-provided wrench, nominal N/Nm; payload compensated per documentation, current calibration/sign/reference unresolved',
                            'ft_raw_wrench':'separate native channel when supported, Tool Flange frame per documentation; not payload compensated or zeroed by zero_ftsensor; physical calibration unverified'},
             'operator_required_unknowns':['physical TCP survey','sensor model/calibration','actual wrench sign/reference verification','hardware-zero/bias state','approved limits','independent metrology and synchronization'],
             'independent_metrology_synchronization':None}
    acquire.write_json(output/'session.json',receipt)
    client=None;source=None;failure=None
    try:
        factory=load_pinned_factory(source_dir) if factory is None else factory
        client=factory(host,30004)
        client.connect()
        if not client.negotiate_protocol_version(2):raise RuntimeError('Protocol2 negotiation rejected')
        version=client.get_controller_version()
        extras=output_types(version)
        receipt.update(controller_version=list(version),protocol_version=2,
                       output_names=list(acquire.FIELDS)+list(extras),
                       output_types=list(acquire.TYPES)+list(extras.values()))
        if not client.send_output_setup(receipt['output_names'],receipt['output_types'],frequency=frequency):
            raise RuntimeError('Required output recipe rejected; no silent field omission/fallback')
        if not client.send_start():raise RuntimeError('RTDE output streaming request rejected')
        receipt['state']='RECEIVING'
        acquire.write_json(output/'session.json',receipt)
        source=ReceiveSource(client,receipt,extras,time.monotonic()+max_seconds)
        acquire.record(source,output/'capture',samples,max_read_calls=max(samples, int(max_seconds*2000)))
        receipt['state']='COMPLETE'
    except BaseException as exc:
        failure=exc;receipt['state']='INTERRUPTED' if isinstance(exc,(KeyboardInterrupt,InterruptedError)) else 'FAILED'
        receipt['causal_error']=f'{type(exc).__name__}: {exc}'
    finally:
        if source is not None:
            acquire.write_json(output/'gap_diagnostics.json',{'events':source.gaps,
                'policy':'report requested-cadence deviations only; no invented admission tolerance/clock mapping'})
        if client is not None:
            try:client.disconnect()  # closes THIS RTDE socket; no program stop or robot command
            except Exception as exc:
                receipt['disconnect_error']=str(exc)
                if failure is None:failure=exc;receipt['state']='FAILED'
        acquire.write_json(output/'session.json',receipt)
    if failure is not None:raise failure
    return receipt


def main():
    # Check the explicit receive-only CLI arguments and start the bounded capture.
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--receive-only',action='store_true',required=True)
    p.add_argument('--host',required=True)
    p.add_argument('--client-source-dir',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--samples',type=int,required=True)
    p.add_argument('--frequency',type=float,required=True)
    p.add_argument('--max-seconds',type=float,required=True)
    p.add_argument('--operator-settings',type=Path)
    args=p.parse_args()
    import math
    if args.samples<=0 or not math.isfinite(args.frequency) or not 0<args.frequency<=500 or not math.isfinite(args.max_seconds) or args.max_seconds<=0:
        p.error('positive finite logging bounds required; frequency<=documented e-Series500Hz')
    settings=json.loads(args.operator_settings.read_text()) if args.operator_settings else {}
    if not isinstance(settings,dict):p.error('operator settings must be a JSON object, not certification')
    def expired(*_):raise TimeoutError('Receive-only total wall-time budget expired')
    def interrupted(*_):raise InterruptedError('Receive-only SIGTERM; preserve partial data, no recovery motion')
    old_alarm=signal.signal(signal.SIGALRM,expired);old_term=signal.signal(signal.SIGTERM,interrupted)
    signal.setitimer(signal.ITIMER_REAL,args.max_seconds)
    try:
        capture(args.host,args.out,args.client_source_dir,args.samples,args.frequency,args.max_seconds,settings)
        return 0
    except (Exception,KeyboardInterrupt) as exc:
        print(f'{type(exc).__name__}: {exc}',file=sys.stderr);return 1
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
        signal.signal(signal.SIGALRM,old_alarm);signal.signal(signal.SIGTERM,old_term)


if __name__=='__main__':raise SystemExit(main())
