"""Separate native IMU stream; each return keeps its own sensor timestamp.

The caller must not infer 50 Hz from a requested sampling rate. Repeated native
timestamps are omitted and measured rates are reported when the stream closes.
"""
from pathlib import Path
import threading
import time
import msgpack
from .rpc import RPC


def interval_quantiles_ms(intervals):
    if not intervals:return None
    values=sorted(v/1e6 for v in intervals)
    def at(q):
        x=(len(values)-1)*q
        lo=int(x)
        return values[lo]+(values[min(lo+1,len(values)-1)]-values[lo])*(x-lo)
    return [at(q) for q in (.5,.95,.99,1.)]


class IMUStream:
    def __init__(self, host, port, agent, session, requested_hz=50.):
        if not 0 < requested_hz <= 100:
            raise ValueError('Invalid IMU request rate')
        self.host, self.port, self.agent = host, port, agent
        self.path = Path(session)/'observations'/agent/'imu.msgpack'
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.requested_hz = requested_hz
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, name=f'imu-{agent}', daemon=True)
        self.summary = dict(agent=agent, requested_hz=requested_hz, retained=0, repeated=0,
                            first_sensor_ns=None, last_sensor_ns=None, first_host_ns=None,
                            last_host_ns=None, status='pending', native_sequence_available=False)

    def start(self):
        self.thread.start()

    def _run(self):
        part = self.path.with_suffix('.msgpack.part')
        client = None
        last = None
        last_host = None
        sensor_intervals=[]
        host_intervals=[]
        packer = msgpack.Packer(use_bin_type=True)
        try:
            client = RPC(self.host, self.port, timeout=5)
            with part.open('wb') as stream:
                while not self.stop_event.is_set():
                    started = time.monotonic()
                    before = time.monotonic_ns()
                    reading = client.call('getImuData', 'Imu', self.agent)
                    after = time.monotonic_ns()
                    stamp = reading.get('time_stamp')
                    if not isinstance(stamp, int) or stamp < 0:
                        raise ValueError('IMU has no valid native nanosecond timestamp')
                    if last is not None and stamp < last:
                        raise ValueError('IMU native clock regressed; recording requires a new epoch')
                    if stamp != last:
                        arrival=time.monotonic_ns()
                        stream.write(packer.pack(dict(agent=self.agent, sensor='Imu',
                            sensor_time_stamp_ns=stamp, host_rpc_monotonic_bounds_ns=[before, after],
                            arrival_host_monotonic_ns=arrival,arrival_wall_ns=time.time_ns(), data=reading,
                            frame='AirSim sensor native', units='native IMU RPC')))
                        self.summary['retained'] += 1
                        if self.summary['first_sensor_ns'] is None:
                            self.summary['first_sensor_ns'] = stamp
                            self.summary['first_host_ns'] = arrival
                        else:
                            sensor_intervals.append(stamp-last)
                            host_intervals.append(arrival-last_host)
                        self.summary['last_sensor_ns'] = stamp
                        self.summary['last_host_ns'] = arrival
                        last = stamp
                        last_host = arrival
                    else:
                        self.summary['repeated'] += 1
                    self.stop_event.wait(max(0.,1./self.requested_hz-(time.monotonic()-started)))
            if self.summary['retained'] == 0:
                raise ValueError('IMU stream returned no new sample')
            part.rename(self.path)
            duration = (self.summary['last_sensor_ns']-self.summary['first_sensor_ns'])/1e9
            self.summary['observed_hz'] = ((self.summary['retained']-1)/duration if duration>0 else None)
            host_duration=(self.summary['last_host_ns']-self.summary['first_host_ns'])/1e9
            self.summary['observed_host_hz']=((self.summary['retained']-1)/host_duration if host_duration>0 else None)
            for label, intervals in [('sensor',sensor_intervals),('host',host_intervals)]:
                self.summary[label+'_interval_ms_p50_p95_p99_max']=interval_quantiles_ms(intervals)
            self.summary['completeness_claim']='latest-value polling; missing native sequence number prevents proof of complete capture'
            self.summary['status'] = 'complete'
        except Exception as exc:
            self.summary['status'] = 'failed'
            self.summary['error'] = str(exc)
        finally:
            if client is not None:
                client.close()

    def finish(self):
        self.stop_event.set()
        self.thread.join(timeout=10)
        if self.thread.is_alive():
            self.summary['status'] = 'failed'
            self.summary['error'] = 'IMU worker did not stop within 10 seconds'
        return dict(self.summary)
