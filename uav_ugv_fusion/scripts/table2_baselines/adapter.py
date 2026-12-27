"""Bind an experiment to one worker process. Messages cross the original shared link."""
from collections import OrderedDict
import hashlib
import struct
import threading
import time
import zlib
import numpy as np
from uav_ugv_fusion.escort_guidance import GUIDE, EscortExchange, EscortFlight
from uav_ugv_fusion.cloud_reuse import ReusingCloudReceiver
from uav_ugv_fusion.airborne_assistance import AirborneAssistance
from table2_baselines import selectors_3d as policy

# source kind, map time on the UGV, publication or scan ID, unknown fraction
META = struct.Struct('!BdQf')


def install_guide(arm, online, out):
    # Keep the UGV encoder state and the UAV receive cache separate.
    latest = None
    delivered = OrderedDict()
    message = EscortExchange._ground_message
    receive = EscortExchange._receive_air
    ingest = ReusingCloudReceiver.ingest

    def observe(self, points, probability, source, identity, stamp, *args, **kwargs):
        nonlocal latest
        event = ingest(self,points,probability,source,identity,stamp,*args,**kwargs)
        if source==0 and arm=='where2comm':
            latest = (stamp,identity,points[:,:2],probability.max(1))
        if source==1:
            online.append(out/'baseline_ingest.jsonl',dict(frame=identity,points=len(points),
                          action=event['action'],writes=event['writes'],stamp=stamp))
        return event

    def encode(self, ground):
        pair = message(self,ground)
        if pair is None:
            return None
        frame,original = pair
        pos,yaw,stamp = ground
        data = META.pack(0,stamp,0,0.)
        if arm=='voi':
            with self.controller.lock:
                current = self.controller.current
                goal = self.controller.goal_index
            if current and current['goal_index']==goal and 0<=stamp-current['stamp']<=1.2:
                fraction,waypoints = policy.waypoints(current,pos,yaw)
                data = META.pack(1,current['stamp'],current['version'],fraction)+waypoints.tobytes()
        else:
            scan = latest
            if scan is not None and 0<=stamp-scan[0]<=1.2:
                field = policy.car_request(scan[2],scan[3],pos,yaw)
                data = META.pack(2,scan[0],scan[1],0.)+zlib.compress(field.tobytes(),1)
        packet = original+data
        online.append(out/'requests_sent.jsonl',dict(frame=frame,stamp=stamp,bytes=len(packet),
                      sha256=hashlib.sha256(packet).hexdigest(),ready_ns=time.monotonic_ns()))
        return frame,packet

    def decode(self, payload, air):
        reply = receive(self,payload[:GUIDE.size],air)
        frame,stamp,*_ = GUIDE.unpack_from(payload)
        kind,source,seq,fraction = META.unpack_from(payload,GUIDE.size)
        buf = payload[GUIDE.size+META.size:]
        sha = hashlib.sha256(payload).hexdigest()
        with self.lock:
            last = self.beacon
        valid = last is not None and last[2:]==(stamp,frame)
        elements = 0
        if valid and kind:
            car,heading = last[:2]
            assert 0<=stamp-source<=1.2
            if kind==1:
                assert arm=='voi'
                data = np.frombuffer(buf,'<f4').reshape(-1,2)@policy.basis(heading).T+car[:2]
                elements = len(data)
            else:
                assert arm=='where2comm' and kind==2
                data = np.frombuffer(zlib.decompress(buf),np.uint8)
                assert len(data)==policy.WIDTH**2
                elements = int(np.count_nonzero(data<255))
            delivered[frame,stamp] = dict(data=data,fraction=fraction,source=source,
                                           sha256=sha,car=car,heading=heading)
            while len(delivered)>64:
                delivered.popitem(last=False)
        online.append(out/'requests_received.jsonl',dict(frame=frame,stamp=stamp,bytes=len(payload),
            sha256=sha,received_ns=time.monotonic_ns(),valid=valid,kind=kind,source=source,
            source_id=seq,elements=elements,unknown_fraction=fraction))
        return reply

    def lookup(beacon, now):
        if beacon is None:
            return None
        item = delivered.get((beacon[3],beacon[2]))
        # Conservative cross-clock age, as for the formation messages.
        if item and -.005<=now-item['source']<=1.2-.005:
            return item
        return None
    ReusingCloudReceiver.ingest = observe
    EscortExchange._ground_message = encode
    EscortExchange._receive_air = decode
    return lookup


def install_flight(strategy, lookup):
    init = EscortFlight.__init__

    def configure(self, *args, **kwargs):
        init(self,*args,**kwargs)
        route = self.route.command
        def navigate(position, preferred, points, now, key=None, anchor=None):
            item = None
            if not self.returning and self.launch_reference is None:
                with self.exchange.lock:
                    beacon = self.exchange.beacon
                stamp = self.exchange.channel.air_timestamp(round(now*1e9))
                req = lookup(beacon,stamp)
                if req and np.linalg.norm(req['car'][:2]-anchor[:2])<.25:
                    item = strategy.flight_target(req,position,anchor)
            if item:
                target,detail = item
                detail['offset_m'] = float(np.linalg.norm(target-preferred[:2]))
                preferred = preferred.copy()
                preferred[:2] = target
                key = (*key,'waypoint')
            result,diagnostic = route(position,preferred,points,now,key=key,anchor=anchor)
            if item:
                diagnostic['path_voi'] = detail
            return result,diagnostic
        self.route.command = navigate
    EscortFlight.__init__ = configure


def install(online, cls, out, arm):
    strategy = policy.Map() if arm=='voi' else policy.Communication()
    lookup = install_guide(arm,online,out)
    if arm=='voi':
        install_flight(strategy,lookup)
    base = AirborneAssistance.select
    encode = online.encode_aerial_observation
    register = cls.register
    receive = online.receive_observation
    local = threading.local()

    def choose(self, own, scan_ns, now, frame, pose, beacon):
        if arm=='voi':
            strategy.commit(self.sent)
        ids,meta,state = base(self,own,scan_ns,now,frame,pose,beacon)
        meta['selector'] = arm
        if not len(ids):
            return ids,meta,state
        start = time.perf_counter()
        selection = policy.select(strategy,own,ids,pose,lookup(beacon,now),frame,meta)
        meta.update(select_ms=1000*(time.perf_counter()-start),payload_points=len(selection))
        if not len(selection):
            meta.update(reason='no_informative_cells',useful=False)
            return selection,meta,None
        own['nav_count'] = meta['nav_points']
        return selection,meta,state

    def pack(own, ids, *args, **kwargs):
        # Explicit count inside the compressed packet, included in the wire audit.
        own['reg']['nav_count'] = np.array([own['nav_count']],'<u4')
        return encode(own,ids,*args,**kwargs)

    def fit(self, g, u, *args, **kwargs):
        # This is the actual decoded packet passed by ground_registration.
        n, = u['reg']['nav_count']
        assert 0<int(n)<=len(u['body'])<=policy.CAP
        local.count = int(n)
        return register(self,g,u,*args,**kwargs)

    def consume(perception,ground,wire,identity,stamp,cfg,*,relative_translation):
        local.count = None
        result = receive(perception,ground,wire,identity,stamp,cfg,relative_translation=relative_translation)
        n = local.count
        assert n is not None
        reg = result['registration']
        reg.update(nav_points=n,registration_only=len(result['probability'])-n)
        if reg['accepted']:
            for k in ('placed','probability','fusion_context'):
                if result.get(k) is not None:
                    result[k] = result[k][:n]
            if arm=='where2comm':
                t = time.perf_counter()
                result['probability'],reg['attention'] = strategy.fuse(ground,result['placed'],result['probability'])
                result['timing']['attention_ms'] = 1000*(time.perf_counter()-t)
        return result

    AirborneAssistance.select = choose
    online.encode_aerial_observation = pack
    cls.register = fit
    online.receive_observation = consume
