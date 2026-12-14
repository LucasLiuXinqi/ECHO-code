#!/usr/bin/env python3
"""Record one raw episode with bounded queues, receipts and integrity accounting.

Live default: native stereo + raw IMU. No video decoding or robot motion.
"""
from __future__ import annotations
import argparse
from collections import Counter, deque
import json
import math
from pathlib import Path
import shutil
import signal
import socket
import statistics
import struct
import threading
import time
import uuid
from capture_core import ByteQueue, Packet, RawWriter
from artifact_io import digest, json_write

PROFILE_DEFAULTS={"slam":(1800,5.),"calibration":(180,5.),"imu_static":(28800,.25),"full":(1800,None),"glove_view":(1200,10.),"robot_view":(900,10.),"teleop_view":(1500,20.),"umi_view":(1800,10.),"glove_demo":(1800,15.)}
#: glove_view: the two learning fisheyes and the five glove encoders, nothing from the board's
#: camera stream.
#: robot_view: the same fisheyes on the robot hand, nothing else; the hand program logs the servos itself
#:.
#: teleop_view: both fisheye pairs at once, the robot hand's and the glove's; hand teleop logs the servos and the
#: glove encoders.
#: umi_view: one fisheye pair alone, recorded beside a board episode (slam_record.sh --umi on the workstation); the same
#: capture as robot_view, named for what it is; the two episodes share the host's CLOCK_MONOTONIC.
#: glove_demo: glove demonstrations for training: the board's stereo and the IMU daemon (for SLAM,
#: as `slam`), the glove's fisheye pair and the five glove encoders (as glove_view), in one episode on one host clock.
#: Board cameras and IMU stay strict (SLAM needs every frame); the fisheye and encoders are lenient (a gap is counted
#: and logged; the episode builder drops only the demos it touches).
TELEOP_VIEW_TOPICS={"robot":"/echo/umi/robot/packed","glove":"/echo/umi/glove/packed"}
GLOVE_VIEW_TOPIC="/echo/umi/packed"

def retained_topic(profile,topic):
    return profile!="imu_static" or (not topic.startswith("/ego/camera/") and topic!="/ego/imu/0/quat")

REQUIRED=("/ego/camera/0","/ego/camera/1","/ego/imu/0/raw")
#: ECHO's own IMU daemon (firmware/imu_daemon). When it is the IMU source the vendor
#: IMU topics are still recorded but must never be used as the IMU.
DAEMON_IMU="/echo/imu/0/raw"
VENDOR_IMU_TOPICS=("/ego/imu/0/raw","/ego/imu/0/quat")
#: Default endpoint: the board's daemon port 9002, adb-forwarded by the launcher.
DEFAULT_IMU_DAEMON="127.0.0.1:15002"
FRAME_INTERVAL_SAMPLES=30


def frame_interval(st,interval,event,topic):
    """Count exposures missing from source PTS; sequence counters do not reveal them."""
    st["max_frame_interval_ns"]=max(st["max_frame_interval_ns"],interval)
    if st["nominal_frame_interval_ns"] is None:
        st["pending_intervals"].append(interval)
        if len(st["pending_intervals"])<FRAME_INTERVAL_SAMPLES: return
        st["nominal_frame_interval_ns"]=int(statistics.median(st["pending_intervals"]))
        intervals,st["pending_intervals"]=st["pending_intervals"],[]
    else: intervals=[interval]
    for value in intervals:
        periods=round(value/st["nominal_frame_interval_ns"])
        if periods>1:
            st["frame_gap_events"]+=1; st["missing_frames_by_pts"]+=periods-1
            event("frame_gap",topic=topic,interval_ns=str(value),missing_frames=periods-1)


class PreviewTap:
    """Lossy local copy of camera packets for a live preview; never blocks acquisition.

    The board drops camera packets when a second client connects, so a preview must
    not open its own board connection during a recording. Frames on 127.0.0.1:
    <u32 header length><u32 data length><JSON topic/pts_ns><H.265 access unit>.
    """
    def __init__(self,port,capacity=90):
        self.server=socket.create_server(("127.0.0.1",port)); self.server.settimeout(.5)
        self.packets=deque(maxlen=capacity); self.ready=threading.Condition(); self.closed=False
        self.offered=0; self.dropped=0; self.sent=0; self.clients=0; self.connected=False
        self.thread=threading.Thread(target=self.serve,name="preview-tap",daemon=True); self.thread.start()

    def offer(self,packet):
        if not self.connected: return  # buffer only for an attached viewer
        with self.ready:
            self.offered+=1
            if len(self.packets)==self.packets.maxlen: self.dropped+=1
            self.packets.append(packet); self.ready.notify()

    def frame(self,packet):
        data,pts=packet.payload,packet.source_ns
        if packet.schema_name=="foxglove.CompressedVideo":
            from mcap_protobuf import payload_type
            video=payload_type(packet.schema_name,packet.schema).FromString(packet.payload)
            data,pts=video.data,video.timestamp.ToNanoseconds()
        header=json.dumps(dict(topic=packet.topic,pts_ns=pts)).encode()
        return struct.pack("<II",len(header),len(data))+header+data

    def serve(self):
        while not self.closed:
            try: conn,_=self.server.accept()
            except socket.timeout: continue
            except OSError: return
            self.clients+=1; conn.settimeout(2)
            with self.ready: self.packets.clear(); self.connected=True
            try:
                while not self.closed:
                    with self.ready:
                        while not self.packets and not self.closed: self.ready.wait(.5)
                        if self.closed: break
                        packet=self.packets.popleft()
                    conn.sendall(self.frame(packet)); self.sent+=1
            except OSError: pass
            finally:
                self.connected=False; conn.close()

    def close(self):
        with self.ready: self.closed=True; self.ready.notify_all()
        self.server.close(); self.thread.join(timeout=3)

    def summary(self): return dict(offered=self.offered,sent=self.sent,dropped=self.dropped,clients=self.clients)


def board_source(host,port,stop):
    from visio_schema.display import read_tcp_resolved
    for message,channel in read_tcp_resolved(host,port,stop):
        # Copy routing descriptors: the SDK may update them after announcements.
        yield Packet(channel.topic,bytes(message.payload),message.timestamp.ToNanoseconds(),message.seq,
            channel.schema_name,bytes(channel.schema),channel.encoding or "protobuf",channel.schema_encoding or "protobuf")


def replay_source(path,stop,speed=1.):
    from mcap.reader import make_reader
    origin=None; began=time.monotonic()
    with Path(path).open("rb") as f:
        for schema,channel,message in make_reader(f,validate_crcs=True).iter_messages(log_time_order=False):
            if channel.topic.startswith("/echo/"): continue
            if schema is None: raise ValueError("replay source has no schema")
            if channel.topic in REQUIRED:
                if origin is None: origin=message.log_time
                target=began+max(0,message.log_time-origin)*1e-9/speed
                if stop.wait(max(0,target-time.monotonic())): break
            if stop.is_set(): break
            yield Packet(channel.topic,message.data,message.log_time,message.sequence,schema.name,schema.data,
                channel.message_encoding,schema.encoding,clock_domain="replayed_source_unmapped")


def record(output,seconds,source_factory,*,budget_bytes_s=5_000_000,queue_bytes=256<<20,
           rotate_bytes=1<<30,reserve_bytes=10<<30,simulation=False,required=REQUIRED,extra_sources=None,profile="slam",session_metadata=None,stop_file=None,preview_port=None,imu_daemon=None,
           primary_name="board",lenient_topics=()):
    """`lenient_topics`: required topics whose sequence gaps and unhealthy encoder samples are
    counted and logged instead of ending the episode (glove_view: an audit, not a dataset)."""
    if not math.isfinite(seconds) or seconds<=0: raise ValueError("duration must be finite and positive")
    if not math.isfinite(budget_bytes_s) or budget_bytes_s<=0: raise ValueError("budget must be positive")
    if profile not in PROFILE_DEFAULTS: raise ValueError("unknown profile")
    if queue_bytes<=0 or rotate_bytes<=0 or reserve_bytes<0: raise ValueError("invalid queue/rotation/reserve")
    if profile=="imu_static": required=(DAEMON_IMU,) if imu_daemon else ("/ego/imu/0/raw",)
    if imu_daemon and DAEMON_IMU not in required: raise ValueError("IMU daemon configured but its stream is not required")
    output=Path(output).resolve()
    if output.exists(): raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    available=shutil.disk_usage(output.parent).free
    admission=math.ceil(1.25*budget_bytes_s*seconds)+reserve_bytes
    if available<admission: raise OSError(f"insufficient free space: {available} bytes; require {admission}")
    output.mkdir(); (output/"raw").mkdir()
    marker=output/"INCOMPLETE"; marker.write_text("capture/finalization incomplete\n")
    episode_id=uuid.uuid4().hex; stop=threading.Event(); live=threading.Event(); live_lock=threading.Lock(); queue=ByteQueue(queue_bytes)
    errors=[]; signals=[]; ended={}; stats={}; events_lock=threading.Lock(); received=Counter(); observed=Counter(); filtered=Counter(); segments=Counter()
    start=time.monotonic(); started_ns=time.monotonic_ns(); writer=RawWriter(output/"raw",primary_name,episode_id,rotate_bytes)
    factories={primary_name:source_factory}; queues={primary_name:queue}; writers={primary_name:writer}
    for name,factory,capacity in extra_sources or []:
        if name in factories or Path(name).name!=name: raise ValueError("invalid/duplicate source name")
        factories[name]=factory; queues[name]=ByteQueue(capacity)
        writers[name]=RawWriter(output/"raw",name,episode_id,rotate_bytes)
    tap=PreviewTap(preview_port) if preview_port else None
    events_file=(output/"events.jsonl").open("w",buffering=1)
    def event(kind,**fields):
        with events_lock:
            events_file.write(json.dumps(dict(kind=kind,host_receive_ns=str(time.monotonic_ns()),**fields))+"\n")
    def fault(reason):
        errors.append(reason); event("capture_fault",reason=reason); stop.set()
    manifest=dict(schema_version=1,episode_id=episode_id,profile=profile,session_metadata=session_metadata or {},imu_units_status="unverified",status="recording",
        source_kind="replay" if simulation else "live",requested_s=seconds,started_ns=started_ns,
        alignment_reference="host_monotonic",host=socket.gethostname(),clock_mappings=[],
        budget_bytes_s=budget_bytes_s,reserve_bytes=reserve_bytes,queue_capacity_bytes=queue_bytes,
        required_streams=list(required),compression="native video, MCAP NONE",preview=False,
        camera_mapping={"left":"/ego/camera/1","right":"/ego/camera/0"},
        imu_source="echo_imu_daemon" if imu_daemon else "vendor",imu_stream=DAEMON_IMU if imu_daemon else "/ego/imu/0/raw",
        ignored_streams=list(VENDOR_IMU_TOPICS) if imu_daemon else [],imu_daemon=imu_daemon,lenient_topics=list(lenient_topics))
    if profile in ("glove_view","robot_view","umi_view"):
        manifest.update(camera_mapping={"view0":GLOVE_VIEW_TOPIC+" left half","view1":GLOVE_VIEW_TOPIC+" right half"},
            imu_source="none",imu_stream=None)
    if profile=="glove_demo":
        manifest["camera_mapping"].update(view0=GLOVE_VIEW_TOPIC+" left half",view1=GLOVE_VIEW_TOPIC+" right half")
    if profile=="teleop_view":
        manifest.update(camera_mapping={f"{side}_view{k}":f"{topic} {half} half" for side,topic in TELEOP_VIEW_TOPICS.items()
            for k,half in ((0,"left"),(1,"right"))},imu_source="none",imu_stream=None)
    manifest["source_queues"]={name:q.capacity for name,q in queues.items()}
    manifest["imu_max_gap_ns"]=20_000_000
    manifest["recorder_source_hashes"]={name:digest(Path(__file__).parent/name)
        for name in ("record_episode.py","capture_core.py","capture_sources.py","capture.proto","artifact_io.py","mcap_protobuf.py","capture_control.py")}
    json_write(output/"episode.json",manifest); event("episode_start",episode_id=episode_id)

    def acquire(name):
        try:
            for packet in factories[name](stop):
                if stop.is_set(): break
                observed[packet.topic]+=1
                if not retained_topic(profile,packet.topic):
                    filtered[packet.topic]+=1
                    continue
                receive_ns=time.monotonic_ns(); seq=received[packet.topic]; received[packet.topic]+=1
                st=stats.setdefault(packet.topic,dict(count=0,payload_bytes=0,first_ns=packet.source_ns,last_ns=None,
                    previous_sequence=None,missing_sequences=0,regressions=0,duplicate_sequences=0,last_receive_ns=receive_ns,
                    imu_samples=0,imu_max_gap_ns=0,last_imu_sample_ns=None,nominal_frame_interval_ns=None,
                    pending_intervals=[],missing_frames_by_pts=0,frame_gap_events=0,max_frame_interval_ns=0))
                if packet.topic in required:
                    if st["last_ns"] is not None and packet.source_ns is not None and packet.source_ns<=st["last_ns"]:
                        st["regressions"]+=1; segments[packet.topic]+=1
                        fault(f"source timestamp regression on {packet.topic}")
                    previous=st["previous_sequence"]
                    if previous is not None and packet.source_sequence is not None:
                        delta=(packet.source_sequence-previous)%(1<<32)
                        if delta==0: st["duplicate_sequences"]+=1; fault(f"duplicate sequence on {packet.topic}")
                        elif delta>=1<<31: fault(f"sequence reset on {packet.topic}")
                        elif delta>1:
                            st["missing_sequences"]+=delta-1
                            if packet.topic in lenient_topics: event("sequence_gap",topic=packet.topic,missing=delta-1)
                            else: fault(f"sequence gap on {packet.topic}: {delta-1}")
                if packet.topic.startswith("/ego/camera/") and packet.source_ns is not None and st["last_ns"] is not None:
                    frame_interval(st,packet.source_ns-st["last_ns"],event,packet.topic)
                if packet.topic=="/ego/imu/0/raw":
                    from mcap_protobuf import payload_type
                    batch=payload_type(packet.schema_name,packet.schema).FromString(packet.payload)
                    base=batch.first_sample_time.ToNanoseconds()
                    for sample in batch.samples:
                        vectors=(sample.angular_velocity,sample.linear_acceleration)
                        if not all(math.isfinite(value) for vector in vectors for value in (vector.x,vector.y,vector.z)):
                            fault("nonfinite raw IMU sample")
                        ns=base+sample.t_offset_ns
                        if st["last_imu_sample_ns"] is not None:
                            gap=ns-st["last_imu_sample_ns"]
                            st["imu_max_gap_ns"]=max(st["imu_max_gap_ns"],gap)
                            if not 0<gap<=20_000_000: fault(f"IMU sample gap/regression: {gap} ns")
                        st["last_imu_sample_ns"]=ns; st["imu_samples"]+=1
                if packet.topic==DAEMON_IMU:
                    meta=json.loads(packet.metadata_json); flags=meta["flags"]
                    if flags&0x01: fault("IMU daemon FIFO overrun")
                    if flags&0x06: fault(f"IMU daemon incomplete sample (flags {flags:#x})")
                    if flags&0x18: event("imu_daemon_degraded",flags=flags,sequence=packet.source_sequence)
                    if st["last_imu_sample_ns"] is not None:
                        gap=packet.source_ns-st["last_imu_sample_ns"]
                        st["imu_max_gap_ns"]=max(st["imu_max_gap_ns"],gap)
                        if not 0<gap<=20_000_000: fault(f"IMU daemon sample gap/regression: {gap} ns")
                    st["last_imu_sample_ns"]=packet.source_ns; st["imu_samples"]+=1
                if packet.topic.startswith("/echo/encoders/"):
                    encoder=json.loads(packet.metadata_json)
                    healthy=encoder["read_ok"] and encoder["raw_counts"]<=4095 and encoder["status"]&0x20 and not encoder["status"]&0x18
                    if not healthy:
                        if packet.topic in lenient_topics:
                            st["unhealthy_samples"]=st.get("unhealthy_samples",0)+1
                            if st["unhealthy_samples"] in (1,10,100,1000):
                                event("encoder_unhealthy",topic=packet.topic,count=st["unhealthy_samples"],status=encoder["status"])
                        else: fault(f"encoder read/magnet failure: {packet.topic}")
                st.update(count=st["count"]+1,payload_bytes=st["payload_bytes"]+len(packet.payload),
                    last_ns=packet.source_ns,previous_sequence=packet.source_sequence,last_receive_ns=receive_ns)
                # Operator cue (launch_recording.py prints it): every required stream has delivered data.
                if not live.is_set() and all(topic in stats for topic in required):
                    with live_lock:
                        if not live.is_set(): live.set(); event("streams_live",elapsed_s=time.monotonic()-start)
                queues[name].put((packet,seq,receive_ns,segments[packet.topic]),packet.size)
                if tap is not None and packet.topic.startswith("/ego/camera/"): tap.offer(packet)
            if not stop.is_set():
                if simulation: ended["reason"]="replay_eof"; event("replay_eof"); stop.set()
                else: fault(f"live source ended before requested stop: {name}")
        except BaseException as exc: fault(f"acquisition {name}: {type(exc).__name__}: {exc}")
        finally: queues[name].close()

    def write(name):
        try:
            while True:
                item=queues[name].get()
                if item is None: break
                writers[name].write(*item)
        except BaseException as exc: fault(f"writer {name}: {type(exc).__name__}: {exc}")
        finally:
            try: writers[name].close()
            except BaseException as exc: fault(f"finalization: {exc}")

    readers=[threading.Thread(target=acquire,args=(name,),name=name+"-acquisition",daemon=True) for name in factories]
    sinks=[threading.Thread(target=write,args=(name,),name=name+"-writer",daemon=True) for name in factories]
    previous_handlers={}
    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGINT,signal.SIGTERM):
            def interrupted(signum,frame):
                # No locks or I/O here: the main thread may hold events_lock. Logged after the loop.
                signals.append(signum); stop.set()
            previous_handlers[sig]=signal.signal(sig,interrupted)
    rates=[]; last_bytes=0; last_tick=start; warned=set()
    for worker in sinks+readers: worker.start()
    try:
        while not stop.wait(.2):
            now=time.monotonic()
            if now-start>=seconds: ended["reason"]="duration_reached"; event("duration_reached"); stop.set(); break
            if stop_file is not None and Path(stop_file).exists():
                ended["reason"]="operator_stop"; event("operator_stop",stop_file=str(stop_file),elapsed_s=now-start)
                stop.set(); break
            if shutil.disk_usage(output).free<reserve_bytes: fault("storage reserve reached"); break
            for name,q in queues.items():
                if q.bytes>=.75*q.capacity and name not in warned:
                    event("queue_warning",source=name,queued_bytes=q.bytes); warned.add(name)
            if now-start>5:
                for topic in required:
                    st=stats.get(topic)
                    allowed=5 if "imu" in topic else 3
                    if st is None or (time.monotonic_ns()-st["last_receive_ns"])*1e-9>allowed:
                        fault(f"required stream stalled: {topic}"); break
            if now-last_tick>=1:
                total=sum(w.bytes_written for w in writers.values()); rate=(total-last_bytes)/(now-last_tick); rates.append(rate)
                event("health",observed_messages=sum(observed.values()),retained_messages=sum(received.values()),filtered_messages=sum(filtered.values()),written_messages=sum(w.written for w in writers.values()),write_bytes_s=rate,queued_bytes={name:q.bytes for name,q in queues.items()},free_bytes=shutil.disk_usage(output).free)
                last_bytes=total; last_tick=now
    finally:
        stop.set()
        for worker in readers: worker.join(timeout=10)
        for q in queues.values(): q.close()
        for worker in sinks: worker.join(timeout=30)
        for sig,handler in previous_handlers.items(): signal.signal(sig,handler)
        if tap is not None: tap.close()
    for signum in signals: fault(f"interrupted by signal {signum}")
    if any(worker.is_alive() for worker in readers+sinks):
        # Never hash or publish files while a worker might still be writing.
        event("capture_fault",reason="worker failed to stop; INCOMPLETE retained")
        events_file.close()
        raise RuntimeError("capture worker failed to stop")
    for topic in required:
        if not received[topic]: errors.append(f"missing required stream: {topic}")
    written=sum(w.written for w in writers.values())
    if written!=sum(received.values()): errors.append("acquired/written counts differ")
    complete=not errors
    event("episode_stop",complete=complete); events_file.close()
    inventory=[]
    for info in [info for w in writers.values() for info in w.files]:
        info["sha256"]=digest(output/info["path"]); inventory.append(info)
    (output/"checksums.sha256").write_text("".join(f"{f['sha256']}  {f['path']}\n" for f in inventory))
    from statistics import mean
    for st in stats.values():
        pending=st.pop("pending_intervals")
        if pending:  # Too few frames for the running estimate: judge them against their own median.
            st["nominal_frame_interval_ns"]=int(statistics.median(pending))
            for value in pending:
                periods=round(value/st["nominal_frame_interval_ns"])
                if periods>1: st["frame_gap_events"]+=1; st["missing_frames_by_pts"]+=periods-1
    ordered=sorted(rates)
    report=dict(streams=stats,observed_messages=sum(observed.values()),observed_by_topic=dict(observed),
        intentionally_filtered_messages=sum(filtered.values()),filtered_by_topic=dict(filtered),acquired_messages=sum(received.values()),written_messages=written,
        peak_queue_bytes=max(q.peak for q in queues.values()),source_peak_queue_bytes={name:q.peak for name,q in queues.items()},write_rate_mean_bytes_s=mean(rates) if rates else 0,
        write_rate_p99_bytes_s=ordered[min(len(ordered)-1,math.ceil(.99*len(ordered))-1)] if ordered else 0,
        total_file_bytes=sum(w.completed_bytes for w in writers.values()),errors=errors,
        preview_tap=tap.summary() if tap is not None else None)
    json_write(output/"stream_summary.json",report)
    manifest.update(status="complete" if complete else "incomplete",elapsed_s=time.monotonic()-start,
        ended_ns=time.monotonic_ns(),files=inventory,errors=errors,accepted_for_dataset=False,
        stop_reason="fault" if errors else ended.get("reason","unknown"))
    json_write(output/"episode.json",manifest)
    if complete: marker.unlink()
    return manifest,report


def glove_joints_by_bus(mapping_path):
    """{bus: joint} from glove_encoder_endpoints.yaml (calibration stage 1)."""
    import yaml
    encoders=yaml.safe_load(Path(mapping_path).read_text())["encoders"]
    result={int(record["bus"]):name for name,record in encoders.items()}
    if len(result)!=len(encoders): raise ValueError("two glove joints share a bus in the mapping")
    return result


def record_glove_view(a,p):
    """glove_view, robot_view or umi_view (the fisheyes alone) or teleop_view (both fisheye pairs)."""
    if a.replay: p.error(f"{a.profile} requires live sources")
    if not a.umi_device or not a.umi_device.exists() or not a.umi_helper.is_file():
        p.error(f"{a.profile} requires a connected fisheye device (--umi-device) and the compiled helper")
    from capture_sources import umi_source, glove_encoder_source
    metadata=json.loads(a.session_metadata.read_text()) if a.session_metadata else {}
    required,extra=[GLOVE_VIEW_TOPIC],[]
    primary=lambda stop:umi_source(a.umi_device,a.umi_helper,stop)
    if a.profile=="teleop_view":
        if not a.glove_umi_device or not a.glove_umi_device.exists():
            p.error("teleop_view requires the glove's fisheye device (--glove-umi-device)")
        if a.glove_umi_device.resolve()==a.umi_device.resolve(): p.error("the robot and glove fisheyes are the same device")
        required=list(TELEOP_VIEW_TOPICS.values())
        primary=lambda stop:umi_source(a.umi_device,a.umi_helper,stop,topic=TELEOP_VIEW_TOPICS["robot"])
        extra=[("umi_glove",lambda stop:umi_source(a.glove_umi_device,a.umi_helper,stop,topic=TELEOP_VIEW_TOPICS["glove"]),512<<20)]
        metadata.setdefault("fisheye_devices",{"robot":str(a.umi_device),"glove":str(a.glove_umi_device)})
    if a.profile=="glove_view":
        if not a.glove_daemon or not a.glove_mapping: p.error("glove_view requires --glove-daemon and --glove-mapping")
        try: host,port=a.glove_daemon.rsplit(":",1); port=int(port)
        except ValueError: p.error("glove-daemon syntax is HOST:PORT")
        joints=glove_joints_by_bus(a.glove_mapping)
        required+=["/echo/encoders/"+j for j in joints.values()]
        extra=[("glove",lambda stop:glove_encoder_source(host,port,joints,stop),64<<20)]
        metadata.setdefault("glove_joints_by_bus",{str(k):v for k,v in joints.items()})
    default_seconds,default_budget=PROFILE_DEFAULTS[a.profile]
    from capture_control import RecordingGuard
    with RecordingGuard(a.output.resolve().parent):
        manifest,report=record(a.output,a.seconds,primary,
            budget_bytes_s=(a.budget_mb_s if a.budget_mb_s is not None else default_budget)*1_000_000,
            queue_bytes=a.queue_mib<<20,rotate_bytes=a.rotate_mib<<20,required=required,extra_sources=extra,
            profile=a.profile,session_metadata=metadata,stop_file=a.stop_file,primary_name="umi",
            lenient_topics=tuple(required))
    print(json.dumps(dict(episode=manifest,summary=report),indent=2))
    return 0 if manifest["status"]=="complete" else 1


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path); p.add_argument("--seconds",type=float)
    p.add_argument("--host",default="127.0.0.1"); p.add_argument("--port",type=int,default=15001)
    p.add_argument("--budget-mb-s",type=float,help="admission rate in decimal MB/s; SLAM default 5, full requires explicit budget")
    p.add_argument("--queue-mib",type=int,default=256); p.add_argument("--rotate-mib",type=int,default=1024)
    p.add_argument("--replay",type=Path,help="software test; never qualifies live capture")
    p.add_argument("--profile",choices=list(PROFILE_DEFAULTS),default="slam")
    p.add_argument("--umi-device",type=Path)
    p.add_argument("--umi-helper",type=Path,default=Path(__file__).parent/"build/umi_capture")
    p.add_argument("--encoder",action="append",default=[],metavar="JOINT=HOST:PORT")
    p.add_argument("--glove-daemon",metavar="HOST:PORT",help="glove_view, glove_demo: board encoder daemon serving all glove buses")
    p.add_argument("--glove-mapping",type=Path,help="glove_view, glove_demo: glove_encoder_endpoints.yaml (bus to joint)")
    p.add_argument("--glove-umi-device",type=Path,help="teleop_view: the glove's fisheye device (--umi-device is the robot's)")
    p.add_argument("--imu-daemon",metavar="HOST:PORT",default=DEFAULT_IMU_DAEMON,
                   help=f"ECHO IMU daemon, the required IMU stream (default {DEFAULT_IMU_DAEMON})")
    p.add_argument("--vendor-imu",action="store_true",help="legacy: require the vendor firmware's IMU topic instead of the daemon")
    p.add_argument("--upload-target",help="optional SSH target for automatic upload after finalization")
    p.add_argument("--upload-root",default="echo_episodes")
    p.add_argument("--session-metadata",type=Path,help="JSON operator/session notes")
    p.add_argument("--stop-file",type=Path,help="finish the episode early, as complete, once this file exists")
    p.add_argument("--preview-port",type=int,help="serve a lossy camera copy on 127.0.0.1 for preview_board.py --tap")
    a=p.parse_args()
    default_seconds,default_budget=PROFILE_DEFAULTS[a.profile]
    if a.seconds is None: a.seconds=default_seconds
    extra=[]; required=list(REQUIRED); imu_daemon=None
    if a.profile in ("glove_view","robot_view","teleop_view","umi_view"):
        return record_glove_view(a,p)
    if a.vendor_imu or a.replay: a.imu_daemon=None  # replays carry whatever IMU topics they recorded
    if a.imu_daemon:
        try: host,port=a.imu_daemon.rsplit(":",1); port=int(port)
        except ValueError: p.error("imu-daemon syntax is HOST:PORT")
        from capture_sources import imu_daemon_source
        extra.append(("imu_daemon",lambda stop,h=host,q=port:imu_daemon_source(h,q,stop),64<<20))
        required=[DAEMON_IMU if t=="/ego/imu/0/raw" else t for t in required]; imu_daemon=dict(host=host,port=port)
    metadata=json.loads(a.session_metadata.read_text()) if a.session_metadata else {}
    lenient=()
    if a.profile=="glove_demo":
        if a.replay: p.error("glove_demo requires live sources")
        if not a.imu_daemon: p.error("glove_demo requires the IMU daemon (no --vendor-imu)")
        if not a.umi_device or not a.umi_device.exists() or not a.umi_helper.is_file():
            p.error("glove_demo requires a connected fisheye device (--umi-device) and the compiled helper")
        if not a.glove_daemon or not a.glove_mapping: p.error("glove_demo requires --glove-daemon and --glove-mapping")
        try: ghost,gport=a.glove_daemon.rsplit(":",1); gport=int(gport)
        except ValueError: p.error("glove-daemon syntax is HOST:PORT")
        from capture_sources import umi_source, glove_encoder_source
        joints=glove_joints_by_bus(a.glove_mapping)
        extra.append(("umi",lambda stop:umi_source(a.umi_device,a.umi_helper,stop),512<<20))
        extra.append(("glove",lambda stop:glove_encoder_source(ghost,gport,joints,stop),64<<20))
        lenient=tuple([GLOVE_VIEW_TOPIC]+["/echo/encoders/"+j for j in joints.values()])
        required+=list(lenient)
        metadata.setdefault("glove_joints_by_bus",{str(k):v for k,v in joints.items()})
        metadata.setdefault("umi_device",str(a.umi_device))
    if a.profile=="full":
        if a.replay: p.error("full profile requires live sources")
        if a.budget_mb_s is None: p.error("full profile requires --budget-mb-s from capture-bandwidth measurements")
        if not a.umi_device or not a.umi_device.exists() or not a.umi_helper.is_file():
            p.error("full profile requires a connected UMI device and compiled helper")
        if len(a.encoder)!=5: p.error("full profile requires five named encoder endpoints")
        from capture_sources import umi_source, encoder_source
        extra.append(("umi",lambda stop:umi_source(a.umi_device,a.umi_helper,stop),512<<20))
        required.append("/echo/umi/packed"); names=set()
        for specification in a.encoder:
            try:
                name,address=specification.split("=",1); host,port=address.rsplit(":",1); port=int(port)
            except ValueError: p.error("encoder syntax is JOINT=HOST:PORT")
            if not name or not name.replace("_","").isalnum() or name in names or not 0<port<65536:
                p.error("invalid/duplicate encoder endpoint")
            names.add(name); required.append("/echo/encoders/"+name)
            extra.append(("encoders_"+name,lambda stop,n=name,h=host,p=port:encoder_source(n,h,p,stop),16<<20))
    source=(lambda stop: replay_source(a.replay,stop)) if a.replay else (lambda stop: board_source(a.host,a.port,stop))
    from capture_control import RecordingGuard
    with RecordingGuard(a.output.resolve().parent):
        manifest,report=record(a.output,a.seconds,source,budget_bytes_s=(a.budget_mb_s if a.budget_mb_s is not None else default_budget)*1_000_000,
            queue_bytes=a.queue_mib<<20,rotate_bytes=a.rotate_mib<<20,simulation=bool(a.replay),
            required=required,extra_sources=extra,profile=a.profile,session_metadata=metadata,
            stop_file=a.stop_file,preview_port=a.preview_port,imu_daemon=imu_daemon,lenient_topics=lenient)
    print(json.dumps(dict(episode=manifest,summary=report),indent=2))
    if manifest["status"]=="complete" and a.upload_target:
        from transfer_episode import upload
        try: transfer=upload(a.output,a.upload_target,a.upload_root)
        except Exception as exc: transfer=dict(status="queued",error=str(exc))
        json_write(a.output/"transfer_status.json",transfer)
        print(json.dumps(transfer,indent=2))
    return 0 if manifest["status"]=="complete" else 1


if __name__=="__main__": raise SystemExit(main())
