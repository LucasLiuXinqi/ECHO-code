"""Optional full-profile sources; native MJPEG and encoder wire payloads."""
from __future__ import annotations
import json
import os
from pathlib import Path
import select
import socket
import struct
import subprocess
import time
import sys
from capture_core import Packet, capture_type


def read_exact(fd,size,stop):
    result=bytearray()
    while len(result)<size and not stop.is_set():
        if not select.select([fd],[],[],.2)[0]: continue
        chunk=os.read(fd,size-len(result))
        if not chunk: raise EOFError("source closed mid-frame")
        result.extend(chunk)
    if len(result)!=size: return None
    return bytes(result)


def unpack_umi_header(header):
    if len(header)!=52 or header[:8]!=b"ECHOUVC1": raise ValueError("invalid UMI helper header")
    source_ns,receive_ns,sequence,flags,width,height,size,numerator,denominator=struct.unpack("<QQIIIIIII",header[8:])
    if not 0<size<=32<<20 or width<=0 or height<=0 or numerator<=0 or denominator<=0:
        raise ValueError("invalid UMI frame size/mode")
    if flags & 0x40: raise ValueError("V4L2 flagged corrupt frame")
    return dict(source_ns=source_ns,receive_ns=receive_ns,sequence=sequence,flags=flags,
        width=width,height=height,size=size,numerator=numerator,denominator=denominator)


def umi_source(device,helper,stop,width=2560,height=800,fps=25,topic="/echo/umi/packed"):
    Sample,schema=capture_type()
    process=subprocess.Popen([str(Path(helper).resolve()),str(device),str(width),str(height),str(fps)],stdout=subprocess.PIPE)
    try:
        while not stop.is_set():
            header=read_exact(process.stdout.fileno(),52,stop)
            if header is None: break
            info=unpack_umi_header(header)
            payload=read_exact(process.stdout.fileno(),info["size"],stop)
            if payload is None: break
            if not payload.startswith(b"\xff\xd8") or not payload.endswith(b"\xff\xd9"):
                raise ValueError("UMI payload is not a complete JPEG")
            clock="v4l2_monotonic" if info["flags"] & 0xe000==0x2000 else "v4l2_timestamp_unverified"
            metadata=json.dumps(dict(codec="mjpeg",packed=True,split_axis="horizontal",device=str(device),
                width=info["width"],height=info["height"],timestamp_flags=info["flags"],
                timestamp_semantics="V4L2 buffer timestamp; exposure alignment unvalidated",
                helper_dequeue_ns=str(info["receive_ns"]),fps_numerator=info["numerator"],fps_denominator=info["denominator"]))
            message=Sample(stream_id=topic,source_timestamp_ns=info["source_ns"],
                source_sequence=info["sequence"],source_clock=clock,payload=payload,metadata_json=metadata)
            yield Packet(topic,message.SerializeToString(),info["source_ns"],info["sequence"],
                "echo.capture.CapturedSample",schema,clock_domain=clock,metadata_json=metadata)
    finally:
        process.terminate()
        try: process.wait(timeout=2)
        except subprocess.TimeoutExpired: process.kill(); process.wait()
        process.stdout.close()


def encoder_source(name,host,port,stop):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from echo.encoder_stream import decode_frame
    Sample,schema=capture_type(); topic=f"/echo/encoders/{name}"
    with socket.create_connection((host,port),timeout=5) as sock:
        sock.setblocking(False)
        while not stop.is_set():
            header=read_exact(sock.fileno(),8,stop)
            if header is None: break
            if header[:4]!=b"UMI3": raise ValueError("invalid encoder frame magic")
            size=struct.unpack("<I",header[4:])[0]
            if not 0<size<=65536: raise ValueError("invalid encoder frame size")
            payload=read_exact(sock.fileno(),size,stop)
            if payload is None: break
            original=header+payload; sample=decode_frame(original)
            metadata=json.dumps(dict(encoder_id=sample.encoder_id,raw_counts=sample.raw_counts,
                status=sample.status,read_ok=sample.read_ok,source_timestamp_us=str(sample.timestamp_us)))
            ns=sample.timestamp_us*1000
            message=Sample(stream_id=topic,source_timestamp_ns=ns,source_sequence=sample.sequence,
                source_clock="encoder_board_monotonic_unmapped",payload=original,metadata_json=metadata)
            yield Packet(topic,message.SerializeToString(),ns,sample.sequence,"echo.capture.CapturedSample",schema,
                clock_domain="encoder_board_monotonic_unmapped",metadata_json=metadata)


def glove_encoder_source(host,port,joints_by_bus,stop):
    """All glove encoders from one board daemon connection (`enc_daemon --buses ...`).

    The daemon numbers each bus's frames separately (encoder_id = bus), so every joint
    gets its own topic `/echo/encoders/<joint>` with a gap-free sequence. A bus that is
    not in `joints_by_bus` is a configuration error, not something to drop silently.
    """
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from echo.encoder_stream import decode_frame
    Sample,schema=capture_type(); clock="encoder_board_monotonic_unmapped"
    with socket.create_connection((host,port),timeout=5) as sock:
        sock.setblocking(False)
        while not stop.is_set():
            header=read_exact(sock.fileno(),8,stop)
            if header is None: break
            if header[:4]!=b"UMI3": raise ValueError("invalid encoder frame magic")
            size=struct.unpack("<I",header[4:])[0]
            if not 0<size<=65536: raise ValueError("invalid encoder frame size")
            payload=read_exact(sock.fileno(),size,stop)
            if payload is None: break
            original=header+payload; sample=decode_frame(original)
            joint=joints_by_bus.get(sample.encoder_id)
            if joint is None: raise ValueError(f"encoder daemon sent bus {sample.encoder_id}, not in the glove mapping")
            topic=f"/echo/encoders/{joint}"
            metadata=json.dumps(dict(encoder_id=sample.encoder_id,joint=joint,raw_counts=sample.raw_counts,
                status=sample.status,read_ok=sample.read_ok,source_timestamp_us=str(sample.timestamp_us)))
            ns=sample.timestamp_us*1000
            message=Sample(stream_id=topic,source_timestamp_ns=ns,source_sequence=sample.sequence,
                source_clock=clock,payload=original,metadata_json=metadata)
            yield Packet(topic,message.SerializeToString(),ns,sample.sequence,"echo.capture.CapturedSample",schema,
                clock_domain=clock,metadata_json=metadata)


def imu_daemon_source(host,port,stop,topic="/echo/imu/0/raw"):
    """ECHO's own LSM6DSV daemon (firmware/imu_daemon): one packet per sample.

    The packet payload is the original wire frame (plus its flags frame when one
    followed). `source_ns` is the chip tick counter at its nominal 46080 Hz, which
    is strictly increasing; the real board-time mapping is fitted offline from the
    read times kept in `metadata_json` (imu_clock.py). Info and counter frames
    are archived on the sibling `/info` topic.
    """
    from imu_stream import ImuDecoder, TICK_NS
    Sample,schema=capture_type(); info_topic=topic.rsplit("/",1)[0]+"/info"
    decoder=ImuDecoder(); base=0; last_ticks=None; info_sequence=0
    def emit(sample):
        nonlocal base,last_ticks
        if last_ticks is not None and sample.chip_ticks<last_ticks: base+=1<<32
        last_ticks=sample.chip_ticks; ticks=sample.chip_ticks+base; ns=int(round(ticks*TICK_NS))
        metadata=json.dumps(dict(chip_ticks=sample.chip_ticks,chip_ticks_unwrapped=ticks,read_us=str(sample.read_us),
            word_index=sample.word_index,words_in_read=sample.words_in_read,flags=sample.flags,tag_cnt=sample.tag_cnt,
            provisional_board_us=str(sample.timestamp_us),temp_raw=sample.temp_raw))
        message=Sample(stream_id=topic,source_timestamp_ns=ns,source_sequence=sample.sequence,
            source_clock="lsm6dsv_chip_ticks_nominal_46080hz",payload=sample.raw,metadata_json=metadata)
        return Packet(topic,message.SerializeToString(),ns,sample.sequence,"echo.capture.CapturedSample",schema,
            clock_domain="lsm6dsv_chip_ticks_nominal_46080hz",metadata_json=metadata)
    def emit_event(kind,frame,fields):
        nonlocal info_sequence
        ns=int(fields.get(4,0))*1000; info_sequence+=1
        metadata=json.dumps(dict(message_type=kind,fields={str(k):v for k,v in fields.items()}))
        message=Sample(stream_id=info_topic,source_timestamp_ns=ns,source_sequence=info_sequence,
            source_clock="board_monotonic",payload=frame,metadata_json=metadata)
        return Packet(info_topic,message.SerializeToString(),ns,info_sequence,"echo.capture.CapturedSample",schema,
            clock_domain="board_monotonic",metadata_json=metadata)
    with socket.create_connection((host,port),timeout=5) as sock:
        sock.setblocking(False)
        while not stop.is_set():
            if not select.select([sock],[],[],.2)[0]: continue
            chunk=sock.recv(65536)
            if not chunk: break
            samples=decoder.feed(chunk)
            for kind,frame,fields in decoder.take_events(): yield emit_event(kind,frame,fields)
            for sample in samples: yield emit(sample)
        for sample in decoder.flush(): yield emit(sample)
