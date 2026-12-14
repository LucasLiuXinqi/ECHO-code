"""Byte-bounded, independent acquisition/writer queues and rotating raw MCAP."""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass
import json
from pathlib import Path
import threading
import time
from functools import lru_cache


class QueueFull(RuntimeError): pass


class ByteQueue:
    def __init__(self, capacity):
        if capacity <= 0: raise ValueError("queue capacity must be positive")
        self.capacity=capacity; self.bytes=0; self.peak=0; self.closed=False
        self.items=deque(); self.condition=threading.Condition()

    def put(self, item, size):
        with self.condition:
            if self.closed: raise RuntimeError("queue closed")
            if size < 0 or self.bytes+size>self.capacity: raise QueueFull("acquisition queue byte limit exceeded")
            self.items.append((item,size)); self.bytes+=size; self.peak=max(self.peak,self.bytes)
            self.condition.notify()

    def get(self):
        with self.condition:
            while not self.items and not self.closed: self.condition.wait()
            if not self.items: return None
            item,size=self.items.popleft(); self.bytes-=size
            return item

    def close(self):
        with self.condition: self.closed=True; self.condition.notify_all()


@dataclass(frozen=True)
class Packet:
    topic: str
    payload: bytes
    source_ns: int | None
    source_sequence: int | None
    schema_name: str
    schema: bytes
    encoding: str = "protobuf"
    schema_encoding: str = "protobuf"
    clock_domain: str = "visio_envelope_unverified"
    metadata_json: str = "{}"

    @property
    def size(self): return len(self.payload)+len(self.schema)+len(self.metadata_json)+256


@lru_cache(maxsize=1)
def capture_type():
    """Build the checked-in proto's descriptor without requiring protoc on Jetson."""
    from google.protobuf import descriptor_pb2, descriptor_pool, message_factory
    file=descriptor_pb2.FileDescriptorProto(name="echo/capture.proto",package="echo.capture",syntax="proto2")
    message=file.message_type.add(name="CapturedSample")
    types=descriptor_pb2.FieldDescriptorProto
    fields=[("episode_id",types.TYPE_STRING),("stream_id",types.TYPE_STRING),
        ("recorder_sequence",types.TYPE_UINT64),("source_sequence",types.TYPE_UINT64),
        ("source_timestamp_ns",types.TYPE_INT64),("source_clock",types.TYPE_STRING),
        ("host_receive_ns",types.TYPE_INT64),("clock_segment_id",types.TYPE_STRING),
        ("payload",types.TYPE_BYTES),("metadata_json",types.TYPE_STRING)]
    for i,(name,kind) in enumerate(fields,1):
        message.field.add(name=name,number=i,type=kind,label=types.LABEL_OPTIONAL)
    pool=descriptor_pool.DescriptorPool(); pool.Add(file)
    cls=message_factory.GetMessageClass(pool.FindMessageTypeByName("echo.capture.CapturedSample"))
    schema=descriptor_pb2.FileDescriptorSet(); schema.file.add().CopyFrom(file)
    return cls,schema.SerializeToString()


class RawWriter:
    def __init__(self, root, name, episode_id, rotate_bytes=1<<30):
        from mcap.writer import Writer, CompressionType
        self.root=Path(root); self.name=name; self.episode_id=episode_id; self.rotate_bytes=rotate_bytes
        self.Writer=Writer; self.compression=CompressionType.NONE
        self.Sample,self.receipt_schema=capture_type()
        self.part=0; self.files=[]; self.completed_bytes=0; self.written=0; self.raw_counts={}
        self._open()

    def _open(self):
        self.path=self.root/f"{self.name}_{self.part:04d}.mcap"
        self.file=self.path.open("xb"); self.writer=self.Writer(self.file,compression=self.compression,
            chunk_size=1<<20,enable_crcs=True)
        self.writer.start(); self.channels={}

    def _channel(self, topic, name, schema, encoding, schema_encoding):
        key=(topic,name,schema,encoding,schema_encoding)
        if key not in self.channels:
            sid=self.writer.register_schema(name=name,encoding=schema_encoding,data=schema)
            self.channels[key]=self.writer.register_channel(topic=topic,message_encoding=encoding,schema_id=sid)
        return self.channels[key]

    def write(self, packet, recorder_sequence, receive_ns, segment):
        if self.file.tell()>=self.rotate_bytes:
            self._finish(); self.part+=1; self._open()
        channel=self._channel(packet.topic,packet.schema_name,packet.schema,packet.encoding,packet.schema_encoding)
        source=packet.source_ns if packet.source_ns is not None else receive_ns
        if source < 0: raise ValueError("MCAP timestamp cannot be negative")
        self.writer.add_message(channel_id=channel,log_time=source,publish_time=source,
            sequence=packet.source_sequence or 0,data=packet.payload)
        receipt=self.Sample(episode_id=self.episode_id,stream_id=packet.topic,
            recorder_sequence=recorder_sequence,source_clock=packet.clock_domain,
            host_receive_ns=receive_ns,clock_segment_id=str(segment),metadata_json=packet.metadata_json)
        if packet.source_ns is not None: receipt.source_timestamp_ns=packet.source_ns
        if packet.source_sequence is not None: receipt.source_sequence=packet.source_sequence
        receipt_channel=self._channel("/echo/capture/receipt","echo.capture.CapturedSample",
            self.receipt_schema,"protobuf","protobuf")
        self.writer.add_message(channel_id=receipt_channel,log_time=receive_ns,publish_time=receive_ns,
            sequence=recorder_sequence % (1<<32),data=receipt.SerializeToString())
        self.written+=1; self.raw_counts[packet.topic]=self.raw_counts.get(packet.topic,0)+1

    @property
    def bytes_written(self): return self.completed_bytes+(self.file.tell() if self.file else 0)

    def _finish(self):
        self.writer.finish(); self.file.flush()
        import os
        os.fsync(self.file.fileno())
        size=self.file.tell(); self.file.close(); self.file=None
        self.completed_bytes+=size; self.files.append(dict(path="raw/"+self.path.name,bytes=size))

    def close(self):
        if self.file: self._finish()
