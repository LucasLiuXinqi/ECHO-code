#!/usr/bin/env python3
"""Verify finalized hashes, MCAP CRCs, source/receipt links and record counts."""
import argparse
from collections import Counter
import json
from pathlib import Path
from capture_core import capture_type
from artifact_io import digest, json_write


def validate(episode):
    from mcap.reader import make_reader
    episode=Path(episode).resolve()
    manifest=json.loads((episode/"episode.json").read_text())
    if manifest["status"]!="complete" or (episode/"INCOMPLETE").exists(): raise ValueError("episode incomplete")
    Sample,_=capture_type(); counts=Counter(); previous={}; receipts=0
    for info in manifest["files"]:
        path=(episode/info["path"]).resolve()
        if not path.is_relative_to(episode) or path.stat().st_size!=info["bytes"] or digest(path)!=info["sha256"]:
            raise ValueError("raw file does not match manifest")
        pending=None
        with path.open("rb") as f:
            for schema,channel,message in make_reader(f,validate_crcs=True).iter_messages(log_time_order=False):
                if channel.topic!="/echo/capture/receipt":
                    if pending is not None: raise ValueError("source message missing receipt")
                    pending=(channel.topic,message); counts[channel.topic]+=1
                    continue
                receipt=Sample.FromString(message.data)
                if pending is None or pending[0]!=receipt.stream_id: raise ValueError("orphan/mismatched receipt")
                topic,native=pending
                if receipt.episode_id!=manifest["episode_id"]: raise ValueError("receipt episode mismatch")
                expected=previous.get(topic,-1)+1
                if receipt.recorder_sequence!=expected: raise ValueError("recorder identity gap/duplicate")
                if receipt.HasField("source_sequence") and native.sequence!=receipt.source_sequence%(1<<32):
                    raise ValueError("source sequence changed")
                if receipt.HasField("source_timestamp_ns") and native.log_time!=receipt.source_timestamp_ns:
                    raise ValueError("source time changed")
                if receipt.host_receive_ns!=message.log_time: raise ValueError("receipt time changed")
                previous[topic]=receipt.recorder_sequence; receipts+=1; pending=None
        if pending is not None: raise ValueError("last message missing receipt")
    summary=json.loads((episode/"stream_summary.json").read_text())
    expected={topic:st["count"] for topic,st in summary["streams"].items()}
    if dict(counts)!=expected or receipts!=summary["written_messages"]: raise ValueError("record count mismatch")
    result=dict(valid=True,files=len(manifest["files"]),messages=sum(counts.values()),receipts=receipts,
        streams=dict(counts),source_kind=manifest["source_kind"],hashes_verified=True,crcs_verified=True)
    json_write(episode/"validation.json",result)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("episode",type=Path)
    print(json.dumps(validate(p.parse_args().episode),indent=2))
