"""Lightweight checksums and atomic manifests; no decoding/table dependencies."""
import hashlib
import json
from pathlib import Path


def digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(8<<20),b""): h.update(block)
    return h.hexdigest()


def json_write(path,value):
    def convert(obj,key=""):
        if isinstance(obj,dict): return {k:convert(v,k) for k,v in obj.items()}
        if isinstance(obj,list): return [convert(v,key) for v in obj]
        if isinstance(obj,int) and not isinstance(obj,bool) and key.endswith("_ns"): return str(obj)
        return obj
    path=Path(path); temp=path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(convert(value),indent=2,allow_nan=False)+"\n"); temp.replace(path)
