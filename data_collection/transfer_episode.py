#!/usr/bin/env python3
"""Resume an episode upload, verify every file, and publish it atomically on the server."""
import argparse
import json
from pathlib import Path, PurePosixPath
import re
import shlex
import subprocess
import time
from artifact_io import digest, json_write
from capture_control import UploadGuard, requests


VERIFY = '''import hashlib,json,pathlib,sys
root=pathlib.Path(sys.argv[1]); manifest=json.loads((root/'transfer_manifest.json').read_text())
for item in manifest['files']:
 p=root/item['path']; h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''): h.update(b)
 if p.stat().st_size!=item['bytes'] or h.hexdigest()!=item['sha256']: raise SystemExit('hash mismatch: '+str(p))
print('verified')
'''


def upload(episode,target,remote_root):
    episode=Path(episode).resolve(); root=episode.parent
    if not re.fullmatch(r"[A-Za-z0-9_.@-]+",target) or target.startswith("-"): raise ValueError("invalid SSH target")
    remote_root=PurePosixPath(remote_root)
    if not remote_root.is_absolute() or ".." in remote_root.parts: raise ValueError("remote root must be an absolute path")
    manifest=json.loads((episode/"episode.json").read_text())
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}",manifest["episode_id"]): raise ValueError("invalid episode identity")
    if manifest["status"]!="complete" or (episode/"INCOMPLETE").exists(): raise ValueError("episode not finalized")
    with UploadGuard(root):
        # Only finalized acquisition artifacts travel. Derived caches and runs are
        # produced on the server and can change independently of this transfer.
        paths=[episode/name for name in ("episode.json","events.jsonl","stream_summary.json","checksums.sha256")]
        paths.extend(episode/info["path"] for info in manifest["files"])
        if (episode/"calibration").exists(): paths.extend(p for p in (episode/"calibration").rglob("*") if p.is_file())
        files=[]
        for path in paths:
            if path.is_symlink() or not path.resolve().is_relative_to(episode): raise ValueError("unsupported artifact path")
            files.append(dict(path=path.relative_to(episode).as_posix(),bytes=path.stat().st_size,sha256=digest(path)))
        fingerprint=digest(episode/"episode.json")
        transfer=dict(episode_id=manifest["episode_id"],episode_manifest_sha256=fingerprint,files=files)
        transfer_path=episode/"transfer_manifest.json"; json_write(transfer_path,transfer)
        include=episode/"transfer_files.txt"; include.write_text("\n".join(f["path"] for f in files)+"\ntransfer_manifest.json\n")
        destination=str(remote_root/manifest["episode_id"])
        staging=destination+".partial"
        def remote(code):
            return subprocess.check_output(["ssh","-o","BatchMode=yes",target,code],text=True).strip()
        # A matching published manifest is an idempotent success; never overwrite
        # a different episode with the same identity.
        check="python3 -c "+shlex.quote("import pathlib,json,sys; p=pathlib.Path(sys.argv[1]); print(json.dumps(json.loads((p/'transfer_manifest.json').read_text()),sort_keys=True) if p.exists() else 'absent')")+" "+shlex.quote(destination)
        existing=remote(check)
        if existing!="absent":
            if existing!=json.dumps(transfer,sort_keys=True): raise ValueError("destination identity conflict")
            remote("python3 -c "+shlex.quote(VERIFY)+" "+shlex.quote(destination))
            return dict(status="verified",destination=destination,already_present=True)
        remote("mkdir -p -- "+shlex.quote(staging))
        command=["rsync","-a","--partial","--partial-dir=.rsync-partial",f"--files-from={include}",
            "-e","ssh -o BatchMode=yes",str(episode)+"/",target+":"+shlex.quote(staging)+"/"]
        process=subprocess.Popen(command)
        while process.poll() is None:
            if requests(root):
                process.terminate()
                try: process.wait(timeout=5)
                except subprocess.TimeoutExpired: process.kill(); process.wait()
                return dict(status="queued",reason="paused for recording",destination=destination)
            time.sleep(.2)
        if process.returncode: raise RuntimeError(f"rsync failed: {process.returncode}")
        remote("python3 -c "+shlex.quote(VERIFY)+" "+shlex.quote(staging))
        remote("mv -T --no-clobber -- "+shlex.quote(staging)+" "+shlex.quote(destination)+
            " && test ! -e "+shlex.quote(staging))
        return dict(status="verified",destination=destination,already_present=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("episode",type=Path); p.add_argument("--target",required=True); p.add_argument("--remote-root",required=True)
    a=p.parse_args(); print(json.dumps(upload(a.episode,a.target,a.remote_root),indent=2))
