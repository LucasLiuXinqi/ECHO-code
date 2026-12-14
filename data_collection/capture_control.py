"""Coordinate recorder starts with interruptible uploads on the same data root."""
import fcntl
import os
from pathlib import Path
import time


def requests(root):
    active=[]
    for path in Path(root).glob(".capture_requested_*"):
        try:
            pid=int(path.name.rsplit("_",1)[1]); os.kill(pid,0); active.append(path)
        except ProcessLookupError: path.unlink(missing_ok=True)
    return active


class RecordingGuard:
    def __init__(self,root): self.root=Path(root)
    def __enter__(self):
        self.root.mkdir(parents=True,exist_ok=True)
        self.request=self.root/f".capture_requested_{os.getpid()}"; self.request.touch()
        self.lock=(self.root/".capture.lock").open("a")
        deadline=time.monotonic()+30
        while True:
            try: fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB); break
            except BlockingIOError:
                if time.monotonic()>deadline:
                    self.lock.close(); self.request.unlink(missing_ok=True)
                    raise RuntimeError("another recorder/upload did not release the data root")
                time.sleep(.1)
        self.request.unlink(missing_ok=True)
        return self
    def __exit__(self,*_):
        fcntl.flock(self.lock,fcntl.LOCK_UN); self.lock.close()
        self.request.unlink(missing_ok=True)


class UploadGuard:
    def __init__(self,root): self.root=Path(root); self.lock=None; self.uploader=None
    def __enter__(self):
        self.uploader=(self.root/".upload.lock").open("a")
        self.lock=(self.root/".capture.lock").open("a")
        try:
            fcntl.flock(self.uploader,fcntl.LOCK_EX|fcntl.LOCK_NB)
            fcntl.flock(self.lock,fcntl.LOCK_SH|fcntl.LOCK_NB)
            if requests(self.root): raise BlockingIOError("capture requested")
        except BaseException:
            self.lock.close(); self.uploader.close(); raise
        return self
    def __exit__(self,*_): self.lock.close(); self.uploader.close()
