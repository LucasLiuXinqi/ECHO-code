#!/usr/bin/env python3
"""Standalone preflight, supervision and durable capture outcome; no restart.

Profiles slam, imu_static and calibration record the board alone. glove_demo also records the
glove's fisheye pair and its five encoders, after the glove preflight of record_glove_view.py (encoders calibrated,
fisheye preview not striped); the operator marks demonstrations with keys (run_demos) into
DEMO.launch/demos.jsonl on the recording host's clock. With --protocol glove-view the same recording
follows the glove-view guided steps with SLAM steps around them (record_glove_view.SLAM_PROTOCOL) instead, into
NAME.launch/steps.jsonl: a glove-view recording with SLAM along, for the timestamp check.
"""
import argparse
import importlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from artifact_io import digest, json_write
from record_episode import DEFAULT_IMU_DAEMON, PROFILE_DEFAULTS

ROOT=Path(__file__).resolve().parent


def supervise(child,events,seconds):
    """Wait for the recorder, printing operator cues: when every required stream is live
    (the recording has data from that moment on) and when the recorder stops."""
    live=None
    while True:
        try: code=child.wait(timeout=.1)
        except subprocess.TimeoutExpired: code=None
        if live is None and events.exists():
            for line in events.read_text().splitlines():
                try: record=json.loads(line)
                except ValueError: continue  # line still being written
                if record.get("kind")=="streams_live":
                    live=record["elapsed_s"]
                    print(f">>> RECORDING: cameras and IMU live at {time.strftime('%H:%M:%S')} "
                          f"({record['elapsed_s']:.1f} s after recorder start); stops in {seconds-record['elapsed_s']:.0f} s",flush=True)
                    break
        if code is not None:
            print(">>> RECORDER STOPPED; validating" if live is not None else ">>> RECORDER STOPPED before all streams were live",flush=True)
            return code


DEMO_HELP=("Enter starts a demo, Enter ends it; then Enter keeps it, f marks it failed, d discards it. "
           "q (+ Enter) ends the session.")


#: Time-left warnings while the operator waits or a demo runs (seconds before the recorder's own stop).
TIME_WARNINGS=(600,300,120,60,30)
#: Below this much time left, the prompt says a demo started now may be cut by the recorder's stop.
SHORT_TIME_S=60


def mmss(seconds):
    seconds=max(0,int(seconds)); return f"{seconds//60}:{seconds%60:02d}"


def run_demos(read_line,alive,log,say=print,clock=time.monotonic_ns,flush=lambda: None,remaining=None,name=None,first=1):
    """Mark demonstrations until the operator quits or the recorder stops; returns 'quit', 'recorder_stopped' or
    'end_of_input'. Testable without a terminal or a recorder.

    remaining(): seconds until the recorder stops by itself (None: no time messages). The time left is shown at every
    prompt, and a warning is printed when it passes each of TIME_WARNINGS, also in the middle of a demo. name: the
    task's (or session's) name, shown with each demo number. first: the first demo's number (a task's demos count on
    from its earlier sessions).

    read_line(timeout) gives a line, '' on timeout, None at end of input; alive() tells whether the recorder still
    runs; log(record) appends to demos.jsonl. Records: demo_start / demo_end (t_host_ns, demo number) and demo_label
    (keep | failed | discard). A demo that the session ends during is ended and labelled discard. Keys typed ahead
    are dropped (`flush`) before each wait, so an old Enter does not start or end a demo.
    """
    warned=set()
    def left():
        return "" if remaining is None else f"; {mmss(remaining())} left"
    def time_warning():
        if remaining is None: return
        r=remaining(); due=[w for w in TIME_WARNINGS if r<=w and w not in warned]
        if due:
            warned.update(w for w in TIME_WARNINGS if w>=min(due))  # one message, also when several passed at once
            say(f"*** {mmss(r)} left in this session"+("; finish the demo now" if r<=SHORT_TIME_S else ""))
    def key():
        flush()
        while True:
            if not alive(): return "recorder_stopped"
            time_warning()
            line=read_line(.5)
            if line is None: return "end_of_input"
            if line=="": continue
            return line.strip().lower()[:1] or "enter"

    demo=first-1; kept=failed=discarded=0; tag=f"{name} " if name else ""
    if remaining is not None: warned.update(w for w in TIME_WARNINGS if w>=remaining())  # no warning for time never had
    while True:
        short=remaining is not None and remaining()<=SHORT_TIME_S
        say(f"\nready for {tag}demo {demo+1} ({kept} kept, {failed} failed, {discarded} discarded{left()}): hand at the "
            "start, Enter starts it (q ends the session)"
            +("\n  under a minute left: a demo started now may be cut; q ends the session cleanly" if short else ""))
        k=key()
        if k in ("recorder_stopped","end_of_input","q"):
            return "quit" if k=="q" else k
        if k!="enter": say("  only Enter or q here"); continue
        demo+=1
        log(dict(event="demo_start",demo=demo,t_host_ns=clock()))
        say(f">>> {tag}DEMO {demo} RUNNING: Enter ends it")
        k=key()
        log(dict(event="demo_end",demo=demo,t_host_ns=clock(),reason="enter" if k=="enter" else k))
        if k!="enter":
            log(dict(event="demo_label",demo=demo,label="discard",t_host_ns=clock(),reason=f"session ended ({k})"))
            discarded+=1
            return "quit" if k=="q" else k
        while True:
            say(f"demo {demo} ended: Enter keeps it, f marks it failed, d discards it")
            k=key()
            if k in ("enter","f","d","q","recorder_stopped","end_of_input"): break
        label={"enter":"keep","f":"failed"}.get(k,"discard")
        log(dict(event="demo_label",demo=demo,label=label,t_host_ns=clock()))
        kept+=label=="keep"; failed+=label=="failed"; discarded+=label=="discard"
        say(f"{tag}demo {demo}: {label}{left()}")
        if k in ("q","recorder_stopped","end_of_input"):
            return "quit" if k=="q" else k


def task_sessions(folder):
    """{task: [session numbers]} of the sessions named TASK_NN in `folder`, the task used last coming last. A recording
    or its .launch folder counts, so a failed launch keeps its number."""
    import re
    found={}; folder=Path(folder)
    for entry in sorted(folder.iterdir(),key=lambda e: e.stat().st_mtime) if folder.is_dir() else ():
        m=re.fullmatch(r"(.+)_(\d+)(?:\.launch)?",entry.name)
        if m: found.setdefault(m.group(1),set()).add(int(m.group(2))); found[m.group(1)]=found.pop(m.group(1))
    return {task: sorted(numbers) for task,numbers in found.items()}


def next_session(folder,task):
    """(name, number) of the task's next session in `folder`: TASK_NN, one past the highest number there."""
    import re
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*",task) or re.search(r"_\d+$",task):
        raise ValueError(f"bad task name {task!r}: letters, digits, '.', '-' and '_', not ending in _digits "
                         "(the session number is added for you)")
    number=max(task_sessions(folder).get(task,[0]))+1
    return f"{task}_{number:02d}",number


def ask_task(folder,ask=input,say=print):
    """Ask the operator for the task name, showing the tasks `folder` already has; Enter alone takes the last one."""
    existing=task_sessions(folder); latest=next(reversed(existing),None)
    if existing:
        say("tasks recorded so far: "+", ".join(f"{t} (last session {t}_{n[-1]:02d})" for t,n in sorted(existing.items())))
    while True:
        task=ask(f"task name{f' [Enter = {latest}]' if latest else ''}: ").strip() or latest
        if not task: continue
        try: next_session(folder,task)
        except ValueError as exc: say(str(exc)); continue
        return task


def last_demo(folder,task):
    """The highest demo number in the task's sessions in `folder` (TASK_NN.launch/demos.jsonl); 0 if none."""
    import re
    highest=0
    for marks in Path(folder).glob("*.launch/demos.jsonl"):
        if not re.fullmatch(re.escape(task)+r"_\d+\.launch",marks.parent.name): continue
        for line in marks.read_text().splitlines():
            try: highest=max(highest,int(json.loads(line)["demo"]))
            except (ValueError,KeyError): continue
    return highest


SCALE_HELP=("Board slide (this session's scale): point the LEFT board camera at the ChArUco board (it looks 45 deg left of "
            "the hand's forward), about 30-50 cm away.")


def run_scale_step(read_line,alive,log,say=print,clock=time.monotonic_ns,flush=lambda: None,phase="start"):
    """The board slide that gives the session its scale: Enter starts it, Enter ends it, s
    skips it. Logs scale_start / scale_end (t_host_ns) beside the demo marks; not a demo, so demo numbers are not
    used up. Returns 'done', 'skipped', 'quit', 'recorder_stopped' or 'end_of_input'."""
    def key():
        flush()
        while True:
            if not alive(): return "recorder_stopped"
            line=read_line(.5)
            if line is None: return "end_of_input"
            if line=="": continue
            return line.strip().lower()[:1] or "enter"
    while True:
        if phase=="end":
            say("\nEND BOARD SLIDE (gives the session's scale: the start slide can misread it while the IMU settles). "
                "The same slide as at the start.\nEnter starts the slide, s skips it, q ends the session")
        else:
            say("\n"+SCALE_HELP+"\nEnter starts the slide, s skips it (the session then has no measured scale), q ends the session")
        k=key()
        if k=="s":
            log(dict(event="scale_skipped",phase=phase,t_host_ns=clock())); say("board slide skipped"); return "skipped"
        if k in ("q","recorder_stopped","end_of_input"): return "quit" if k=="q" else k
        if k=="enter": break
        say("  only Enter, s or q here")
    log(dict(event="scale_start",phase=phase,t_host_ns=clock()))
    say(">>> BOARD SLIDE RUNNING: slide sideways 20-30 cm parallel to the board and back, twice, slowly, the whole board "
        "in view; Enter ends it")
    k=key()
    log(dict(event="scale_end",phase=phase,t_host_ns=clock(),reason="enter" if k=="enter" else k))
    if k=="enter":
        say("board slide recorded"); return "done"
    return "quit" if k=="q" else k if k in ("recorder_stopped","end_of_input") else "done"


def stdin_line(timeout):
    import select
    ready,_,_=select.select([sys.stdin],[],[],timeout)
    if not ready: return ""
    line=sys.stdin.readline()
    return None if line=="" else (line if line.strip() else "\n")


def flush_stdin():
    if sys.stdin.isatty():
        import termios
        termios.tcflush(sys.stdin,termios.TCIFLUSH)


def glove_preflight(serial,state,glove,log):
    """glove_demo: the glove's encoder daemon (buses from the mapping, every magnet healthy and calibrated) and one
    preview frame of the fisheye (both views pictures). Saves the mapping and previews in `state`
    and returns the session notes. Uses record_glove_view.py's checks unchanged."""
    import hashlib,shutil
    from record_glove_view import check_encoders, ensure_helper, grab_preview, read_latest
    from glove_view import load_endpoints
    sys.path.insert(0,str(ROOT.parent))
    from echo.encoder_stream import prepare_glove_daemon
    endpoints=load_endpoints(glove["mapping"])
    buses=[e["bus"] for e in endpoints.values()]
    prepare_glove_daemon(["adb","-s",serial],buses,glove["daemon_port"],glove["daemon_board_port"],
                         log=lambda *a: print(*a,file=log,flush=True))
    lines,errors=check_encoders(read_latest(glove["daemon_port"],buses),endpoints,allow_mirrored=glove["allow_mirrored"])
    print("glove encoders (daemon, 100 Hz):\n"+"\n".join(lines),flush=True)
    if errors: raise RuntimeError("glove encoder check failed: "+"; ".join(errors))
    if not Path(glove["umi_device"]).exists(): raise RuntimeError(f"fisheye device {glove['umi_device']} not found")
    ensure_helper(Path(glove["umi_helper"]))
    preview=grab_preview(Path(glove["umi_device"]),Path(glove["umi_helper"]),state)
    print(f"fisheye preview: {state/'preview_view0.jpg'} and {state/'preview_view1.jpg'} (stamps on host monotonic: "
          f"{preview['stamp_on_host_monotonic']})",flush=True)
    if not preview["stamp_on_host_monotonic"]:
        raise RuntimeError("the fisheye's V4L2 stamps are not CLOCK_MONOTONIC: frames could not be aligned with the board")
    # The daemon's arguments go into the session's notes: the episode builder bridges encoder gaps up to 120 ms only
    # for sessions recorded without the real-time priority.
    daemon_conf=subprocess.run(["adb","-s",serial,"shell","grep -E '^[[:space:]]*enc_daemon[[:space:]]' /data/echo_daemons.conf"],
                               capture_output=True,text=True,timeout=20).stdout.strip()
    if "--rt-priority" not in daemon_conf:
        print("WARNING: the board's encoder daemon runs without --rt-priority: expect encoder gaps of 50-120 ms while the "
              "cameras record (firmware/README.md)",flush=True)
    mapping_copy=state/"glove_encoder_endpoints.yaml"
    shutil.copy2(glove["mapping"],mapping_copy)
    return dict(glove_mapping=str(glove["mapping"]),glove_mapping_sha256=hashlib.sha256(mapping_copy.read_bytes()).hexdigest(),
                encoder_preflight=lines,preview=preview,umi_device=str(glove["umi_device"]),hand_colour=glove["hand_colour"],
                glove_daemon_port=glove["daemon_port"],glove_daemon_conf=daemon_conf)


def wait_live(child,events,timeout=40):
    """Once the recorder reports every required stream live: the seconds it had been running by then (its duration
    counts from its start, not from this moment). None if it exits or the timeout passes."""
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        if child.poll() is not None: return None
        if events.exists():
            for line in events.read_text().splitlines():
                if '"streams_live"' not in line: continue
                try: return float(json.loads(line)["elapsed_s"])
                except (ValueError,KeyError): break  # line still being written
        time.sleep(.2)
    return None


def supervise_demos(child,events,seconds,state,stop_file,name=None,task=None,what="board stereo + IMU, fisheyes, glove encoders",
                    scale_step=True):
    """glove_demo: once every stream is live, prompt the IMU init motion, then mark demos (run_demos) until q, the
    recorder stops or its duration ends; q stops the recorder through its STOP file (a complete episode). The time
    left (to the recorder's own stop) is shown at every prompt and warned about as it runs out. With a task, the demo
    numbers count on from the task's earlier sessions beside this one, and the prompts show the task's name. Before
    the demos comes the board slide for the session's scale (run_scale_step), and after them (q) a second one, which
    the scale check prefers, unless scale_step is False."""
    elapsed=wait_live(child,events)
    if elapsed is None:
        print(">>> RECORDER did not go live; see the .launch folder's launch.log",flush=True)
        stop_file.touch()
        return child.wait()
    # The event is read within 0.2 s of being written, so the end is known to about that.
    end=time.monotonic()+seconds-elapsed
    print(f">>> RECORDING {name or ''} ({what}); stops by itself in "
          f"{mmss(end-time.monotonic())} (at {time.strftime('%H:%M:%S',time.localtime(time.time()+end-time.monotonic()))})",flush=True)
    print("IMU init first: hold the glove still for 2 s, then move it a few seconds through turns and pushes on every "
          "axis, then hold still again.\n"+("Then the board slide, then the demos. " if scale_step else "")+DEMO_HELP,flush=True)
    marks=(state/"demos.jsonl").open("a",buffering=1)
    try:
        alive=lambda: child.poll() is None
        write=lambda r: marks.write(json.dumps(r)+"\n")
        result=run_scale_step(stdin_line,alive,write,flush=flush_stdin) if scale_step else "skipped"
        if result in ("done","skipped"):
            result=run_demos(stdin_line,alive,write,flush=flush_stdin,
                             remaining=lambda: end-time.monotonic(),name=task or name,
                             first=last_demo(state.parent,task)+1 if task else 1)
            # 2026-11-24: the start slide misread the stereo-IMU scale while the IMU was initialising; the end slide
            # matched the replays. q after the demos leads here; the recorder must still be running.
            if scale_step and result=="quit" and alive():
                print(">>> demos done; one more board slide before the recorder stops",flush=True)
                result=run_scale_step(stdin_line,alive,write,flush=flush_stdin,phase="end")
                result="quit" if result in ("done","skipped") else result
    finally:
        marks.close()
    print(f">>> session ended ({result}); stopping the recorder",flush=True)
    stop_file.touch()
    code=child.wait()
    print(">>> RECORDER STOPPED; validating",flush=True)
    return code


def supervise_steps(child,events,seconds,state,stop_file,protocol,read_line=None,flush=None):
    """glove_demo with --protocol glove-view: once every stream is live, guide the protocol's steps (record_glove_view
    run_steps: Enter ends a step and starts the next) into steps.jsonl; the end of the steps, q, the recorder stopping
    or its duration ends the session; the recorder stops through its STOP file (a complete episode)."""
    from record_glove_view import run_steps
    if wait_live(child,events) is None:
        print(">>> RECORDER did not go live; see the .launch folder's launch.log",flush=True)
        stop_file.touch()
        return child.wait()
    print(f">>> RECORDING (board stereo + IMU, fisheyes, glove encoders); stops by itself in about {seconds:.0f} s",flush=True)
    steps=(state/"steps.jsonl").open("a",buffering=1)
    try:
        result=run_steps(read_line or stdin_line,lambda: child.poll() is None,lambda r: steps.write(json.dumps(r)+"\n"),
                         protocol=protocol,flush=flush or flush_stdin)
    finally:
        steps.close()
    print(f">>> steps ended ({result}); stopping the recorder",flush=True)
    stop_file.touch()
    code=child.wait()
    print(">>> RECORDER STOPPED; validating",flush=True)
    return code


def imu_daemon_preflight(serial,host,port,board_port,log,forward):
    """Reach ECHO's IMU daemon, require a register readback, record its identity."""
    from imu_stream import ImuStream
    if forward: subprocess.run(["adb","-s",serial,"forward",f"tcp:{port}",f"tcp:{board_port}"],check=True,stdout=log,stderr=log)
    config=subprocess.check_output(["adb","-s",serial,"shell","cat","/root/umi_embedded.conf"],timeout=15).decode(errors="replace")
    import re
    if any(re.match(r"\s*\d+\s*,.*lsm6dsv",line) for line in config.splitlines()):
        raise RuntimeError("vendor config still assigns the LSM6DSV; the IMU daemon cannot own it")
    binary_md5=subprocess.check_output(["adb","-s",serial,"shell","md5sum","/data/imu_daemon"],timeout=15).decode().split()[0]
    deadline=time.time()+5; info=None; samples=0
    with ImuStream(host,port) as stream:
        stream.socket.settimeout(1.0)
        while time.time()<deadline and info is None:
            samples+=len(stream.read_samples()); info=stream.decoder.info
    if info is None: raise RuntimeError("IMU daemon reachable but sent no register readback within 5 s")
    if info.who_am_i!=0x70: raise RuntimeError(f"IMU daemon WHO_AM_I {info.who_am_i:#x}")
    return dict(host=host,port=port,board_port=board_port,binary_md5=binary_md5,registers=info.as_dict(),preflight_samples=samples)


def launch(output,profile,seconds,serial,port,budget,metadata=None,preview_port=None,imu_daemon=None,imu_daemon_board_port=9002,
           glove=None,confirm=None,protocol="demos",task=None,marks=False,scale_step=True):
    """glove: glove_demo's settings (umi_device, umi_helper, mapping, daemon_port, daemon_board_port, allow_mirrored,
    hand_colour); confirm(): called after the preflight, before recording, raises to abort. protocol: "demos" (demo
    marks) or "glove-view" (the glove-view guided steps with SLAM steps); glove_demo only."""
    output=Path(output).resolve()
    if output.exists(): raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    # Sidecar directory is reserved atomically and survives failure before episode creation.
    state=output.with_name(output.name+".launch")
    state.mkdir()
    status=dict(status="preflight",output=str(output),profile=profile,seconds=seconds,
                launcher_pid=os.getpid(),started_unix_s=time.time())
    def publish(**fields):
        status.update(fields); json_write(state/"status.json",status)
    log=(state/"launch.log").open("a",buffering=1)
    child=None; interrupted=[]; handlers={}
    def stop(sig,frame):
        interrupted.append(sig)
        if child is not None and child.poll() is None: child.send_signal(sig)
    try:
        for name in ("mcap","google.protobuf","visio_schema"): importlib.import_module(name)
        if profile=="full": raise ValueError("launcher currently qualifies board profiles only")
        if (profile=="glove_demo")!=(glove is not None): raise ValueError("glove_demo needs the glove settings, and only it")
        if profile=="glove_demo" and not imu_daemon: raise ValueError("glove_demo requires the IMU daemon")
        if protocol not in ("demos","glove-view") or (protocol!="demos" and profile!="glove_demo"):
            raise ValueError("--protocol glove-view is for the glove_demo profile only")
        if not seconds>0 or not budget>0 or not 0<port<65536: raise ValueError("invalid duration/budget/port")
        import math,shutil
        if not math.isfinite(seconds) or not math.isfinite(budget): raise ValueError("nonfinite duration/budget")
        required=math.ceil(1.25*budget*1e6*seconds)+(10<<30)
        if shutil.disk_usage(output.parent).free<required: raise OSError("insufficient space including 10 GiB reserve")
        devices=subprocess.check_output(["adb","devices"],text=True)
        if f"{serial}\tdevice" not in devices.splitlines(): raise RuntimeError("expected board serial not connected")
        subprocess.run(["adb","-s",serial,"forward",f"tcp:{port}","tcp:50001"],check=True,stdout=log,stderr=log)
        # Files travel by "adb pull" (byte-exact): "adb shell cat" passes through a pty that
        # rewrites LF as CRLF, and this board's adbd does not support "exec-out".
        def board_pull(remote,local):
            subprocess.run(["adb","-s",serial,"pull",remote,str(local)],check=True,stdout=log,stderr=log,timeout=60)
            return Path(local).read_bytes()
        def board_text(*command):
            return subprocess.check_output(["adb","-s",serial,"shell",*command],timeout=15).decode().strip()
        def board_snapshot(label):
            return board_pull("/tmp/umi_embedded.log",state/(label+"_firmware.log"))
        def board_identity(config_path):
            import hashlib
            pulled=state/".umi_embedded.pull"
            try:
                binary=board_pull("/root/umi_embedded",pulled)
                board_md5=board_text("md5sum","/root/umi_embedded").split()[0]
                if hashlib.md5(binary).hexdigest()!=board_md5: raise RuntimeError("firmware pull differs from board md5sum")
            finally: pulled.unlink(missing_ok=True)
            config=board_pull("/root/umi_embedded.conf",config_path)
            return dict(firmware=dict(path="/root/umi_embedded",bytes=len(binary),
                sha256=hashlib.sha256(binary).hexdigest(),board_md5=board_md5),
                config=dict(path="/root/umi_embedded.conf",bytes=len(config),sha256=hashlib.sha256(config).hexdigest()),
                kernel=board_text("uname","-a"),uptime_s=float(board_text("cat","/proc/uptime").split()[0]))
        before_log=board_snapshot("before")
        identity=board_identity(state/"board.conf")
        if imu_daemon:
            host,daemon_port=imu_daemon.rsplit(":",1)
            identity["imu_daemon"]=imu_daemon_preflight(serial,host,int(daemon_port),imu_daemon_board_port,log,
                                                        forward=host in ("127.0.0.1","localhost"))
        json_write(state/"board_identity.json",identity)
        glove_notes=glove_preflight(serial,state,glove,log) if glove else None
        stop_file=state/"STOP"
        command=[sys.executable,"-u",str(ROOT/"record_episode.py"),str(output),"--profile",profile,
                 "--seconds",str(seconds),"--port",str(port),"--budget-mb-s",str(budget),"--stop-file",str(stop_file)]
        if glove:
            command+=["--umi-device",str(glove["umi_device"]),"--umi-helper",str(glove["umi_helper"]),
                      "--glove-daemon",f"127.0.0.1:{glove['daemon_port']}","--glove-mapping",str(state/"glove_encoder_endpoints.yaml")]
        if preview_port: command+=["--preview-port",str(preview_port)]
        command+=["--imu-daemon",imu_daemon] if imu_daemon else ["--vendor-imu"]
        notes=dict(operator_metadata=json.loads(Path(metadata).read_text()) if metadata else {},
                   adb_serial=serial,board_forward_port=port,launcher_source=str(ROOT/"launch_recording.py"),
                   board_firmware_sha256=identity["firmware"]["sha256"],board_config_sha256=identity["config"]["sha256"],
                   imu_source="echo_imu_daemon" if imu_daemon else "vendor",imu_daemon=identity.get("imu_daemon"))
        if glove_notes and protocol=="glove-view":
            from record_glove_view import SLAM_PROTOCOL
            notes.update(glove_notes,steps="steps.jsonl",
                         protocol=[dict(step=s,label=l,kind=k,holdout=h) for s,l,_,k,h in SLAM_PROTOCOL])
        elif glove_notes: notes.update(glove_notes,demo_marks="demos.jsonl")
        elif marks: notes.update(demo_marks="demos.jsonl")
        if task: notes.update(task=task[0],task_session=task[1])
        json_write(state/"session.json",notes)
        if confirm: confirm()
        command.extend(["--session-metadata",str(state/"session.json")])
        for sig in (signal.SIGINT,signal.SIGTERM): handlers[sig]=signal.signal(sig,stop)
        if interrupted: raise RuntimeError("interrupted during preflight")
        child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT)
        (state/"recorder.pid").write_text(str(child.pid)+"\n")
        publish(status="recording",recorder_pid=child.pid,command=command,stop_file=str(stop_file),
                firmware_sha256=identity["firmware"]["sha256"],config_sha256=identity["config"]["sha256"],
                imu_source="echo_imu_daemon" if imu_daemon else "vendor",imu_daemon_binary_md5=(identity.get("imu_daemon") or {}).get("binary_md5"))
        print(json.dumps(dict(output=str(output),state=str(state),recorder_pid=child.pid,
                              stop_early=f"touch {stop_file}")),flush=True)
        if glove and protocol=="glove-view":
            from record_glove_view import SLAM_PROTOCOL
            code=supervise_steps(child,output/"events.jsonl",seconds,state,stop_file,SLAM_PROTOCOL)
        elif glove:
            code=supervise_demos(child,output/"events.jsonl",seconds,state,stop_file,name=output.name,task=task[0] if task else None,
                                 scale_step=scale_step)
        elif marks:      # board only, with the demo marks (a section to replay or cut out later)
            code=supervise_demos(child,output/"events.jsonl",seconds,state,stop_file,name=output.name,
                                 task=task[0] if task else None,what="board stereo + IMU",scale_step=scale_step)
        else:
            code=supervise(child,output/"events.jsonl",seconds)
        try:
            after_log=board_snapshot("after")
            continuous=after_log.startswith(before_log)
            added=after_log[len(before_log):] if continuous else after_log
            faults=[line for line in added.decode(errors="replace").splitlines()
                    if any(word in line.lower() for word in ("overflow","packets dropped","samples lost","re-seed","reseed"))]
            json_write(state/"firmware_diagnostics.json",dict(log_continuous=continuous,new_fault_lines=faults,
                scope="firmware log before/after capture; no claim about events before start"))
            publish(firmware_log_continuous=continuous,firmware_fault_lines=faults)
            after=board_identity(state/"board_after.conf")
            if imu_daemon:
                after["imu_daemon_binary_md5"]=subprocess.check_output(["adb","-s",serial,"shell","md5sum","/data/imu_daemon"],timeout=15).decode().split()[0]
            json_write(state/"board_identity_after.json",after)
            publish(board_identity_unchanged=(after["firmware"],after["config"])==(identity["firmware"],identity["config"])
                    and (not imu_daemon or after["imu_daemon_binary_md5"]==identity["imu_daemon"]["binary_md5"]))
        except Exception as exc:
            publish(firmware_diagnostics_error=str(exc))
            raise RuntimeError("firmware diagnostic snapshot unavailable") from exc
        publish(status="validating" if code==0 and not interrupted else "failed",recorder_exit_code=code)
        if status.get("firmware_fault_lines") or not status.get("firmware_log_continuous"):
            raise RuntimeError("firmware loss/reset or log discontinuity during recording")
        if not status.get("board_identity_unchanged"): raise RuntimeError("board firmware or configuration changed during recording")
        if code!=0 or interrupted: raise RuntimeError(f"capture failed/interrupted, exit {code}")
        from validate_episode import validate
        result=validate(output)
        stop_reason=json.loads((output/"episode.json").read_text()).get("stop_reason")
        publish(status="complete",integrity=result,stop_reason=stop_reason,finished_unix_s=time.time(),exit_code=0)
        (state/"COMPLETE").write_text("capture and integrity validation complete; calibration not accepted\n")
        return 0
    except Exception as exc:
        publish(status="failed",error=f"{type(exc).__name__}: {exc}",finished_unix_s=time.time(),exit_code=1)
        (state/"FAILED").write_text(status["error"]+"\n")
        print(status["error"],file=log,flush=True)
        print(status["error"],file=sys.stderr)
        return 1
    finally:
        for sig,handler in handlers.items(): signal.signal(sig,handler)
        log.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile",choices=["slam","imu_static","calibration","glove_demo"],default="slam")
    p.add_argument("--seconds",type=float); p.add_argument("--output",type=Path)
    p.add_argument("--serial",default=os.environ.get("ECHO_BOARD_SERIAL", "")); p.add_argument("--port",type=int,default=15001)
    p.add_argument("--budget-mb-s",type=float); p.add_argument("--session-metadata",type=Path)
    p.add_argument("--preview-port",type=int,help="recorder serves camera packets on 127.0.0.1 for preview_board.py --tap")
    p.add_argument("--imu-daemon",metavar="HOST:PORT",default=DEFAULT_IMU_DAEMON,
                   help=f"ECHO IMU daemon endpoint, the default IMU (default {DEFAULT_IMU_DAEMON}); 127.0.0.1:PORT is adb-forwarded to the board")
    p.add_argument("--vendor-imu",action="store_true",help="legacy: record the vendor firmware's IMU instead (needs its [imus] entry restored)")
    p.add_argument("--imu-daemon-board-port",type=int,default=9002)
    g=p.add_argument_group("glove_demo (glove demonstrations: board + fisheyes + glove encoders)")
    g.add_argument("--umi-device",type=Path,default=Path("/dev/v4l/by-id/usb-USB_Camera_USB_Camera_01.00.00-video-index0"))
    g.add_argument("--umi-helper",type=Path,default=ROOT/"build"/"umi_capture")
    g.add_argument("--glove-mapping",type=Path,default=ROOT.parent/"calibration"/"output"/"glove_encoder_endpoints.yaml")
    g.add_argument("--glove-daemon-port",type=int,default=15003,help="local port for the encoder daemon (15001 is the board's video)")
    g.add_argument("--glove-daemon-board-port",type=int,default=9001)
    g.add_argument("--allow-mirrored",action="store_true",help="record even if a glove encoder counts mirrored")
    g.add_argument("--hand-colour",choices=("green","skin"),default="green")
    g.add_argument("--yes",action="store_true",help="glove_demo: start without asking after the preview")
    g.add_argument("--protocol",choices=("demos","glove-view"),default="demos",
                   help="glove_demo: demo marks (default), or the glove-view guided steps with SLAM steps around them "
                        "(a glove-view recording with SLAM along)")
    p.add_argument("--marks",action="store_true",
                   help="board-only profiles: mark sections with keys while recording, as glove_demo does (Enter starts "
                        "one, Enter ends it, then keep / f failed / d discard; q ends the session) into "
                        "NAME.launch/demos.jsonl on this host's clock")
    p.add_argument("--no-scale-step",action="store_true",
                   help="sessions with marks: no board slide before the demos (the session's labels then take the constant scale)")
    p.add_argument("--task",nargs="?",const="",metavar="TASK",
                   help="name the session TASK_NN, NN one past the task's last session in --task-dir; without a value the "
                        "launcher asks for the task. Replaces --output")
    p.add_argument("--task-dir",type=Path,help="folder of the task's sessions (default: this profile's folder in the store)")
    a=p.parse_args(); duration,budget=PROFILE_DEFAULTS[a.profile]
    from recording_store import claim, default_output
    task=None
    if a.task is not None:
        if a.output: p.error("--task names the session; give it or --output, not both")
        folder=(a.task_dir or default_output(a.profile,"x").parent).resolve()
        try: name,number=next_session(folder,a.task or ask_task(folder))
        except (ValueError,EOFError) as exc: p.error(str(exc) or "no task name given")
        a.output=folder/name; task=(name.rsplit("_",1)[0],number)
        print(f"session {name} -> {a.output}",flush=True)
    elif a.task_dir: p.error("--task-dir needs --task")
    output=Path(a.output or default_output(a.profile,a.profile+"_"+time.strftime("%Y%m%dT%H%M%SZ",time.gmtime()))).resolve()
    claim(output)  # an output in data_collection/recordings/<kind>/: locked while recording, moved to the workstation afterwards
    glove=confirm=None
    if a.profile=="glove_demo":
        if a.glove_daemon_port in (a.port,int(a.imu_daemon.rsplit(":",1)[1])): p.error("--glove-daemon-port collides with another forward")
        glove=dict(umi_device=a.umi_device,umi_helper=a.umi_helper,mapping=a.glove_mapping,daemon_port=a.glove_daemon_port,
                   daemon_board_port=a.glove_daemon_board_port,allow_mirrored=a.allow_mirrored,hand_colour=a.hand_colour)
        def confirm():
            if a.yes: return
            if input("Look at the two preview images. Enter to start recording, q to abort: ").strip().lower().startswith("q"):
                raise RuntimeError("aborted by the operator after the preview")
    elif a.protocol!="demos": p.error("--protocol glove-view needs --profile glove_demo")
    if a.marks and a.profile=="glove_demo": p.error("glove_demo always takes the marks; --marks is for the board-only profiles")
    extra=dict(glove=glove,confirm=confirm,protocol=a.protocol) if glove else dict(marks=a.marks)
    if task: extra["task"]=task
    if a.no_scale_step: extra["scale_step"]=False
    return launch(output,a.profile,a.seconds if a.seconds is not None else duration,a.serial,a.port,
                  a.budget_mb_s if a.budget_mb_s is not None else budget,a.session_metadata,a.preview_port,
                  None if a.vendor_imu else a.imu_daemon,a.imu_daemon_board_port,**extra)

if __name__=="__main__": raise SystemExit(main())
