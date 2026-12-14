"""Record native build provenance separately from downloaded source trees."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''): h.update(block)
    return h.hexdigest()


def linked_libraries(binary):
    # Same record as run_slam.linked_libraries: soname -> resolved path and content hash.
    result={}
    for line in subprocess.check_output(['ldd',str(binary)],text=True).splitlines():
        line=line.strip()
        if 'not found' in line: raise SystemExit(f'unresolved library: {line}')
        name,_,rest=line.partition('=>')
        path=(rest if rest else name).split('(')[0].strip()
        if not path.startswith('/'): continue
        result[name.strip() if rest else Path(path).name]=dict(path=path,sha256=sha(Path(path)))
    return result


def header_define(path,name):
    for line in Path(path).read_text().splitlines():
        if line.startswith(f'#define {name} '): return line.split(None,2)[2].strip().strip('"')
    return None


def system_versions():
    macros='/usr/include/eigen3/Eigen/src/Core/util/Macros.h'
    eigen='.'.join(header_define(macros,k) for k in ('EIGEN_WORLD_VERSION','EIGEN_MAJOR_VERSION','EIGEN_MINOR_VERSION'))
    return dict(eigen=eigen,boost=header_define('/usr/include/boost/version.hpp','BOOST_LIB_VERSION'),
        openssl=subprocess.check_output(['openssl','version'],text=True).strip(),
        glibc=subprocess.check_output(['ldd','--version'],text=True).splitlines()[0],
        cmake=subprocess.check_output(['cmake','--version'],text=True).splitlines()[0])


root,adapter=map(Path,sys.argv[1:3])
extra_patch=Path(sys.argv[3]) if len(sys.argv)>3 else None  # e.g. patch_init.py for the separate init-patch tree
info=dict(orb_revision=subprocess.check_output(['git','-C',str(root/'src/ORB_SLAM3'),'rev-parse','HEAD'],text=True).strip(),
    pangolin_revision=subprocess.check_output(['git','-C',str(root/'src/Pangolin'),'rev-parse','HEAD'],text=True).strip(),
    compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0],
    opencv=subprocess.check_output(['pkg-config','--modversion','opencv4'],text=True).strip(),
    cxx_standard=14,isa='native; match ORB, g2o and adapter',
    patch_script_sha256=sha(adapter/'patch_upstream.py'),runner_source_sha256=sha(adapter/'runner.cc'),
    **{f'{n.replace(".","_")}_sha256':sha(adapter/n) for n in ('echo_observer.h','live_runner.cc') if (adapter/n).exists()})
if extra_patch: info['init_patch_script_sha256']=sha(extra_patch); info['init_patch_script']=extra_patch.name
paths=[root/'build/adapter/echo_orb_runner',*[p for p in [root/'build/adapter/echo_live_runner'] if p.exists()],root/'src/ORB_SLAM3/lib/libORB_SLAM3.so',
    root/'src/ORB_SLAM3/Thirdparty/g2o/lib/libg2o.so',root/'src/ORB_SLAM3/Thirdparty/DBoW2/lib/libDBoW2.so',
    root/'src/ORB_SLAM3/Vocabulary/ORBvoc.txt']
info['artifact_hashes']={str(p.relative_to(root)):sha(p) for p in paths}
info['system_versions']=system_versions()
# run_slam.py refuses the runner when any of these change; rebuild and rerun the MH01 regression.
info['runtime_libraries']=linked_libraries(root/'build/adapter/echo_orb_runner')
# A branch build (ORB_BASE_REVISION set, build_warm.sh) carries its changes as commits: record the branch and the
# full difference to upstream, committed and not; the patch-script builds record their working-tree diff.
import os
base=os.environ.get('ORB_BASE_REVISION')
if base:
    git=lambda *a: subprocess.check_output(['git','-C',str(root/'src/ORB_SLAM3'),*a],text=True)
    info.update(orb_base_revision=base,orb_branch_commits=git('log','--format=%H %s',f'{base}..HEAD').splitlines(),
        orb_worktree_clean=git('status','--porcelain','--untracked-files=no')=='')
    info['patches']=git('diff',base)
else:
    info['patches']=subprocess.check_output(['git','-C',str(root/'src/ORB_SLAM3'),'diff'],text=True)
(root/'build/adapter/build_info.json').write_text(json.dumps(info,indent=2)+'\n')
