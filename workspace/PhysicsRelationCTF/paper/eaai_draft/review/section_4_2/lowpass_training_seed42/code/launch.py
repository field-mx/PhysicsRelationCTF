"""Detach the isolated worker so terminal/client disconnects do not kill it."""
import json
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
OUT=HERE.parent
pidfile=OUT/'worker_process.json'
if pidfile.exists():
    import os
    old=json.loads(pidfile.read_text())
    try:os.kill(old['pid'],0)
    except ProcessLookupError:pass
    else:raise RuntimeError('A worker with the recorded PID is still running; inspect before relaunch')
with (OUT/'worker.log').open('a',buffering=1) as log:
    process=subprocess.Popen([sys.executable,'-u',str(HERE/'run_pair.py'),'--device','cuda:1'],
                             cwd=HERE,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                             start_new_session=True,close_fds=True)
record=dict(pid=process.pid,device='cuda:1',log='worker.log',detached=True)
pidfile.write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record))
