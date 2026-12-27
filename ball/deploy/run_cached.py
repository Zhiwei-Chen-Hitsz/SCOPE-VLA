"""Hold a shared lease in the foreground process for the entire service lifetime."""
import fcntl
import os
import sys
from weight_lru import STATE, MODELS, choose, verify

name, program, *args = sys.argv[1:]
if name not in MODELS:
    raise SystemExit("unknown Ball profile")
STATE.mkdir(mode=0o700, parents=True, exist_ok=True)
lease = (STATE / (name + ".lock")).open("a")
fcntl.flock(lease, fcntl.LOCK_SH)
ckpt = choose(name)
verify(name, ckpt)
(STATE / (name + ".used")).touch()
os.environ["PIPER_MODEL"] = str(ckpt)
os.set_inheritable(lease.fileno(), True)
os.execvp(program, [program, *args])
