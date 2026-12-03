"""Watchdog for one training/eval job: run the command with output to --log, and if the log stops changing for
--stall seconds (e.g. after an intermittent NVIDIA driver fault, nvlddmkm event 153, which leaves the CUDA process
hung instead of crashed), kill the whole process tree and retry, up to --retries times. The training scripts only
write their result JSON at the end and skip finished runs, so a retry simply starts the run again.
Usage: python run_watch.py --log run.log [--stall 900] [--retries 2] -- python flood_ks.py --inp ev ...
Exit code: the job's own exit code, or 124 if every attempt stalled."""
import argparse
import os
import subprocess
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument('--log', required=True); ap.add_argument('--stall', type=int, default=900); ap.add_argument('--retries', type=int, default=2)
ap.add_argument('cmd', nargs=argparse.REMAINDER)
a = ap.parse_args(); cmd = a.cmd[1:] if a.cmd[:1] == ['--'] else a.cmd

for attempt in range(a.retries + 1):
    with open(a.log, 'w') as f:
        p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT)
        last = time.time()
        while p.poll() is None:
            time.sleep(30)
            m = os.path.getmtime(a.log)
            last = max(last, m)
            if time.time() - last > a.stall:
                subprocess.run(['taskkill', '/PID', str(p.pid), '/T', '/F'], capture_output=True)
                p.wait()
                break
    if p.returncode is not None and time.time() - last <= a.stall:
        sys.exit(p.returncode)
    with open(a.log + '.stalls', 'a') as f:
        f.write(f'{time.strftime("%Y-%m-%d %H:%M:%S")} attempt {attempt + 1} stalled > {a.stall}s, killed; cmd: {" ".join(cmd)}\n')
sys.exit(124)
