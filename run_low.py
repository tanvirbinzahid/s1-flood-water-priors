"""Run a command at BELOW_NORMAL CPU priority on Windows; child processes inherit the priority class.
Usage: python run_low.py bash script.sh
"""
import subprocess
import sys

sys.exit(subprocess.call(sys.argv[1:], creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS))
