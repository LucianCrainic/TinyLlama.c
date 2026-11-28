#!/usr/bin/env python3
"""Run a command under a wall-clock limit: time_limit.py SECONDS COMMAND [ARGS...].

The command runs in its own process group. On expiry the whole group gets SIGTERM, then SIGKILL after a grace period,
and the exit status is 124 (like timeout(1)). SIGINT, SIGTERM or SIGHUP sent to this script is passed on to the group
as the same signal (so Python suites still clean up on Ctrl-C), with the same escalation, and the exit status is
128 + the signal number. Otherwise the exit status is the command's (128 + N if signal N ended it), 126 if it cannot be
executed and 127 if it does not exist. Members of the group still running when the command exits are killed.
"""
import os
import signal
import subprocess
import sys
import time

GRACE = 5.0  # seconds between the first signal and SIGKILL
POLL = 0.1

received = None  # the signal sent to this script, if any


def on_signal(signum, frame):
    global received
    if received is None:
        received = signum


def signal_group(pgid, signum):
    # EPERM: on macOS a group whose only member has exited but is not reaped yet refuses signals; nothing to signal.
    try:
        os.killpg(pgid, signum)
    except (ProcessLookupError, PermissionError):
        pass


def main():
    if len(sys.argv) < 3:
        sys.exit("usage: time_limit.py SECONDS COMMAND [ARGS...]")
    limit = float(sys.argv[1])
    command = sys.argv[2:]
    for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(signum, on_signal)
    if received is not None:
        return 128 + received
    try:
        proc = subprocess.Popen(command, start_new_session=True)
    except FileNotFoundError as error:
        print(f"time_limit: cannot run {command[0]}: {error}", file=sys.stderr)
        return 127
    except OSError as error:
        print(f"time_limit: cannot run {command[0]}: {error}", file=sys.stderr)
        return 126
    deadline = time.monotonic() + limit
    expired = forwarded = False
    kill_at = None
    while True:
        try:
            status = proc.wait(POLL)
            break
        except subprocess.TimeoutExpired:
            pass
        now = time.monotonic()
        if received is not None and not forwarded:
            forwarded = True
            signal_group(proc.pid, received)
            kill_at = now + GRACE if kill_at is None else kill_at
        if not expired and now >= deadline:
            expired = True
            print(f"time_limit: '{' '.join(command)}' exceeded {limit:g} s", file=sys.stderr, flush=True)
            signal_group(proc.pid, signal.SIGTERM)
            kill_at = now + GRACE if kill_at is None else kill_at
        if kill_at is not None and now >= kill_at:
            signal_group(proc.pid, signal.SIGKILL)
    signal_group(proc.pid, signal.SIGKILL)
    if expired:
        return 124
    if received is not None:
        return 128 + received
    return status if status >= 0 else 128 - status


if __name__ == "__main__":
    sys.exit(main())
