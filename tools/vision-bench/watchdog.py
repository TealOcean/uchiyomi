"""watchdog.py <cap GB> <cmd...>: run cmd under a memory cap.

Every 0.5 s it sums the physical footprint (proc_pid_rusage's ri_phys_footprint, which counts Metal and CoreML
memory that RSS leaves out) of the process it started and that process's tree, and SIGKILLs the tree when the sum
passes the cap. The tree is found from the PID this script started, never by name: descendants by
parent PID, plus every process in the child's own process group (the child leads a new session, so a grandchild
reparented to launchd is still caught). Known limit: a descendant that calls setsid() and is reparented leaves both.

It errs toward killing: a live process whose footprint can't be read counts as over the cap; if a sample fails
(ps exits non-zero, a line doesn't parse), if the watchdog is interrupted (SIGINT, SIGTERM, SIGHUP), or if anything is left in the group after the child exits, it kills the group and the
PIDs of the last good sample, says why, and exits non-zero. Exit 137 means it killed over the cap.
"""
import ctypes
import os
import signal
import subprocess
import sys
import time

PS = os.environ.get("WATCHDOG_PS", "ps")  # overridable only so a test can make ps fail
FAIL_READ = os.environ.get("WATCHDOG_FAIL_FOOTPRINT") == "1"  # test hook: every footprint read fails
_libproc = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
_FOOTPRINT_OFFSET = 16 + 7 * 8  # rusage_info_v0: uuid[16], then uint64 fields; ri_phys_footprint is the 8th


def footprint(pid):
    """Physical footprint in bytes; 0 for a process that has gone; infinity if a live process can't be read."""
    buffer = ctypes.create_string_buffer(512)
    if not FAIL_READ and _libproc.proc_pid_rusage(pid, 0, buffer) == 0:
        return int.from_bytes(buffer.raw[_FOOTPRINT_OFFSET:_FOOTPRINT_OFFSET + 8], "little")
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return 0
    except PermissionError:
        pass
    return float("inf")


def tree(child_pid):
    out = subprocess.run([PS, "-axo", "pid=,ppid=,pgid="], capture_output=True, text=True, check=True).stdout
    rows = [tuple(int(v) for v in line.split()) for line in out.splitlines() if line.strip()]
    if any(len(row) != 3 for row in rows):
        raise ValueError("unparsable ps line")
    kids, known = {}, set()
    pids = {pid for pid, _, pgid in rows if pgid == child_pid}
    for pid, ppid, _ in rows:
        kids.setdefault(ppid, []).append(pid)
        known.add(pid)
    stack = [child_pid]
    while stack:
        pid = stack.pop()
        if pid in known:
            pids.add(pid)
            stack += kids.get(pid, [])
    pids.discard(os.getpid())
    return sorted(pids), sum(footprint(pid) for pid in pids)


def kill(child, pids):
    try:
        os.killpg(child.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    for pid in pids:
        try:
            os.kill(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    try:
        child.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass


def main():
    cap = float(sys.argv[1]) * 2**30
    child = subprocess.Popen(sys.argv[2:], start_new_session=True)
    last, peak = [child.pid], 0

    def interrupted(signum, _frame):
        kill(child, last)
        print(f"watchdog: interrupted by signal {signum}; killed the tree", file=sys.stderr)
        sys.exit(128 + signum)

    for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(signum, interrupted)
    try:
        while child.poll() is None:
            pids, total = tree(child.pid)
            last, peak = pids, max(peak, total)
            if total > cap:
                kill(child, pids)
                print(f"watchdog: footprint {total / 2**30:.2f} GB over cap {cap / 2**30:.1f} GB; KILLED", file=sys.stderr)
                return 137
            time.sleep(0.5)
        leftovers, _ = tree(child.pid)
        leftovers = [pid for pid in leftovers if pid != child.pid]
        if leftovers:
            kill(child, leftovers)
            print(f"watchdog: killed leftovers {leftovers} after the child exited", file=sys.stderr)
            return 1
    except Exception as error:  # any failed sample: kill rather than leave the tree running unguarded
        kill(child, last)
        print(f"watchdog: sampling failed ({error!r}); killed the tree", file=sys.stderr)
        return 1
    print(f"watchdog: peak footprint {peak / 2**30:.2f} GB, cap {cap / 2**30:.1f} GB, exit {child.returncode}", file=sys.stderr)
    return child.returncode


if __name__ == "__main__":
    sys.exit(main())
