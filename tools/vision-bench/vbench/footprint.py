"""Shared macOS physical-footprint reader (includes Metal/Core ML allocations)."""
import ctypes
import os

_libproc = None
_FOOTPRINT_OFFSET = 16 + 7 * 8
_PEAK_OFFSET = 16 + 28 * 8  # rusage_info_v4.ri_lifetime_max_phys_footprint (sys/resource.h)


def footprint(pid, *, peak=False):
    """Bytes (current or lifetime peak); zero if gone, infinity if unreadable."""
    global _libproc
    if _libproc is None:
        _libproc = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    buffer = ctypes.create_string_buffer(512)
    if os.environ.get("WATCHDOG_FAIL_FOOTPRINT") != "1" and _libproc.proc_pid_rusage(pid, 4 if peak else 0, buffer) == 0:
        offset = _PEAK_OFFSET if peak else _FOOTPRINT_OFFSET
        return int.from_bytes(buffer.raw[offset:offset + 8], "little")
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return 0
    except PermissionError:
        pass
    return float("inf")
