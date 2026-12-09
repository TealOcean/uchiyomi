import ctypes
from types import SimpleNamespace

from vbench import footprint


def test_proc_rusage_current_and_kernel_lifetime_peak(monkeypatch):
    calls = []
    def usage(pid, flavor, buffer):
        calls.append((pid, flavor))
        current = (2 * 2**30).to_bytes(8, "little")
        peak = (5 * 2**30).to_bytes(8, "little")
        ctypes.memmove(ctypes.addressof(buffer) + 72, current, 8)
        ctypes.memmove(ctypes.addressof(buffer) + 240, peak, 8)
        return 0
    monkeypatch.setattr(footprint, "_libproc", SimpleNamespace(proc_pid_rusage=usage))
    assert footprint.footprint(42) == 2 * 2**30
    assert footprint.footprint(42, peak=True) == 5 * 2**30
    assert calls == [(42, 0), (42, 4)]
