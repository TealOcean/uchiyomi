"""In-process Darwin inventory and procargs parsing; no model/runtime dependencies."""
import ctypes
import os
import struct
import sys
from types import SimpleNamespace

import pytest


def test_procargs_path_padding_argv_and_environment():
    from vbench.procs import _parse_procargs
    data = struct.pack('=i', 4) + b'/bin/python\0\0\0python\0-m\0\0vbench.helper\0SECRET=ignored\0'
    assert _parse_procargs(data) == 'python -m  vbench.helper'
    assert _parse_procargs(struct.pack('=i', 0) + b'/bin/python\0') == ''
    assert _parse_procargs(struct.pack('=i', 1) + b'/bin/python\0python\xff\0') == os.fsdecode(b'python\xff')


@pytest.mark.parametrize('data', [b'', struct.pack('=i', -1),
                                 struct.pack('=i', 1) + b'/bin/python',
                                 struct.pack('=i', 2) + b'/bin/python\0python\0'])
def test_procargs_rejects_truncated_or_invalid_buffer(data):
    from vbench.procs import _parse_procargs
    with pytest.raises(ValueError):
        _parse_procargs(data)


def test_inventory_preserves_parent_when_arguments_unreadable(monkeypatch):
    from vbench import procs
    sizes = []
    def listpids(buffer, size):
        if buffer is None: return 1  # Force a growth race.
        sizes.append(size)
        capacity = size // ctypes.sizeof(ctypes.c_int)
        if len(sizes) == 1: return capacity
        for i, pid in enumerate([10, 11, 12, 13, 0]): buffer[i] = pid
        return 5
    def info(pid, flavor, arg, buffer, size):
        assert flavor == 3 and arg in (0, 1) and size == 136
        if pid == 12 and arg == 0: return 0  # Darwin needs arg=1 for zombies.
        if pid == 13: return 0  # Gone or BSD info inaccessible: skip.
        struct.pack_into('=I', buffer, 4, 5 if pid == 12 else 2)
        struct.pack_into('=I', buffer, 16, 9)
        return size
    def sysctl(mib, length, buffer, sizep, new, newlen):
        keys = list(mib)
        assert new is None and newlen == 0
        if keys == [1, 8]: data = struct.pack('=i', 4096)
        else:
            assert keys[:2] == [1, 49]
            if keys[-1] in (11, 12): return -1
            data = struct.pack('=i', 2) + b'/bin/python\0\0python\0-m\0ENV=ignored\0'
        ctypes.memmove(buffer, data, len(data))
        ctypes.cast(sizep, ctypes.POINTER(ctypes.c_size_t))[0] = len(data)
        return 0
    monkeypatch.setattr(procs, '_libraries', lambda: (
        SimpleNamespace(proc_listallpids=listpids, proc_pidinfo=info), SimpleNamespace(sysctl=sysctl)))
    assert procs.list_processes() == {10: (9, 'S', 'python -m'), 11: (9, 'S', ''), 12: (9, 'Z', '')}
    assert sizes[1] > sizes[0]


def test_inventory_enumeration_failure_is_not_empty_success(monkeypatch):
    from vbench import procs
    monkeypatch.setattr(procs, '_libraries', lambda: (
        SimpleNamespace(proc_listallpids=lambda *args: -1), None))
    with pytest.raises(OSError): procs.list_processes()


@pytest.mark.skipif(sys.platform != 'darwin', reason='macOS libproc required')
def test_live_current_process():
    from vbench.procs import list_processes
    parent, state, command = list_processes()[os.getpid()]
    assert parent == os.getppid()
    assert state != 'Z'
    assert 'python' in command.lower()


@pytest.mark.skipif(sys.platform != 'darwin', reason='macOS libproc required')
def test_live_unreaped_child_is_zombie():
    from vbench.procs import list_processes
    # A pipe EOF synchronizes exit without reaping; waitpid is only in finally.
    read_fd, write_fd = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(read_fd)
        os._exit(0)
    os.close(write_fd)
    try:
        assert os.read(read_fd, 1) == b''
        import time
        deadline = time.monotonic() + 5
        while True:
            parent, state, _ = list_processes()[pid]
            if state == 'Z': break
            assert time.monotonic() < deadline
            time.sleep(.01)
        assert parent == os.getpid()
    finally:
        os.close(read_fd)
        os.waitpid(pid, 0)
