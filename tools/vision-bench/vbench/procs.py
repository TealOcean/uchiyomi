"""Darwin process inventory without spawning a privileged process-listing tool."""
import ctypes
from functools import lru_cache
import os
import struct
import sys

# macOS SDK usr/include/sys/proc_info.h:59-82,723-724:
# proc_bsdinfo is 136 bytes; uint32 pbi_status is at 4, pbi_ppid at 16.
# sys/proc.h:152 defines SZOMB=5. Other states only need a non-Z letter.
_BSDINFO_SIZE = 136
_PROC_PIDTBSDINFO = 3
_SZOMB = 5
# SDK usr/include/sys/sysctl.h:188,220,265.
_CTL_KERN, _KERN_ARGMAX, _KERN_PROCARGS2 = 1, 8, 49


@lru_cache(maxsize=1)
def _libraries():
    if sys.platform != 'darwin':
        raise OSError('process inventory requires macOS libproc')
    proc = ctypes.CDLL('/usr/lib/libproc.dylib', use_errno=True)
    libc = ctypes.CDLL('/usr/lib/libSystem.B.dylib', use_errno=True)
    proc.proc_listallpids.argtypes = [ctypes.c_void_p, ctypes.c_int]
    proc.proc_listallpids.restype = ctypes.c_int
    proc.proc_pidinfo.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
                                  ctypes.c_void_p, ctypes.c_int]
    proc.proc_pidinfo.restype = ctypes.c_int
    libc.sysctl.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_uint,
                           ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t),
                           ctypes.c_void_p, ctypes.c_size_t]
    libc.sysctl.restype = ctypes.c_int
    return proc, libc


def _sysctl(libc, keys, capacity):
    mib = (ctypes.c_int * len(keys))(*keys)
    buffer = ctypes.create_string_buffer(capacity)
    size = ctypes.c_size_t(capacity)
    if libc.sysctl(mib, len(keys), buffer, ctypes.byref(size), None, 0) != 0:
        raise OSError(ctypes.get_errno(), 'process sysctl failed')
    return buffer.raw[:size.value]


def _parse_procargs(data):
    """KERN_PROCARGS2: native int argc, executable, NUL padding, argv, env.

    Count argv strings rather than splitting the entire buffer: empty arguments
    are meaningful, and environment entries must never enter command matching.
    """
    if len(data) < 4:
        raise ValueError('missing procargs argc')
    argc, = struct.unpack_from('=i', data)
    if argc < 0:
        raise ValueError('invalid procargs argc')
    if argc == 0:
        return ''
    offset = data.find(b'\0', 4)
    if offset < 0:
        raise ValueError('unterminated procargs executable')
    while offset < len(data) and data[offset] == 0:
        offset += 1
    argv = []
    for _ in range(argc):
        end = data.find(b'\0', offset)
        if end < 0:
            raise ValueError('truncated procargs argv')
        argv.append(os.fsdecode(data[offset:end]))
        offset = end + 1
    return ' '.join(argv)


def list_processes() -> dict[int, tuple[int, str, str]]:
    """Return pid -> (ppid, Z/non-Z state, argv command), entirely in-process."""
    proc, libc = _libraries()
    count = proc.proc_listallpids(None, 0)
    if count <= 0:
        raise OSError(ctypes.get_errno(), 'cannot enumerate processes')
    capacity = count + 32
    while True:
        pids = (ctypes.c_int * capacity)()
        count = proc.proc_listallpids(pids, ctypes.sizeof(pids))
        if count <= 0:
            raise OSError(ctypes.get_errno(), 'cannot enumerate processes')
        if count < capacity:
            break
        capacity *= 2  # Process creation may outgrow the initial count.
    argmax, = struct.unpack('=i', _sysctl(libc, [_CTL_KERN, _KERN_ARGMAX], 4))
    if argmax <= 0:
        raise OSError('invalid kernel argument limit')
    rows = {}
    for pid in pids[:count]:
        if pid <= 0:
            continue
        info = ctypes.create_string_buffer(_BSDINFO_SIZE)
        if proc.proc_pidinfo(pid, _PROC_PIDTBSDINFO, 0, info, len(info)) != len(info):
            # Darwin's arg=1 requests the zombie list (arg=0 finds live PIDs).
            if proc.proc_pidinfo(pid, _PROC_PIDTBSDINFO, 1, info, len(info)) != len(info):
                # No readable ppid: skip. This can miss an inaccessible branch.
                continue
        status, = struct.unpack_from('=I', info, 4)
        parent, = struct.unpack_from('=I', info, 16)
        try:
            command = _parse_procargs(_sysctl(libc, [_CTL_KERN, _KERN_PROCARGS2, pid], argmax))
        except (OSError, ValueError):
            # Known ppid: retain the link with empty command (foreign/gone PID).
            # Errs toward missing command matches, but preserves descendant links;
            # chain only seeks its own descendants/helper, all owned by our uid.
            command = ''
        rows[pid] = (parent, 'Z' if status == _SZOMB else 'S', command)
    return rows
