"""Ownership checks shared by Ray startup and standard-library-only cleanup."""
import os
from pathlib import Path
import stat

MARKER = '.vision-bench-ray'


def ray_temp_dir(base=None):
    """Keep macOS socket paths short; tests supply a private synthetic base."""
    if base is not None:
        return Path(base) / f'vbench-ray-{os.getuid()}'
    return Path(os.environ.get('RAY_TMPDIR', f'/tmp/vbench-ray-{os.getuid()}'))


def check_ray_temp(temporary):
    """Return False if absent; refuse anything except our private marked folder.

    lstat is deliberate: neither a folder symlink nor a marker symlink proves
    ownership. Never resolve the candidate before checking its own directory entry.
    """
    temporary = Path(temporary)
    try:
        info = temporary.lstat()
    except FileNotFoundError:
        return False
    if not stat.S_ISDIR(info.st_mode):
        raise ValueError('refusing Ray temp: must be a directory, not a symlink or file')
    if info.st_uid != os.getuid():
        raise ValueError('refusing Ray temp: directory belongs to another uid')
    if stat.S_IMODE(info.st_mode) != 0o700:
        raise ValueError('refusing Ray temp: directory mode must be 0700')
    try:
        marker = (temporary / MARKER).lstat()
    except FileNotFoundError:
        raise ValueError(f'refusing Ray temp: missing regular {MARKER} marker') from None
    if not stat.S_ISREG(marker.st_mode):
        raise ValueError(f'refusing Ray temp: {MARKER} must be a regular file')
    return True


def ensure_ray_temp(temporary):
    temporary = Path(temporary)
    if check_ray_temp(temporary):
        return
    # No exist_ok: a directory created concurrently must be checked, not claimed.
    try:
        temporary.mkdir(mode=0o700)
    except FileExistsError:
        check_ray_temp(temporary)
        return
    # mkdir's mode is masked by the caller's umask; only adjust our new folder.
    os.chmod(temporary, 0o700, follow_symlinks=False)
    (temporary / MARKER).touch(exist_ok=False)
    check_ray_temp(temporary)
