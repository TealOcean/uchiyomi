"""Controller-only Ray/Serve lifecycle inspection: run via bench.sh ray_probe.

No application or model is loaded. Home inspection lists entry names only.
"""
import ipaddress
import json
import os
from pathlib import Path
import subprocess

from .fetch import bench_root
from .ray_temp import ray_temp_dir
from .serve_app import start_ray, update_ports

PS = ['ps', '-axo', 'pid=,ppid=,stat=,command=']


def parse_processes(output):
    rows = {}
    for line in output.splitlines():
        if not line.strip():
            continue
        fields = line.split(None, 3)
        if len(fields) != 4:
            raise ValueError('malformed ps row')
        pid, parent = map(int, fields[:2])
        if pid <= 0 or parent < 0 or pid in rows:
            raise ValueError('invalid ps process ID')
        rows[pid] = (parent, fields[2], fields[3])
    return rows


def descendants(rows, driver):
    found, pending = set(), [driver]
    children = {}
    for pid, (parent, _, _) in rows.items():
        children.setdefault(parent, []).append(pid)
    while pending:
        for pid in children.get(pending.pop(), []):
            if pid != driver and pid not in found:
                found.add(pid)
                pending.append(pid)
    return found


def parse_lsof(output):
    sockets = []
    for line in output.splitlines():
        fields = line.split()
        if not fields or fields[:2] == ['COMMAND', 'PID']:
            continue
        try:
            if len(fields) < 9 or int(fields[1]) <= 0:
                raise ValueError('missing lsof columns')
            proto_index = next(i for i, value in enumerate(fields) if value in {'TCP', 'UDP'})
            protocol = fields[proto_index]
            address = fields[proto_index + 1].split('->', 1)[0]
            host, port = address.rsplit(':', 1)
            host = host.strip('[]')
            port = int(port)
            if not 1 <= port <= 65535:
                raise ValueError('invalid port')
            # Resolve no names: -nP should produce a numeric address or wildcard.
            loopback = host != '*' and ipaddress.ip_address(host).is_loopback
        except (StopIteration, IndexError, ValueError) as error:
            raise ValueError('malformed lsof socket row') from error
        sockets.append(dict(protocol=protocol, port=port, loopback=loopback,
                            listening=protocol == 'UDP' or '(LISTEN)' in fields))
    return sockets


def home_snapshot(home, listing=None):
    if listing is None:
        listing = lambda path: {entry.name for entry in path.iterdir()}
    home = Path(home)
    result = {}
    for label, path in (('~', home), ('~/.cache', home / '.cache'),
                        ('~/.config', home / '.config'), ('~/Library/Caches', home / 'Library/Caches')):
        try:
            result[label] = set(listing(path))
        except FileNotFoundError:
            result[label] = set()
    return result


def new_names(before, after):
    return {label: sorted(names - before.get(label, set())) for label, names in after.items()
            if names - before.get(label, set())}


def verdict(sockets, remaining_ports, survivors, ray_appeared, added_names):
    failures = []
    for socket in sockets:
        if socket['listening'] and not socket['loopback']:
            failures.append(f"non-loopback {socket['protocol']} listener on {socket['port']}")
    for port, output in remaining_ports.items():
        if any(socket['listening'] for socket in parse_lsof(output)):
            failures.append(f'recorded port {port} still listens')
    if survivors:
        failures.append('descendants still alive: ' + ','.join(map(str, sorted(survivors))))
    if ray_appeared:
        failures.append('~/.ray appeared')
    if added_names:
        failures.append('new home entries: ' + json.dumps(added_names, sort_keys=True))
    return failures


def run_command(args):
    # Keep the inspection process itself out of its own ps snapshot.
    with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as process:
        try:
            output, error = process.communicate(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()  # Only our hung inspection child, never a Ray process.
            process.communicate()
            raise RuntimeError(args[0] + ' inspection timed out') from None
        empty_lsof = args[0] == 'lsof' and process.returncode == 1 and not output.strip() and not error.strip()
        if (process.returncode and not empty_lsof) or error.strip():
            raise RuntimeError(args[0] + f' inspection failed (exit {process.returncode})')
        if args[0] == 'ps':
            output = '\n'.join(line for line in output.splitlines()
                               if line.split() and line.split()[0] != str(process.pid))
        return output


def run(root, *, home=None, command=run_command):
    home = Path.home() if home is None else Path(home)
    ray_path = home / '.ray'
    existed = ray_path.exists() or ray_path.is_symlink()
    print(f'~/.ray before: {existed}')
    ray = serve = None
    recorded, sockets, ports, remaining, failures = set(), [], set(), {}, []
    before = None

    def inventory():
        rows = parse_processes(command(PS))
        if os.getpid() not in rows:
            raise ValueError('driver missing from ps snapshot')
        recorded.update(descendants(rows, os.getpid()))
        print('driver descendants:', sorted(recorded))
        return rows

    def read_ports():
        target = ray_temp_dir() / 'ports.txt'
        output = target.read_text()
        print('ports.txt:\n' + output)
        found = {int(line) for line in output.splitlines() if line.strip()}
        if not found or any(not 1 <= port <= 65535 for port in found):
            raise ValueError('invalid or empty ports.txt')
        ports.update(found)

    try:
        before = home_snapshot(home)
        print('home names before:', json.dumps({k: sorted(v) for k, v in before.items()}, sort_keys=True))
        ray, serve = start_ray(root)
        inventory()
        args = ['lsof', '-nP', '-a', '-p', ','.join(map(str, sorted({os.getpid()} | recorded))), '-i']
        output = command(args)
        print(' '.join(args) + '\n' + output)
        sockets = parse_lsof(output)
        # Include observed sockets if node metadata omitted an ephemeral listener.
        ports.update(socket['port'] for socket in sockets if socket['listening'])
        read_ports()
    except Exception as error:
        failures.append('startup/inspection failed: ' + type(error).__name__ + ': ' + str(error))
    finally:
        if ray is not None and ray.is_initialized():
            for inspect_step in (inventory, lambda: update_ports(ray, root), read_ports):
                try:
                    inspect_step()
                except Exception as error:
                    failures.append('final inventory failed: ' + type(error).__name__)
            try:
                if ray.is_initialized():
                    serve.shutdown()
            except Exception as error:
                failures.append('Serve shutdown failed: ' + type(error).__name__)
            finally:
                try:
                    if ray.is_initialized():
                        ray.shutdown(wait_for_processes=True)
                except Exception as error:
                    failures.append('Ray shutdown failed: ' + type(error).__name__)
        for port in sorted(ports):
            args = ['lsof', '-nP', f'-iTCP:{port}', '-sTCP:LISTEN']
            try:
                remaining[port] = command(args)
                print(' '.join(args) + '\n' + remaining[port])
            except Exception as error:
                failures.append(f'port {port} inspection failed: ' + type(error).__name__)
        try:
            rows = parse_processes(command(PS))
            if os.getpid() not in rows:
                raise ValueError('driver missing from ps snapshot')
            survivors = recorded.intersection(rows) | descendants(rows, os.getpid())
            print('descendants still alive:', sorted(survivors))
            # Include zombies: a descendant still present in ps has not disappeared.
            failures.extend(verdict(sockets, remaining, survivors, False, {}))
        except Exception as error:
            failures.append('post-shutdown inspection failed: ' + type(error).__name__)
        appeared = (ray_path.exists() or ray_path.is_symlink()) and not existed
        print(f'~/.ray after: {ray_path.exists() or ray_path.is_symlink()}')
        try:
            after = home_snapshot(home)
            print('home names after:', json.dumps({k: sorted(v) for k, v in after.items()}, sort_keys=True))
            if before is not None:
                failures.extend(verdict([], {}, set(), appeared, new_names(before, after)))
        except Exception as error:
            failures.append('home snapshot failed: ' + type(error).__name__)
    for failure in failures:
        print('FAIL:', failure)
    print('probe:', 'FAIL' if failures else 'PASS')
    return int(bool(failures))


def main():
    raise SystemExit(run(bench_root()))


if __name__ == '__main__':
    main()
