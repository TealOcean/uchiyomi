"""Handle-only local Serve application; importing this module starts no runtimes."""
from __future__ import annotations

import os
from pathlib import Path
import time
from typing import Literal, TYPE_CHECKING

# Ray reads these at import time, including in replica workers.
os.environ['RAY_USAGE_STATS_ENABLED'] = '0'
os.environ['RAY_AUTH_MODE'] = 'disabled'
os.environ['RAY_ENABLE_WINDOWS_OR_OSX_CLUSTER'] = '0'

import numpy as np
from PIL import Image

from . import lama, layout, readers
from .inpaint import caption_mask, clean_window, _window
from .ray_temp import ensure_ray_temp, ray_temp_dir

if TYPE_CHECKING:
    from ray import serve

ROUTES = ('torch-mps-compiled', 'coreml-gpu-fp32')


def ray_settings(root) -> dict:
    """Pure Ray 2.61 configuration, including the normal longest socket path.

    node.py creates session_<date with microseconds>_<pid>/sockets/plasma_store.
    A new session has no suffix collisions; plasma_store is longer than raylet.
    """
    temporary = ray_temp_dir()
    # Ray chmods its own temp dir to 0777 (_private/node.py:805-807 ->
    # _common/utils.py:611-629), so it gets a child of the 0700 marked parent;
    # the parent alone carries the ownership checks.
    sessions = temporary / 'ray'
    session = f'session_2000-01-01_00-00-00_000000_{os.getpid()}'
    longest = sessions / session / 'sockets' / 'plasma_store'
    return dict(env={'RAY_USAGE_STATS_ENABLED': '0', 'RAY_ENABLE_WINDOWS_OR_OSX_CLUSTER': '0',
                     'RAY_AUTH_MODE': 'disabled',
                     'RAY_USAGE_STATS_CONFIG_PATH': str(temporary / 'usage-config.json'),
                     'RAY_TMPDIR': str(temporary)},
                init=dict(address='local', include_dashboard=False, dashboard_host='127.0.0.1',
                          _node_ip_address='127.0.0.1', _temp_dir=str(sessions),
                          _plasma_directory=str(sessions), object_spilling_directory=str(sessions),
                          log_to_driver=False),
                serve=dict(proxy_location='Disabled'), socket_bytes=len(os.fsencode(longest)))


def record_ports(temporary, info):
    """Accumulate actual Ray node/worker ports, retaining ports of retired workers."""
    temporary = Path(temporary)
    ensure_ray_temp(temporary)
    target = temporary / 'ports.txt'
    ports = {int(v) for v in target.read_text().splitlines()} if target.exists() else set()
    for key, value in info.items():
        if key.endswith('_port') and value:
            ports.add(int(value))
        elif key in {'gcs_address', 'address'} and value:
            ports.add(int(value.rsplit(':', 1)[1]))
    ports.update(info.get('worker_ports', []))
    low, high = info.get('min_worker_port', 0), info.get('max_worker_port', 0)
    if low and high:
        ports.update(range(low, high + 1))
    ports.discard(0)
    if any(not 1 <= port <= 65535 for port in ports):
        raise ValueError('invalid Ray port inventory')
    target.write_text(''.join(f'{port}\n' for port in sorted(ports)))


def update_ports(ray, root):
    """Read Ray's own local node and GCS worker records, including dead workers.

    ray.init does not expose worker range arguments in 2.61; its RayParams use
    0/0 (ephemeral). GCS WorkerTableData retains each worker's actual RPC port.
    """
    from ray._private import state, worker
    from ray.autoscaler._private.constants import AUTOSCALER_METRIC_PORT
    from ray.core.generated.gcs_pb2 import WorkerTableData
    from ray.dashboard.consts import DASHBOARD_METRIC_PORT

    node = worker._global_node
    info = dict(node.address_info)
    for name in ('node_manager_port', 'metrics_agent_port', 'runtime_env_agent_port'):
        info[name] = getattr(node, name)
    # Fixed metric listeners of the autoscaler monitor and the dashboard head
    # (44217 and 44227 by default); the node's records don't list them.
    info.update(autoscaler_metric_port=AUTOSCALER_METRIC_PORT, dashboard_metric_port=DASHBOARD_METRIC_PORT)
    params = node._ray_params
    info.update(min_worker_port=params.min_worker_port, max_worker_port=params.max_worker_port)
    info['worker_ports'] = [int(p) for p in (params.worker_port_list or '').split(',') if p]
    for row in ray.nodes():
        if row['NodeID'] == node.node_id:
            info['object_manager_port'] = row['ObjectManagerPort']
    accessor = state.state._connect_and_get_accessor()
    for record in accessor.get_worker_table():
        port = WorkerTableData.FromString(record).worker_address.port
        if port:
            info['worker_ports'].append(port)
    record_ports(ray_temp_dir(), info)


def start_ray(root):
    """Refuse overlong sockets before importing Ray or creating any session."""
    config = ray_settings(root)
    if config['socket_bytes'] > 103:
        raise ValueError(f"Ray AF_UNIX socket path is {config['socket_bytes']} bytes; macOS limit is 103 bytes")
    ensure_ray_temp(config['env']['RAY_TMPDIR'])
    os.environ.update(config['env'])
    import ray
    from ray import serve

    if ray.is_initialized():
        raise RuntimeError('chain requires its own local Ray instance')
    # Ray caches this native setting at import; changing env after import is too late.
    if ray._raylet.get_authentication_mode() != ray._raylet.AuthenticationMode.DISABLED:
        raise RuntimeError('Ray authentication was cached before import guards; use a fresh process')
    started = False
    try:
        ray.init(**config['init'])
        started = True
        update_ports(ray, root)
        serve.start(**config['serve'])
    except BaseException as error:
        try:
            if started and ray.is_initialized():
                serve.shutdown()
        except BaseException as secondary:
            error.add_note('Serve teardown failed: ' + type(secondary).__name__)
        finally:
            try:
                if started and ray.is_initialized():
                    ray.shutdown()
            except BaseException as secondary:
                error.add_note('Ray teardown failed: ' + type(secondary).__name__)
        raise
    return ray, serve


def text_regions(row):
    return [region for region in row['regions'] if region['cls'] == 'text']


def captions(row):
    bubbles = [r['box'] for r in row['regions'] if r['cls'] == 'bubble']
    result = []
    for region in text_regions(row):
        x0, y0, x1, y1 = region['box']
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        if not any(left <= cx < right and top <= cy < bottom for left, top, right, bottom in bubbles):
            result.append(region)
    return result


class LayoutStage:
    def __init__(self, route):
        self.predict = layout.get_runner(route)

    def __call__(self, path):
        start = time.perf_counter()
        with Image.open(path) as image:
            tensor, resized = layout.preprocess(image)
            regions = layout.postprocess(*self.predict(tensor), image.size, resized)
            row = dict(W=image.width, H=image.height, regions=regions)
        return row, time.perf_counter() - start


class ReaderStage:
    def __init__(self, name):
        self.reader = readers.get(name)
        self.reader.load()

    def __call__(self, path, row):
        start = time.perf_counter()
        regions = text_regions(row)
        with Image.open(path) as page:
            size = self.reader.batch_size
            for offset in range(0, len(regions), size):
                crops = [page.crop(r['box']).convert('RGB') for r in regions[offset:offset + size]]
                self.reader.read(crops)  # Discard copyrighted readings.
        return dict(read_s=time.perf_counter() - start, n_text=len(regions))


class CleanStage:
    def __init__(self):
        self.runner = lama.load()

    def __call__(self, path, row):
        start = time.perf_counter()
        selected = captions(row)
        tiers = {}
        with Image.open(path) as page:
            image = np.array(page.convert('RGB'))
        for region in selected:
            mask = caption_mask(row, region['box'], row['W'], row['H'])
            if not mask.any():
                tiers['none'] = tiers.get('none', 0) + 1
                continue
            x0, y0, x1, y1 = _window(row, region['box'], mask)
            tier, _ = clean_window(image[y0:y1, x0:x1], mask[y0:y1, x0:x1], lambda: self.runner)
            tiers[tier] = tiers.get(tier, 0) + 1
        return dict(clean_s=time.perf_counter() - start, n_captions=len(selected), tiers=tiers)


class PageStage:
    def __init__(self, layout_handle, reader_handle, clean_handle):
        self.layout, self.reader, self.clean = layout_handle, reader_handle, clean_handle

    async def __call__(self, path):
        row, layout_s = await self.layout.remote(path)
        read = await self.reader.remote(path, row)
        clean = await self.clean.remote(path, row)
        return dict(layout_s=layout_s, **read, **clean)


def build(reader: str, idle_s: int,
          route: Literal['torch-mps-compiled', 'coreml-gpu-fp32']) -> serve.Application:
    if route not in ROUTES or reader not in readers.NAMES or idle_s < 0:
        raise ValueError('invalid chain route, reader or idle time')
    from ray import serve

    options = dict(autoscaling_config=dict(min_replicas=0, max_replicas=1, initial_replicas=0,
                   downscale_to_zero_delay_s=idle_s), max_ongoing_requests=1,
                   ray_actor_options={'num_cpus': 1})
    layout_app = serve.deployment(name='layout', **options)(LayoutStage).bind(route)
    reader_app = serve.deployment(name='reader', **options)(ReaderStage).bind(reader)
    clean_app = serve.deployment(name='lama', **options)(CleanStage).bind()
    # Ingress must also release, otherwise wait_cold would always see its process.
    return serve.deployment(name='page', **options)(PageStage).bind(layout_app, reader_app, clean_app)
