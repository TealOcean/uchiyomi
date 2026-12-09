from contextlib import contextmanager
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest


def test_network_state_dict_keys_match_reference_architecture_without_weights():
    from vbench.lama import _network

    class Module:
        def state_dict(self):
            result = {}
            for name, child in vars(self).items():
                if isinstance(child, Module):
                    result.update({f'{name}.{key}': value for key, value in child.state_dict().items()})
            return result

    class Sequential(Module):
        def __init__(self, *layers):
            self.__dict__.update({str(i): layer for i, layer in enumerate(layers)})

    class Conv(Module):
        def __init__(self, cin, cout, kernel, *args, bias=True, **kwargs):
            self.bias = bias
        def state_dict(self):
            return dict.fromkeys(['weight', 'bias'] if self.bias else ['weight'])

    class BatchNorm(Module):
        def __init__(self, *args):
            pass
        def state_dict(self):
            return dict.fromkeys(['weight', 'bias', 'running_mean', 'running_var', 'num_batches_tracked'])

    class Empty(Module):
        def __init__(self, *args):
            pass

    nn = SimpleNamespace(Module=Module, Sequential=Sequential, Conv2d=Conv, ConvTranspose2d=Conv,
                         BatchNorm2d=BatchNorm, ReLU=Empty, Identity=Empty,
                         ReflectionPad2d=Empty, Sigmoid=Empty, functional=SimpleNamespace())
    actual = set(_network(SimpleNamespace(nn=nn)).state_dict())
    expected = set()
    def bn(prefix):
        expected.update(prefix + '.' + k for k in ['weight', 'bias', 'running_mean',
                                                  'running_var', 'num_batches_tracked'])
    def ffc(prefix, global_input, global_output):
        expected.add(prefix + '.ffc.convl2l.weight')
        bn(prefix + '.bn_l')
        if global_output:
            expected.add(prefix + '.ffc.convl2g.weight')
            bn(prefix + '.bn_g')
        if global_input:
            expected.add(prefix + '.ffc.convg2l.weight')
            expected.update(prefix + '.ffc.convg2g.' + k for k in
                            ['conv1.0.weight', 'fu.conv_layer.weight', 'conv2.weight'])
            bn(prefix + '.ffc.convg2g.conv1.1')
            bn(prefix + '.ffc.convg2g.fu.bn')
    for i in range(1, 5):
        ffc(f'model.{i}', False, i == 4)
    for i in range(5, 23):
        for conv in ['conv1', 'conv2']:
            ffc(f'model.{i}.{conv}', True, True)
    for i in [24, 27, 30]:
        expected.update([f'model.{i}.weight', f'model.{i}.bias'])
        bn(f'model.{i+1}')
    expected.update(['model.34.weight', 'model.34.bias'])
    assert actual == expected
    assert len(actual) == 989  # 30 downsampling + 36*26 residual + 21 upsampling + 2 output


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    from vbench import lama
    observed = SimpleNamespace(verified=False, loaded=False, no_grad=False, calls=[], syncs=0,
                               available=True, broken=False)
    def model_dir(name):
        assert name == 'lama'
        observed.verified = True
        return tmp_path
    monkeypatch.setattr(lama.fetch, 'model_dir', model_dir)

    class Tensor:
        def __init__(self, array):
            self.array = array
        def to(self, device, dtype):
            assert device == 'mps' and dtype == np.float32
            return self
        def __getitem__(self, key):
            return Tensor(self.array[key])
        def cpu(self):
            return self
        def numpy(self):
            return self.array

    class Network:
        def load_state_dict(self, state, strict):
            assert strict is True and observed.verified and state == {'sentinel': 1}
            if observed.broken:
                raise RuntimeError('strict state mismatch')
            observed.loaded = True
        def to(self, device, dtype):
            assert device == 'mps' and dtype == np.float32 and observed.loaded
            return self
        def eval(self):
            return self
        def __call__(self, image, mask):
            assert observed.no_grad
            assert image.array.dtype == mask.array.dtype == np.float32
            observed.calls.append((image.array.copy(), mask.array.copy()))
            return Tensor(np.full_like(image.array, .8))

    def load_file(path, device):
        assert observed.verified and Path(path) == tmp_path / 'lama-manga.safetensors'
        assert device == 'cpu'
        return {'sentinel': 1}

    @contextmanager
    def no_grad():
        observed.no_grad = True
        try:
            yield
        finally:
            observed.no_grad = False

    def sync():
        observed.syncs += 1
    torch = SimpleNamespace(from_numpy=Tensor, float32=np.float32, no_grad=no_grad,
                            backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: observed.available)),
                            mps=SimpleNamespace(synchronize=sync))
    monkeypatch.setitem(sys.modules, 'torch', torch)
    monkeypatch.setitem(sys.modules, 'safetensors.torch', SimpleNamespace(load_file=load_file))
    monkeypatch.setattr(lama, '_network', lambda runtime: Network())
    return observed


def test_strict_verified_mps_float32_no_grad_padding_and_mask_preservation(runtime):
    from vbench.lama import load
    runner = load()
    image = np.arange(13 * 17 * 3, dtype=np.uint8).reshape(13, 17, 3)
    mask = np.zeros((13, 17), bool)
    mask[2:7, 3:8] = True
    actual = runner(image, mask)
    source, supplied_mask = runtime.calls[0]
    expected = np.pad(image.astype(np.float32) / 255, ((0, 3), (0, 7), (0, 0)), mode='reflect')
    np.testing.assert_array_equal(source, expected.transpose(2, 0, 1)[None])
    np.testing.assert_array_equal(supplied_mask[0, 0, :13, :17], mask)
    assert not supplied_mask[0, 0, 13:, :].any() and not supplied_mask[0, 0, :, 17:].any()
    np.testing.assert_array_equal(actual[~mask], image[~mask])
    np.testing.assert_array_equal(actual[mask], 204)
    assert runtime.syncs >= 2 and not runtime.no_grad


def test_loader_refuses_missing_mps_and_strict_mismatch(runtime):
    from vbench.lama import load
    runtime.available = False
    with pytest.raises(RuntimeError, match='MPS'):
        load()
    runtime.available, runtime.broken = True, True
    with pytest.raises(RuntimeError, match='strict state mismatch'):
        load()


def test_empty_mask_avoids_forward_and_tiny_windows_are_reflect_padded(runtime):
    from vbench.lama import load
    runner = load()
    image = np.full((1, 2, 3), 80, np.uint8)
    np.testing.assert_array_equal(runner(image, np.zeros((1, 2), bool)), image)
    assert runtime.calls == []
    actual = runner(image, np.ones((1, 2), bool))
    assert actual.shape == image.shape and runtime.calls[0][0].shape == (1, 3, 8, 8)
