"""LaMa inference following https://github.com/advimman/lama (Apache-2.0).

Modified from that structure: a compact re-implementation of the
FFCResNetGenerator inference path only, key names matched to
lama-manga.safetensors, no training code. Ported from the controller's
assessment network. Runtime imports occur only when loading the runner.
"""

import numpy as np

from . import fetch


def _network(torch):
    """Construct the assessment's network without changing checkpoint key names."""
    nn = torch.nn

    class FourierUnit(nn.Module):
        def __init__(self, cin, cout):
            super().__init__()
            self.conv_layer = nn.Conv2d(cin * 2, cout * 2, 1, bias=False)
            self.bn = nn.BatchNorm2d(cout * 2)
            self.relu = nn.ReLU(True)

        def forward(self, x):
            b, c, h, w = x.shape
            f = torch.fft.rfftn(x.float(), dim=(-2, -1), norm='ortho')
            f = torch.stack((f.real, f.imag), -1).permute(0, 1, 4, 2, 3).reshape(b, -1, h, w // 2 + 1)
            f = self.relu(self.bn(self.conv_layer(f)))
            f = f.view(b, -1, 2, h, w // 2 + 1).permute(0, 1, 3, 4, 2).contiguous()
            return torch.fft.irfftn(torch.complex(f[..., 0], f[..., 1]), s=(h, w),
                                    dim=(-2, -1), norm='ortho')

    class SpectralTransform(nn.Module):
        def __init__(self, cin, cout):
            super().__init__()
            self.conv1 = nn.Sequential(nn.Conv2d(cin, cout // 2, 1, bias=False),
                                       nn.BatchNorm2d(cout // 2), nn.ReLU(True))
            self.fu = FourierUnit(cout // 2, cout // 2)
            self.conv2 = nn.Conv2d(cout // 2, cout, 1, bias=False)

        def forward(self, x):
            x = self.conv1(x)
            return self.conv2(x + self.fu(x))

    class FFC(nn.Module):
        def __init__(self, cin, cout, k, rin, rout, stride=1, pad=0):
            super().__init__()
            icg, ocg = int(cin * rin), int(cout * rout)
            icl, ocl = cin - icg, cout - ocg

            def conv(a, b):
                return nn.Conv2d(a, b, k, stride, pad, bias=False, padding_mode='reflect')

            self.convl2l = conv(icl, ocl) if icl and ocl else None
            self.convl2g = conv(icl, ocg) if icl and ocg else None
            self.convg2l = conv(icg, ocl) if icg and ocl else None
            self.convg2g = SpectralTransform(icg, ocg) if icg and ocg else None

        def forward(self, x):
            xl, xg = x if isinstance(x, tuple) else (x, 0)
            local = ((self.convl2l(xl) if self.convl2l else 0)
                     + (self.convg2l(xg) if self.convg2l else 0))
            glob = ((self.convl2g(xl) if self.convl2g else 0)
                    + (self.convg2g(xg) if self.convg2g else 0))
            return local, glob

    class FFC_BN_ACT(nn.Module):
        def __init__(self, cin, cout, k, rin, rout, stride=1, pad=0):
            super().__init__()
            self.ffc = FFC(cin, cout, k, rin, rout, stride, pad)
            ocg = int(cout * rout)
            ocl = cout - ocg
            self.bn_l = nn.BatchNorm2d(ocl) if ocl else nn.Identity()
            self.bn_g = nn.BatchNorm2d(ocg) if ocg else nn.Identity()
            self.act_l = nn.ReLU(True) if ocl else nn.Identity()
            self.act_g = nn.ReLU(True) if ocg else nn.Identity()

        def forward(self, x):
            local, glob = self.ffc(x)
            return self.act_l(self.bn_l(local)), (self.act_g(self.bn_g(glob))
                                                  if torch.is_tensor(glob) else glob)

    class ResBlock(nn.Module):
        def __init__(self, channels):
            super().__init__()
            self.conv1 = FFC_BN_ACT(channels, channels, 3, .75, .75, pad=1)
            self.conv2 = FFC_BN_ACT(channels, channels, 3, .75, .75, pad=1)

        def forward(self, x):
            local, glob = self.conv2(self.conv1(x))
            return x[0] + local, x[1] + glob

    class Concat(nn.Module):
        def forward(self, x):
            return torch.cat(x, 1)

    class Lama(nn.Module):
        def __init__(self):
            super().__init__()
            layers = [nn.ReflectionPad2d(3), FFC_BN_ACT(4, 64, 7, 0, 0),
                      FFC_BN_ACT(64, 128, 3, 0, 0, 2, 1),
                      FFC_BN_ACT(128, 256, 3, 0, 0, 2, 1),
                      FFC_BN_ACT(256, 512, 3, 0, .75, 2, 1)]
            layers += [ResBlock(512) for _ in range(18)] + [Concat()]
            for a, b in ((512, 256), (256, 128), (128, 64)):
                layers += [nn.ConvTranspose2d(a, b, 3, 2, 1, output_padding=1),
                           nn.BatchNorm2d(b), nn.ReLU(True)]
            layers += [nn.ReflectionPad2d(3), nn.Conv2d(64, 3, 7), nn.Sigmoid()]
            self.model = nn.Sequential(*layers)

        def forward(self, image, mask):
            x = torch.cat([image * (1 - mask), mask], 1)
            for i, layer in enumerate(self.model):
                x = layer(x)
                if i in (1, 2, 3):
                    x = x[0]  # Only the local tensor exists before the global branch.
            return x

    return Lama()


def load():
    """Verify and strictly load float32 safetensors on MPS; return a window runner."""
    import torch
    from safetensors.torch import load_file

    if not torch.backends.mps.is_available():
        raise RuntimeError('LaMa requires MPS')
    root = fetch.model_dir('lama')
    model = _network(torch)
    model.load_state_dict(load_file(str(root / 'lama-manga.safetensors'), device='cpu'), strict=True)
    model = model.to('mps', dtype=torch.float32).eval()

    def clean(image, mask):
        image = np.asarray(image, dtype=np.uint8)
        mask = np.asarray(mask, dtype=bool)
        if image.shape != (*mask.shape, 3) or mask.ndim != 2 or not mask.size:
            raise ValueError('invalid LaMa window/mask shape')
        if not mask.any():
            return image.copy()
        h, w = mask.shape
        ph, pw = (-h) % 8, (-w) % 8
        # NumPy reflect also handles windows smaller than the padding width.
        padded = np.pad(image.astype(np.float32) / 255, ((0, ph), (0, pw), (0, 0)), mode='reflect')
        padded_mask = np.pad(mask.astype(np.float32), ((0, ph), (0, pw)))
        it = torch.from_numpy(np.ascontiguousarray(padded.transpose(2, 0, 1)[None]))
        mt = torch.from_numpy(padded_mask[None, None])
        torch.mps.synchronize()
        with torch.no_grad():
            prediction = model(it.to('mps', dtype=torch.float32), mt.to('mps', dtype=torch.float32))
        torch.mps.synchronize()
        predicted = prediction[0, :, :h, :w].cpu().numpy().transpose(1, 2, 0)
        predicted = (predicted * 255).clip(0, 255).astype(np.uint8)
        return np.where(mask[..., None], predicted, image)

    return clean
