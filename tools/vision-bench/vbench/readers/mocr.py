"""Pinned manga-ocr-ar API, with its own patch-grid preprocessing unchanged."""
import os

from .. import fetch
from ._source import source


class Adapter:
    name = "mocr-ar"
    batch_size = 32
    warmup_size = 8

    def load(self):
        os.environ["HF_HUB_OFFLINE"] = "1"
        path = fetch.model_dir("mocr-ar")
        import torch
        module = source("_vbench_mocr_infer", path / "infer.py")
        self.model = module.MangaOCR(path, device="mps")
        self.torch = torch
        torch.mps.synchronize()

    def read(self, images):
        result = self.model(images, batch_size=self.batch_size)
        self.torch.mps.synchronize()
        return result
