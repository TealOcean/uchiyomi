"""Reader interface and lazy adapter selection; no runtime imports here."""
from importlib import import_module
import os
from typing import Protocol

from PIL import Image

# fetch.py imports the Hub library; establish offline mode before any adapter can import fetch.
os.environ["HF_HUB_OFFLINE"] = "1"

NAMES = ("paddle", "mocr-ar", "baberu", "hayai", "qwen")


class Reader(Protocol):
    name: str
    batch_size: int

    def load(self) -> None: ...

    def read(self, images: list[Image.Image]) -> list[str]: ...


def get(name: str) -> Reader:
    if name not in NAMES:
        raise ValueError("unknown reader")
    module = "mocr" if name == "mocr-ar" else name
    return import_module(f".{module}", __name__).Adapter()
