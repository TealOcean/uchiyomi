"""App recogniser port: ocrCore.ts:15-19,112-166 (BGR, quarter turn, greedy CTC)."""
import math
import os

import numpy as np
from PIL import Image

from .. import fetch


def _crop(image):
    # ocrCore.ts:112-117; worker's quarter turn converts vertical text to a horizontal line.
    image = image.convert("RGB")
    if image.height / max(1, image.width) >= 1.5:
        image = image.transpose(Image.Transpose.ROTATE_90)
    width = max(1, min(math.ceil(48 * image.width / max(1, image.height)), 48 * 40))
    image = image.resize((width, 48), Image.Resampling.LANCZOS)
    return np.asarray(image, dtype=np.float32)[:, :, ::-1].transpose(2, 0, 1) / 127.5 - 1


class Adapter:
    name = "paddle"
    batch_size = 6

    def load(self):
        os.environ["HF_HUB_OFFLINE"] = "1"
        path = fetch.model_dir("paddle-pack")
        import onnxruntime as ort

        self.session = ort.InferenceSession(str(path / "ocr/rec.onnx"), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        lines = (path / "ocr/rec.txt").read_text().split("\n")
        if lines and lines[-1] == "":
            lines.pop()
        self.chars = ["blank", *lines, " "]  # ocrCore.ts:139-144

    def read(self, images):
        results = [""] * len(images)
        valid = [(i, _crop(im)) for i, im in enumerate(images) if min(im.size) > 3]
        valid.sort(key=lambda pair: pair[1].shape[2])
        for offset in range(0, len(valid), self.batch_size):
            chunk = valid[offset:offset + self.batch_size]
            # ocrCore.ts:118-137: zero padding is mid-grey after normalization.
            width = max(320, max(arr.shape[2] for _, arr in chunk))
            tensor = np.zeros((len(chunk), 3, 48, width), np.float32)
            for j, (_, arr) in enumerate(chunk):
                tensor[j, :, :, :arr.shape[2]] = arr
            scores = self.session.run(None, {self.input_name: tensor})[0]
            for (index, _), ids in zip(chunk, scores.argmax(-1)):
                previous = -1
                text = []
                for value in ids:
                    if value != 0 and value != previous:
                        if not 0 <= value < len(self.chars):
                            raise ValueError("recognizer class absent from pinned alphabet")
                        text.append(self.chars[value])
                    previous = value
                results[index] = "".join(text)
        return results
