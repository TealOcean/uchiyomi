"""Verified layout inference. Model runtimes are imported only inside runners."""

import argparse
from importlib import metadata
import json
from math import isqrt
from pathlib import Path
import time
from typing import Literal

import numpy as np
from PIL import Image

from . import fetch, rle, sets

CLASSES = ("text", "onomatopoeia", "bubble", "panel")
THRESHOLDS = (.25, .3, .5, .4)
SIDE = 1920
BACKENDS = ("onnx-coreml", "onnx-cpu", "torch-mps", "torch-mps-compiled", "torch-mps-compiled-fp16",
            "coreml-gpu-fp32", "coreml-gpu-fp16", "coreml-all-fp16")


def preprocess(image: Image.Image) -> tuple[np.ndarray, tuple[int, int]]:
    width, height = image.size
    scale = SIDE / max(width, height)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    canvas = Image.new("RGB", (SIDE, SIDE), "white")
    canvas.paste(image.convert("RGB").resize(size, Image.Resampling.BILINEAR), (0, 0))
    tensor = np.asarray(canvas, dtype=np.float32) / 255
    tensor -= np.array([.485, .456, .406], dtype=np.float32)
    tensor /= np.array([.229, .224, .225], dtype=np.float32)
    return np.ascontiguousarray(tensor.transpose(2, 0, 1)[None]), size


def postprocess(boxes, logits, masks, page_size, resized) -> list[dict]:
    boxes, logits, masks = np.asarray(boxes)[0], np.asarray(logits)[0], np.asarray(masks)[0]
    if (boxes.ndim != 2 or boxes.shape[1] != 4 or logits.shape != (len(boxes), 5)
            or masks.ndim != 3 or len(masks) != len(boxes)):
        raise ValueError("unexpected layout output shapes")
    # The fifth logit is unused. Preserve RF-DETR's top query/class pairs,
    # rather than argmax: one query can legitimately match two classes.
    scores = 1 / (1 + np.exp(-np.clip(logits[:, :4], -80, 80)))
    indices = np.argsort(-scores.ravel(), kind="stable")[:160]
    width, height = page_size
    rw, rh = resized
    result = []
    for index in indices:
        query, cls = divmod(int(index), 4)
        score = float(scores[query, cls])
        if score < THRESHOLDS[cls]:
            continue
        cx, cy, w, h = boxes[query]
        box = [(cx - w/2) * SIDE * width/rw, (cy - h/2) * SIDE * height/rh,
               (cx + w/2) * SIDE * width/rw, (cy + h/2) * SIDE * height/rh]
        box = [float(np.clip(value, 0, limit)) for value, limit in zip(box, [width, height, width, height])]
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        # Crop logits in their own grid before bilinear scaling to page pixels.
        mh, mw = masks.shape[1:]
        mask = Image.fromarray(masks[query].astype(np.float32))
        mask = mask.resize((width, height), Image.Resampling.BILINEAR,
                           box=(0, 0, mw * rw/SIDE, mh * rh/SIDE))
        result.append(dict(cls=CLASSES[cls], score=score, box=box,
                           mask_rle=rle.encode(np.asarray(mask) > 0)))
    return result


def _onnx_runner(path: Path, coreml: bool):
    import onnxruntime as ort

    provider = "CoreMLExecutionProvider" if coreml else "CPUExecutionProvider"
    if provider not in ort.get_available_providers():
        raise RuntimeError(f"required provider unavailable: {provider}")
    options = [{}]
    if coreml:
        cache = fetch.bench_root() / "coreml-cache"
        cache.mkdir(parents=True, exist_ok=True)
        # MLProgram, as the assessment measured (4.7 GB peak); the default NeuralNetwork format peaked at 48.7 GB.
        options = [dict(ModelFormat="MLProgram", MLComputeUnits="ALL", ModelCacheDirectory=str(cache))]
    session = ort.InferenceSession(str(path / "model.onnx"), providers=[provider], provider_options=options)
    input_name = session.get_inputs()[0].name
    return lambda tensor: session.run(["dets", "labels", "masks"], {input_name: tensor})


def _load_torch_detector(path: Path):
    """Construct once from verified offline safetensors for inference or export."""
    if metadata.version("rfdetr") != "1.13.1":
        raise RuntimeError("layout inference requires rfdetr==1.13.1")
    import torch
    from rfdetr import RFDETRSeg2XLarge
    from safetensors.torch import load_file

    config = json.loads((path / "config.json").read_text())
    if (config["architecture"] != "RFDETRSeg2XLarge" or config["rfdetr_version"] != "1.7.0"
            or config["resolution"] != SIDE or config["num_select"] != 160
            or config["classes"] != {str(i): name for i, name in enumerate(CLASSES)}):
        raise NotImplementedError("unsupported layout checkpoint configuration; no model port is attempted")
    if not torch.backends.mps.is_available():
        raise RuntimeError("torch-mps requires the MPS backend")
    state = load_file(str(path / "model.safetensors"), device="cpu")
    positions = [v for k, v in state.items() if k.endswith("embeddings.position_embeddings")]
    if len(positions) != 1 or len(positions[0].shape) != 3:
        raise NotImplementedError("checkpoint lacks the RF-DETR positional embedding; no model port is attempted")
    tokens = positions[0].shape[1] - 1  # exclude the class token
    grid = isqrt(max(0, tokens))
    if grid < 1 or grid * grid != tokens:
        raise NotImplementedError("checkpoint positional embedding is not a square grid")
    # Training version 1.7.0 is distinct from the pinned runtime version 1.13.1.
    # pretrain_weights=None avoids .pth download/loading.
    # This variant's windowed backbone uses local config and patch_size=12,
    # which disables DINOv2 pretrained-weight downloads in its constructor.
    detector = RFDETRSeg2XLarge(pretrain_weights=None, device="mps", num_classes=4,
                                resolution=SIDE, positional_encoding_size=grid, num_select=160)
    network = detector.model.model
    # 1.13.1 adds this deterministic schema buffer to every LWDETR. The 1.7.0
    # segmentation checkpoint predates it; there are no keypoints in this config.
    # No learned key is renamed, dropped or filled; all still load strictly.
    if "_kp_active_mask" not in state:
        state = {**state, "_kp_active_mask": torch.zeros((0, 0), dtype=torch.bool)}
    network.load_state_dict(state, strict=True)
    detector.model.model = network.to("mps").eval()
    torch.mps.synchronize()
    return detector


def _torch_runner(path: Path, *, compiled: bool = False, fp16: bool = False):
    detector = _load_torch_detector(path)
    import torch

    network = detector.model.model
    forward = network
    if compiled:
        compile_start = time.perf_counter()
        dtype = torch.float16 if fp16 else torch.float32
        predictor = detector.inference(compile=True, batch_size=1, dtype=dtype, compile_backend="inductor")
        # Pinned 1.13.1 internal adapter: context.run returns raw dict outputs;
        # public predict() would preprocess and decode them a second time.
        forward = predictor._prediction_context().run

    def predict(tensor):
        with torch.inference_mode():
            inputs = (torch.from_numpy(tensor).to("mps", dtype=dtype) if compiled
                      else torch.from_numpy(tensor).to("mps"))
            output = forward(inputs)
            torch.mps.synchronize()
            return tuple(output[key].detach().cpu().numpy().astype(np.float32, copy=False)
                         for key in ("pred_boxes", "pred_logits", "pred_masks"))
    predict.compile_s = 0.
    if compiled:
        # Exercise the exact input/adapter path under inference_mode, completing
        # lazy compilation and MPS work before any page's infer_s starts.
        predict(np.zeros((1, 3, SIDE, SIDE), dtype=np.float32))
        predict.compile_s = time.perf_counter() - compile_start
    return predict


def _coreml_runner(path: Path, *, all_units: bool = False):
    import coremltools as ct

    start = time.perf_counter()
    units = ct.ComputeUnit.ALL if all_units else ct.ComputeUnit.CPU_AND_GPU
    session = ct.models.MLModel(str(path), compute_units=units)
    spec = session.get_spec()
    if len(spec.description.input) != 1 or len(spec.description.output) != 3:
        raise ValueError("unexpected layout Core ML tensor interface")
    input_name = spec.description.input[0].name
    # Native RF-DETR keeps boxes/logits/masks in this spec order, but the
    # converter generates their names. Prediction dict order is unrelated.
    output_names = [item.name for item in spec.description.output]

    def predict(tensor):
        output = session.predict({input_name: tensor})
        return tuple(np.asarray(output[name], dtype=np.float32) for name in output_names)

    # MLModel construction loads/compiles synchronously; no per-page compile
    # or extra model warm-up is charged here. Includes spec inspection.
    predict.compile_s = time.perf_counter() - start
    return predict


def get_runner(model):
    """Construct the shared per-page runner for benchmarks and Serve replicas."""
    if model not in BACKENDS:
        raise ValueError("unknown layout backend")
    is_torch = model.startswith("torch-mps")
    if model.startswith("coreml-"):
        from .coreml_export import package_path
        path = package_path("fp32" if model.endswith("-fp32") else "fp16")
        if not path.is_dir():
            raise FileNotFoundError("Core ML package missing; run vbench.coreml_export first")
        runner = _coreml_runner(path, all_units=model == "coreml-all-fp16")
    else:
        path = fetch.model_dir("layout-torch" if is_torch else "layout-onnx")
        if model in {"torch-mps-compiled", "torch-mps-compiled-fp16"}:
            runner = _torch_runner(path, compiled=True, fp16=model.endswith("-fp16"))
        else:
            runner = _torch_runner(path) if is_torch else _onnx_runner(path, model == "onnx-coreml")
    return runner


def run(model: Literal["onnx-coreml", "onnx-cpu", "torch-mps", "torch-mps-compiled", "torch-mps-compiled-fp16",
                       "coreml-gpu-fp32", "coreml-gpu-fp16", "coreml-all-fp16"],
        pages: list[Path], out: Path):
    if model not in BACKENDS:
        raise ValueError("unknown layout backend")
    out = sets.private_output(out)
    pages = [Path(p) for p in pages]
    if len({p.name for p in pages}) != len(pages):
        raise ValueError("page basenames must be unique")
    start = time.perf_counter()
    runner = get_runner(model)
    load_s = time.perf_counter() - start
    compile_s = getattr(runner, "compile_s", 0.)
    out.mkdir(parents=True, exist_ok=True)
    target = out / f"layout-{model}.jsonl"
    temporary = sets._inside(out, target.name + ".tmp")
    with temporary.open("w") as stream:
        for page in pages:
            with Image.open(page) as image:
                width, height = image.size
                start = time.perf_counter()
                tensor, resized = preprocess(image)
                outputs = runner(tensor)
                regions = postprocess(*outputs, (width, height), resized)
                infer_s = time.perf_counter() - start
            row = dict(page=page.name, W=width, H=height, load_s=load_s, compile_s=compile_s,
                       infer_s=infer_s, regions=regions)
            stream.write(json.dumps(row) + "\n")
            stream.flush()
    temporary.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=BACKENDS)
    parser.add_argument("pages", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    extensions = {".jpg", ".jpeg", ".png", ".webp", ".avif", ".tif", ".tiff"}
    pages = sorted(p for p in args.pages.iterdir() if p.is_file() and p.suffix.lower() in extensions)
    run(args.model, pages, args.out)


if __name__ == "__main__":
    main()
