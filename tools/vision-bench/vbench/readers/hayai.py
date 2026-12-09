"""Reviewed local Hayai reader only; no detector, Hub code loading, or compilation."""
import os
import sys

from .. import fetch
from ._source import package, source


def check_loading_info(info):
    """Refuse a checkpoint that leaves weights missing or misshaped; report extra checkpoint keys."""
    bad = {k: list(info.get(k) or []) for k in ("missing_keys", "mismatched_keys")}
    if any(bad.values()):
        raise RuntimeError(f"hayai checkpoint does not match the code: {bad}")
    unexpected = list(info.get("unexpected_keys") or [])
    if unexpected:
        print(f"hayai: {len(unexpected)} unexpected checkpoint keys: {unexpected[:20]}", file=sys.stderr)


class Adapter:
    name = "hayai"
    batch_size = 32

    def load(self):
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HAYAI_DISABLE_COMPILE"] = "1"
        path = fetch.model_dir("hayai")
        vision_path = fetch.model_dir("siglip2-config")
        import torch
        from transformers import Siglip2VisionConfig

        self.torch = torch
        # A private package permits the pinned relative import without modifying sys.path.
        name = "_vbench_hayai"
        package(name, path)
        configuration = source(name + ".configuration_hayai", path / "configuration_hayai.py")
        modeling = source(name + ".modeling_hayai", path / "modeling_hayai.py")
        processing = source(name + ".processing_hayai", path / "processing_hayai.py")
        config = configuration.HayaiConfig.from_pretrained(path, local_files_only=True)
        vision = Siglip2VisionConfig.from_pretrained(vision_path, local_files_only=True)
        config.vision_config = vision.to_dict()  # Prevent modeling_hayai.py:3199's Hub fallback.
        # modeling_hayai.py:3266-3269 hands the (model, info) pair to its sanitiser, which skips anything without a
        # decoder; run it on the model here. The pinned load_state_dict is strict=False (:3300), so check the keys.
        model, info = modeling.HayaiModel.from_pretrained(
            path, config=config, local_files_only=True, use_safetensors=True, output_loading_info=True)
        check_loading_info(info)
        modeling.HayaiModel._sanitize_special_modules(model)
        self.model = model.to("mps").eval()
        # The pinned method drops local_files_only internally; HF_HUB_OFFLINE above also guards its children.
        self.processor = processing.HayaiProcessor.from_pretrained(
            path, local_files_only=True, trust_remote_code=False)
        torch.mps.synchronize()

    def read(self, images):
        # ocr() restores invalid_indices to empty strings and uses the model's own preprocessor/generator.
        with self.torch.inference_mode():
            result = self.model.ocr(images, self.processor, batch_size=self.batch_size, use_cuda_graph=False)
        self.torch.mps.synchronize()
        return result
