"""Export the verified layout detector to fixed-shape native Core ML packages.

Controller-run only: this traces the model. Install both models and coreml extras
and run through bench.sh so converter caches/temporary files stay in the root.
"""

from importlib import metadata
import json
import os
from pathlib import Path

from . import fetch, layout, sets


def package_path(precision: str) -> Path:
    if precision not in {"fp32", "fp16"}:
        raise ValueError("Core ML precision must be fp32 or fp16")
    return sets.private_output(fetch.bench_root() / "models" / "coreml" / f"layout-{precision}.mlpackage")


def export() -> list[Path]:
    # Validate every destination (including existing symlinks) before loading
    # any runtime or creating directories. A rerun never replaces artifacts.
    packages = [package_path(precision) for precision in ("fp32", "fp16")]
    records = [sets.private_output(path.with_suffix(".json")) for path in packages]
    for path in packages + records:
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Core ML export destination already exists: {path.name}")
    os.environ["HF_HUB_OFFLINE"] = "1"
    detector = layout._load_torch_detector(fetch.model_dir("layout-torch"))
    versions = {name: metadata.version(name) for name in ("coremltools", "torch", "rfdetr")}
    for package, record, precision in zip(packages, records, ("float32", "float16")):
        settings = dict(format="coreml", output_dir=str(package.parent), output_name=package.stem,
                        shape=(layout.SIDE, layout.SIDE), batch_size=1, dynamic_batch=False,
                        coreml_precision=precision, coreml_neural_engine=False)
        actual = Path(detector.export(**settings)).resolve()
        if actual != package or not package.is_dir():
            raise RuntimeError("RF-DETR did not write the requested Core ML package")
        record.write_text(json.dumps(dict(settings=settings, versions=versions,
                                         convert_to="mlprogram", minimum_deployment_target="iOS15",
                                         input_shape=[1, 3, layout.SIDE, layout.SIDE],
                                         output_order=["pred_boxes", "pred_logits", "pred_masks"]), indent=2) + "\n")
    return packages


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    export()


if __name__ == "__main__":
    main()
