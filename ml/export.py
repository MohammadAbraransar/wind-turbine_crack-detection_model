"""Model export pipeline: PyTorch (.pt), ONNX (.onnx), TorchScript (.ts), and TensorRT check."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict

import onnx
import onnxruntime as ort
import torch

from ml.models import NUM_DETECTION_CLASSES, create_model


def export_model_formats(weights_path: Path, exports_dir: Path) -> Dict[str, Any]:
    """Export trained checkpoint to validated ONNX and TorchScript (and TensorRT if available)."""
    weights_path = Path(weights_path)
    exports_dir = Path(exports_dir)
    exports_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
    arch = ckpt["architecture"]
    image_size = int(ckpt["image_size"])
    num_classes = int(ckpt.get("num_classes", NUM_DETECTION_CLASSES))
    version = ckpt.get("version", "unknown")

    model = create_model(arch, image_size=image_size, num_classes=num_classes)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    dummy = torch.randn(1, 3, image_size, image_size, dtype=torch.float32)
    results: Dict[str, Any] = {
        "version": version,
        "architecture": arch,
        "pytorch_weights": str(weights_path),
        "exports": {},
    }

    # 1. ONNX Export
    onnx_path = exports_dir / f"{arch}_{version}.onnx"
    try:
        if arch == "blade_crack_unet":
            torch.onnx.export(
                model,
                dummy,
                str(onnx_path),
                input_names=["input"],
                output_names=["logits"],
                dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
                opset_version=17,
            )
        else:
            # Torchvision detection models export cleanly using list-wrapped or scripted wrapper
            class _TraceWrapper(torch.nn.Module):
                def __init__(self, det_model):
                    super().__init__()
                    self.det_model = det_model

                def forward(self, x: torch.Tensor):
                    outs = self.det_model([x[0]])
                    o = outs[0]
                    return o["boxes"], o["labels"], o["scores"]

            wrapper = _TraceWrapper(model)
            torch.onnx.export(
                wrapper,
                dummy,
                str(onnx_path),
                input_names=["image"],
                output_names=["boxes", "labels", "scores"],
                opset_version=17,
            )
        onnx_model = onnx.load(str(onnx_path))
        onnx.checker.check_model(onnx_model)
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        _ = sess.run(None, {sess.get_inputs()[0].name: dummy.numpy()})
        results["exports"]["onnx"] = {"status": "exported", "path": str(onnx_path)}
    except Exception as exc:
        results["exports"]["onnx"] = {"status": "failed", "error": str(exc)}

    # 2. TorchScript Export (for U-Net or scripted inference)
    ts_path = exports_dir / f"{arch}_{version}.ts"
    try:
        scripted = torch.jit.script(model)
        scripted.save(str(ts_path))
        results["exports"]["torchscript"] = {"status": "exported", "path": str(ts_path)}
    except Exception as exc:
        results["exports"]["torchscript"] = {"status": "failed", "error": str(exc)}

    # 3. TensorRT check (requires NVIDIA trtexec on external GPU machine)
    trtexec = shutil.which("trtexec")
    if trtexec and results["exports"].get("onnx", {}).get("status") == "exported":
        engine_path = exports_dir / f"{arch}_{version}.engine"
        try:
            subprocess.run(
                [trtexec, f"--onnx={onnx_path}", f"--saveEngine={engine_path}", "--fp16"],
                check=True,
                capture_output=True,
                text=True,
                timeout=300,
            )
            results["exports"]["tensorrt"] = {"status": "exported", "path": str(engine_path)}
        except Exception as exc:
            results["exports"]["tensorrt"] = {"status": "failed", "error": str(exc)}
    else:
        results["exports"]["tensorrt"] = {
            "status": "unavailable",
            "reason": "trtexec not found on this host (run on External GPU Machine with TensorRT installed).",
        }

    (exports_dir / f"export_manifest_{version}.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Export trained model to ONNX/TorchScript/TensorRT.")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--exports-dir", required=True)
    args = parser.parse_args()
    print(json.dumps(export_model_formats(Path(args.weights), Path(args.exports_dir)), indent=2))


if __name__ == "__main__":
    main()
