"""导出总体胶路滑窗掩膜 ONNX 并写入推理模式元数据。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from algo.net.unet import load_unet  # noqa: E402


class _ProbabilityExport(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.model(image))


def main() -> int:
    parser = argparse.ArgumentParser(description="导出总体胶路掩膜 ONNX")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--input-size", type=int, default=512)
    parser.add_argument("--stride", type=int, default=384)
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--max-abs-diff", type=float, default=1e-3)
    args = parser.parse_args()

    import onnx
    import onnxruntime as ort

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model = load_unet(args.checkpoint, map_location="cpu").eval()
    wrapper = _ProbabilityExport(model).eval()
    dummy = torch.linspace(
        0.0,
        1.0,
        args.input_size * args.input_size,
    ).reshape(1, 1, args.input_size, args.input_size)
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (dummy,),
            str(out_path),
            input_names=["image"],
            output_names=["mask_probability"],
            opset_version=17,
            do_constant_folding=True,
            dynamic_axes=None,
            dynamo=False,
        )
    exported = onnx.load(str(out_path))
    onnx.checker.check_model(exported)
    onnx.save(exported, str(out_path))

    session = ort.InferenceSession(
        str(out_path),
        providers=["CPUExecutionProvider"],
    )
    onnx_output = session.run(
        ["mask_probability"],
        {"image": dummy.numpy()},
    )[0]
    with torch.no_grad():
        torch_output = wrapper(dummy).numpy()
    max_diff = float(np.max(np.abs(onnx_output - torch_output)))
    metadata = {
        "schema_version": 1,
        "architecture": "mobilenet_v3_small_unet",
        "task": "glue_strip_pixel_segmentation",
        "source": "synthetic",
        "acceptance_eligible": False,
        "inference_mode": "sliding_window",
        "input": {
            "name": "image",
            "shape": [1, 1, args.input_size, args.input_size],
            "dtype": "float32",
            "range": [0.0, 1.0],
            "layout": "NCHW",
        },
        "output": {
            "name": "mask_probability",
            "shape": [1, 1, args.input_size, args.input_size],
            "dtype": "float32",
            "range": [0.0, 1.0],
        },
        "window_size": args.input_size,
        "window_stride": args.stride,
        "recommended_threshold": args.threshold,
        "onnx_max_abs_diff": max_diff,
        "onnx_max_abs_diff_limit": args.max_abs_diff,
    }
    (out_path.parent / "mask-model.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[route-mask-onnx] {out_path}")
    print(f"[route-mask-onnx] max|torch-onnx|={max_diff:.3e}")
    return 0 if max_diff <= args.max_abs_diff else 1


if __name__ == "__main__":
    raise SystemExit(main())
