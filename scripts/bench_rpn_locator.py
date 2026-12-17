"""在固定验证 split 上评测并测速 RPNLocator（支持 .pt 与 .onnx）。

只评测给定 split，不接触测试集。`.onnx` 走 onnxruntime（C++ 后端），`.pt` 走 PyTorch。

用法：
    .venv\\Scripts\\python.exe scripts\\bench_rpn_locator.py `
        --config configs\\experiments\\bf2-f491-rpn.yaml `
        --manifest data\\manifest.csv `
        --split data\\splits\\bf2-f491-val.txt `
        --labels data\\labels\\roi --iters 20 `
        --json outputs\\bf2_f491_rpn_onnx_val.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from algo.config import load_config  # noqa: E402
from algo.data import (filter_records_by_ids, load_boxes, read_manifest,  # noqa: E402
                       read_split_ids)
from algo.metrics import best_iou  # noqa: E402
from algo.models import RPNLocator, build_roi_locator  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="评测并测速 RPNLocator")
    parser.add_argument("--config", default=str(ROOT / "configs" / "experiments" / "bf2-f491-rpn.yaml"))
    parser.add_argument("--manifest", default=str(ROOT / "data" / "manifest.csv"))
    parser.add_argument("--split", default=str(ROOT / "data" / "splits" / "bf2-f491-val.txt"))
    parser.add_argument("--image-root", default=str(ROOT / "data" / "raw"))
    parser.add_argument("--labels", default=str(ROOT / "data" / "labels" / "roi"))
    parser.add_argument("--weights", default=None, help="覆盖配置中的 locate.weights")
    parser.add_argument("--score-thr", type=float, default=None)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--json", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    locate = cfg.setdefault("locate", {})
    if args.weights:
        locate["weights"] = args.weights
    if args.score_thr is not None:
        locate["score_thr"] = args.score_thr
    locate.setdefault("type", "rpn")
    locator, note = build_roi_locator(cfg)
    if note or not isinstance(locator, RPNLocator):
        print(f"无法构建 RPNLocator：{note or 'locate.type 不是 rpn'}", file=sys.stderr)
        return 2

    split_ids = read_split_ids(args.split)
    records = filter_records_by_ids(read_manifest(args.manifest), split_ids)
    label_dir = Path(args.labels)
    skipped: list[str] = []
    cases: list[tuple[str, np.ndarray, np.ndarray]] = []
    for row in records:
        image_id = str(row.get("image_id", ""))
        label_path = label_dir / f"{image_id}.json"
        if not label_path.exists():
            skipped.append(image_id)
            continue
        image_path = Path(args.image_root) / str(row.get("path", ""))
        raw = np.fromfile(str(image_path), dtype=np.uint8)
        image = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE) if raw.size else None
        if image is None:
            print(f"读不到图像：{image_path}", file=sys.stderr)
            return 2
        cases.append((image_id, image, load_boxes(label_path)))
    if not cases:
        print("split 中没有可评测的已标注图像", file=sys.stderr)
        return 2

    locator.predict(cases[0][1])  # warmup，不计入延迟
    iters = max(1, args.iters)
    times_ms: list[float] = []
    top1_ious: list[float] = []
    total_t0 = time.perf_counter()
    for it in range(iters):
        for image_id, image, gt in cases:
            t0 = time.perf_counter()
            preds = locator.predict(image)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
            if it == 0:
                boxes = [[b.x1, b.y1, b.x2, b.y2] for b in preds[:1]]
                top1_ious.append(best_iou(boxes, gt))
    wall_ms = (time.perf_counter() - total_t0) * 1000.0
    times_arr = np.asarray(times_ms, dtype=np.float64)
    top1_arr = np.asarray(top1_ious, dtype=np.float64)
    result = {
        "backend": getattr(locator, "backend", "unknown"),
        "weights": str(locate.get("weights")),
        "split": str(args.split),
        "n": len(cases),
        "iters": iters,
        "skipped_unlabeled": skipped,
        "top1_mean_iou": float(top1_arr.mean()),
        "top1_hit_rate": float((top1_arr >= 0.5).mean()),
        "infer_p50_ms": float(np.percentile(times_arr, 50)),
        "infer_p95_ms": float(np.percentile(times_arr, 95)),
        "infer_mean_ms": float(times_arr.mean()),
        "throughput_fps": len(cases) * iters * 1000.0 / max(wall_ms, 1e-9),
    }
    print(
        f"backend={result['backend']} n={result['n']} "
        f"Top-1 IoU={result['top1_mean_iou']:.4f} "
        f"hit={result['top1_hit_rate']:.3f} "
        f"p50={result['infer_p50_ms']:.2f} ms "
        f"p95={result['infer_p95_ms']:.2f} ms "
        f"fps={result['throughput_fps']:.1f}"
    )
    if args.json:
        out_path = Path(args.json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8")
        print(f"已写入 {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
