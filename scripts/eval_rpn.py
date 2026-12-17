"""评估 RPN：RoI 定位平均 IoU（M1）+ 候选框筛选方式对比（表 3-2 口径）。

用法：
    py -3 scripts/eval_rpn.py --weights outputs/train_rpn/best.pt --synthetic
    py -3 scripts/eval_rpn.py --weights ... --nms ciou_nms --nms-thr 0.5 --json outputs/eval_rpn.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from algo.data import (GlueDataset, SyntheticGlueDataset, filter_records_by_ids,  # noqa: E402
                       read_manifest, read_split_ids)
from algo.net.rpn import RPN, ProposalConfig  # noqa: E402
from algo.train import evaluate_rpn  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="评估 RPN（论文 3.1）")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--split", default=None, help="评估集 image_id 列表文件（可选）")
    parser.add_argument("--only-labeled", action="store_true",
                        help="显式跳过 split 中缺少 RoI 标注的 image_id")
    parser.add_argument("--image-root", default="data/raw")
    parser.add_argument("--labels", default="data/labels/roi")
    parser.add_argument("--img-size", type=int, default=320)
    parser.add_argument("--length", type=int, default=16)
    parser.add_argument("--nms", default="ciou_nms", choices=["nms", "ciou_nms"])
    parser.add_argument("--nms-thr", type=float, default=0.5)
    parser.add_argument("--score-thr", type=float, default=0.0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--json", default=None)
    args = parser.parse_args()

    model = RPN.load(args.weights)
    img_size = (args.img_size, args.img_size)
    skipped_unlabeled: list[str] = []
    if args.synthetic:
        ds = SyntheticGlueDataset("roi", img_size=img_size, length=args.length, seed=777)
        source = "synthetic"
    else:
        if not args.manifest:
            print("非合成模式需要 --manifest", file=sys.stderr)
            return 2
        records = read_manifest(args.manifest)
        if args.split:
            split_ids = read_split_ids(args.split)
            known_ids = {str(row.get("image_id", "")) for row in records}
            missing = split_ids - known_ids
            if missing:
                print(f"split 中存在 manifest 没有的 image_id：{sorted(missing)[:5]}",
                      file=sys.stderr)
                return 2
            if args.only_labeled:
                label_dir = Path(args.labels)
                skipped_unlabeled = sorted(
                    image_id for image_id in split_ids
                    if not (label_dir / f"{image_id}.json").exists()
                )
                split_ids.difference_update(skipped_unlabeled)
                print(f"only-labeled 跳过 {len(skipped_unlabeled)} 张无标注图")
            records = filter_records_by_ids(records, split_ids)
        ds = GlueDataset(records, args.image_root, args.labels, img_size, require_labels=True)
        source = "real"

    prop = ProposalConfig(nms_type=args.nms, nms_thr=args.nms_thr, score_thr=args.score_thr)
    metrics = evaluate_rpn(model, ds, proposal_cfg=prop, device_name=args.device)
    result = {"weights": args.weights, "source": source, "n": metrics["n"],
              "mean_iou": metrics["mean_iou"], "hit_rate": metrics["hit_rate"],
              "top1_mean_iou": metrics["top1_mean_iou"],
              "top1_hit_rate": metrics["top1_hit_rate"],
              "nms": args.nms, "nms_thr": args.nms_thr, "split": args.split,
              "skipped_unlabeled": skipped_unlabeled,
              "note": "synthetic 结果仅用于冒烟，不能作为论文指标（p0-spec §6）" if source == "synthetic" else ""}
    print(f"mean IoU = {result['mean_iou']:.4f}  IoU>=0.5 命中率 = {result['hit_rate']:.3f} "
          f"(n={result['n']}, nms={args.nms}, thr={args.nms_thr}, source={source})")
    print(f"Top-1 mean IoU = {result['top1_mean_iou']:.4f}  "
          f"Top-1 IoU>=0.5 命中率 = {result['top1_hit_rate']:.3f}")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
