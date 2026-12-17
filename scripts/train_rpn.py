"""训练 RPN（B1，论文 3.1）。

用法（合成数据冒烟）：
    py -3 scripts/train_rpn.py --synthetic --epochs 30 --img-size 160 --out outputs/train_rpn

真实数据（manifest + 标注，格式见 data/README.md）：
    py -3 scripts/train_rpn.py --manifest data/manifest.csv --image-root data/raw \\
        --labels data/labels/roi \\
        --train-split data/splits/bf2-f491-train.txt \\
        --val-split data/splits/bf2-f491-val.txt \\
        --epochs 300 --out outputs/train_rpn
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from algo.data import (GlueDataset, SyntheticGlueDataset, filter_records_by_ids,  # noqa: E402
                       read_manifest, read_split_ids)
from algo.net.rpn import RPN, RPNConfig, anchors_from_kmeans  # noqa: E402
from algo.train import TrainConfig, evaluate_rpn, train_rpn  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="训练 RPN（论文 3.1）")
    parser.add_argument("--synthetic", action="store_true", help="使用合成数据")
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--train-split", default=None, help="训练集 image_id 列表文件")
    parser.add_argument("--val-split", default=None, help="验证集 image_id 列表文件")
    parser.add_argument("--only-labeled", action="store_true",
                        help="显式跳过 split 中缺少 RoI 标注的 image_id")
    parser.add_argument("--image-root", default="data/raw")
    parser.add_argument("--labels", default="data/labels/roi")
    parser.add_argument("--img-size", type=int, default=320)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val-every", type=int, default=1, help="每 N 轮验证一次")
    parser.add_argument("--log-every", type=int, default=1, help="每 N 轮打印一次")
    parser.add_argument("--width", type=int, default=32, help="骨干通道宽度")
    parser.add_argument("--iou-mode", default="diou", choices=["iou", "giou", "diou", "ciou"])
    parser.add_argument("--kmeans-anchors", action="store_true",
                        help="用训练集真实框做 K-means 生成先验框（论文 3.1.2）")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="outputs/train_rpn")
    args = parser.parse_args()

    img_size = (args.img_size, args.img_size)
    data_meta: dict = {}
    if args.synthetic:
        train_ds = SyntheticGlueDataset("roi", img_size=img_size, length=48, seed=args.seed)
        val_ds = SyntheticGlueDataset("roi", img_size=img_size, length=16, seed=args.seed + 1000)
    else:
        if not args.manifest or not args.train_split or not args.val_split:
            print("非合成模式需要 --manifest、--train-split 和 --val-split", file=sys.stderr)
            return 2
        records = read_manifest(args.manifest)
        train_ids = read_split_ids(args.train_split)
        val_ids = read_split_ids(args.val_split)
        overlap = train_ids & val_ids
        if overlap:
            print(f"训练/验证集存在重叠：{sorted(overlap)[:5]}", file=sys.stderr)
            return 2
        train_records = filter_records_by_ids(records, train_ids)
        val_records = filter_records_by_ids(records, val_ids)
        known_ids = {str(row.get("image_id", "")) for row in records}
        missing_split_ids = (train_ids | val_ids) - known_ids
        if missing_split_ids:
            print(f"split 中存在 manifest 没有的 image_id：{sorted(missing_split_ids)[:5]}",
                  file=sys.stderr)
            return 2
        skipped_unlabeled = {"train": [], "val": []}
        if args.only_labeled:
            label_dir = Path(args.labels)
            for split_name, split_ids in (("train", train_ids), ("val", val_ids)):
                missing = sorted(
                    image_id for image_id in split_ids
                    if not (label_dir / f"{image_id}.json").exists()
                )
                skipped_unlabeled[split_name] = missing
                split_ids.difference_update(missing)
            train_records = filter_records_by_ids(records, train_ids)
            val_records = filter_records_by_ids(records, val_ids)
        missing_labels = [
            str(row["image_id"]) for row in train_records + val_records
            if not (Path(args.labels) / f"{row['image_id']}.json").exists()
        ]
        if missing_labels:
            print(f"以下记录缺少 RoI 标注：{missing_labels[:5]}（共 {len(missing_labels)} 张）",
                  file=sys.stderr)
            return 2
        train_ds = GlueDataset(train_records, args.image_root, args.labels, img_size,
                               require_labels=True)
        val_ds = GlueDataset(val_records, args.image_root, args.labels, img_size,
                             require_labels=True)
        data_meta = {
            "train_split": args.train_split,
            "val_split": args.val_split,
            "train_n": len(train_records),
            "val_n": len(val_records),
            "skipped_unlabeled": skipped_unlabeled,
        }
        if args.only_labeled:
            print(f"only-labeled 跳过：train={len(skipped_unlabeled['train'])} "
                  f"val={len(skipped_unlabeled['val'])}")

    cfg_rpn = RPNConfig(in_ch=1, width=args.width, iou_mode=args.iou_mode, stride=16)
    if args.kmeans_anchors:
        gt = [
            tuple(map(float, box))
            for item in train_ds
            for box in item["boxes"].tolist()
        ]
        cfg_rpn.anchors = anchors_from_kmeans(gt, k=cfg_rpn.num_anchors, seed=args.seed)
        print(f"K-means 先验框：{[(round(w, 1), round(h, 1)) for w, h in cfg_rpn.anchors]}")
        Path(args.out).mkdir(parents=True, exist_ok=True)
        (Path(args.out) / "anchors.json").write_text(
            json.dumps(cfg_rpn.anchors, ensure_ascii=False, indent=2), encoding="utf-8")

    model = RPN(cfg_rpn)
    cfg = TrainConfig(epochs=args.epochs, lr=args.lr, device=args.device,
                      out_dir=args.out, seed=args.seed,
                      val_every=max(1, args.val_every), log_every=max(1, args.log_every))
    result = train_rpn(model, train_ds, cfg, iou_mode=args.iou_mode, val_dataset=val_ds)

    best = RPN.load(result["best"]) if Path(result["best"]).exists() else model
    metrics = evaluate_rpn(best, val_ds, device_name=args.device)
    summary = {"weights": result["best"], "mean_iou": metrics["mean_iou"],
               "hit_rate": metrics["hit_rate"],
               "top1_mean_iou": metrics["top1_mean_iou"],
               "top1_hit_rate": metrics["top1_hit_rate"], "n": metrics["n"],
               "iou_mode": args.iou_mode, "best_epoch": result["best_epoch"],
               "data": data_meta}
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"best: {result['best']} (epoch {result['best_epoch']})")
    print(f"验证集 mean IoU = {metrics['mean_iou']:.4f}，IoU>=0.5 命中率 = {metrics['hit_rate']:.3f} "
          f"(n={metrics['n']}, iou_mode={args.iou_mode})")
    print(f"Top-1 mean IoU = {metrics['top1_mean_iou']:.4f}，"
          f"Top-1 IoU>=0.5 命中率 = {metrics['top1_hit_rate']:.3f}")
    if args.synthetic:
        print("注意：合成数据结果仅用于冒烟，不能作为论文指标（见 p0-spec §6）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
