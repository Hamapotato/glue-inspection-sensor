"""把 COCO 风格的逐图胶条标注导入为仓库 RoI 标注。

输入目录中的每张图片对应一个同名 JSON，JSON 顶层为实例数组，每个实例包含
``bbox=[x,y,w,h]``。脚本优先按文件名匹配 manifest 的 ``image_id``，匹配不到时
按图片内容 SHA-256 匹配，最终输出 ``data/labels/roi/<image_id>.json``。
指定 ``--mask-out`` 时，同时把 ``segmentation`` 多边形栅格化为 ``0/255`` 胶条掩膜。

用法：
    py -3 scripts/import_roi_annotations.py `
        --annotations <标注目录> `
        --manifest data/manifest.csv `
        --image-root data/raw `
        --out data/labels/roi `
        --mask-out data/labels/mask
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from algo.data import (read_coco_roi_boxes, read_coco_roi_polygons,  # noqa: E402
                       read_manifest)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _find_image(annotation_dir: Path, stem: str) -> Path | None:
    for suffix in (".jpg", ".jpeg", ".png", ".bmp"):
        candidate = annotation_dir / f"{stem}{suffix}"
        if candidate.exists():
            return candidate
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="导入 COCO 风格 RoI 标注")
    parser.add_argument("--annotations", required=True, help="含图片与同名逐图 JSON 的目录")
    parser.add_argument("--manifest", default="data/manifest.csv")
    parser.add_argument("--image-root", default="data/raw")
    parser.add_argument("--out", default="data/labels/roi")
    parser.add_argument("--mask-out", default=None, help="输出 0/255 胶条掩膜目录")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    annotation_dir = Path(args.annotations)
    image_root = Path(args.image_root)
    out_dir = Path(args.out)
    mask_dir = Path(args.mask_out) if args.mask_out else None
    records = read_manifest(args.manifest)
    if not records:
        print("manifest 为空", file=sys.stderr)
        return 2

    by_id = {str(row.get("image_id", "")): row for row in records}
    by_digest: dict[str, list[dict]] = {}
    for row in records:
        image_path = image_root / str(row.get("path", ""))
        if image_path.exists():
            by_digest.setdefault(_sha256(image_path), []).append(row)

    annotation_files = sorted(annotation_dir.glob("*.json"))
    out_dir.mkdir(parents=True, exist_ok=True)
    if mask_dir is not None:
        mask_dir.mkdir(parents=True, exist_ok=True)
    used_ids: set[str] = set()
    unmatched: list[str] = []
    ambiguous: list[str] = []
    skipped = 0
    total_boxes = 0
    total_masks = 0

    for ann_path in annotation_files:
        image_path = _find_image(annotation_dir, ann_path.stem)
        if image_path is None:
            skipped += 1
            continue

        row = by_id.get(ann_path.stem)
        if row is None:
            matches = by_digest.get(_sha256(image_path), [])
            if len(matches) == 1:
                row = matches[0]
            elif len(matches) > 1:
                ambiguous.append(image_path.name)
                continue
            else:
                unmatched.append(image_path.name)
                continue

        image_id = str(row["image_id"])
        if image_id in used_ids:
            ambiguous.append(f"{image_path.name} -> {image_id}（重复映射）")
            continue
        used_ids.add(image_id)

        boxes = read_coco_roi_boxes(ann_path)
        out_path = out_dir / f"{image_id}.json"
        if out_path.exists() and not args.overwrite:
            print(f"输出已存在：{out_path}（使用 --overwrite 覆盖）", file=sys.stderr)
            return 2
        payload = {"boxes": boxes.astype(float).round(3).tolist()}
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8")
        total_boxes += len(boxes)

        if mask_dir is not None:
            mask_path = mask_dir / f"{image_id}.png"
            if mask_path.exists() and not args.overwrite:
                print(f"输出已存在：{mask_path}（使用 --overwrite 覆盖）", file=sys.stderr)
                return 2
            raw = np.fromfile(str(image_path), dtype=np.uint8)
            gray = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE) if raw.size else None
            if gray is None:
                print(f"读不到图像：{image_path}", file=sys.stderr)
                return 2
            mask = np.zeros(gray.shape[:2], dtype=np.uint8)
            for poly in read_coco_roi_polygons(ann_path):
                points = np.round(poly.reshape(-1, 2)).astype(np.int32)
                cv2.fillPoly(mask, [points], 255)
            cv2.imencode(".png", mask)[1].tofile(str(mask_path))
            total_masks += 1

    print(f"已导入 {len(used_ids)} 张图、{total_boxes} 个框 -> {out_dir}")
    if mask_dir is not None:
        print(f"已生成 {total_masks} 个胶条掩膜 -> {mask_dir}")
    print(f"跳过非逐图 JSON {skipped} 个；未匹配 {len(unmatched)} 个；歧义 {len(ambiguous)} 个")
    if unmatched:
        print("未匹配示例：", ", ".join(unmatched[:5]), file=sys.stderr)
    if ambiguous:
        print("歧义示例：", ", ".join(ambiguous[:5]), file=sys.stderr)
    return 0 if not unmatched and not ambiguous else 1


if __name__ == "__main__":
    raise SystemExit(main())
