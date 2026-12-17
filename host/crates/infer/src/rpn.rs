//! RPN 后处理：anchors 生成、解码、CIoU-NMS 候选框筛选（对齐 `algo/net/rpn.py`）。

#[derive(Debug, Clone, Copy)]
pub struct Anchor {
    pub cx: f32,
    pub cy: f32,
    pub w: f32,
    pub h: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct RpnBox {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
    pub score: f32,
}

const SCALES: [f32; 3] = [32.0, 64.0, 128.0];
const RATIOS: [f32; 3] = [0.5, 1.0, 2.0];

/// 按给定宽高列表铺 anchor（K-means 结果，顺序必须与训练一致）。
pub fn anchors_with_wh(h: usize, w: usize, stride: usize, wh: &[(f32, f32)]) -> Vec<Anchor> {
    let mut out = Vec::with_capacity(h * w * wh.len());
    for y in 0..h {
        for x in 0..w {
            let cx = (x as f32 + 0.5) * stride as f32;
            let cy = (y as f32 + 0.5) * stride as f32;
            for (aw, ah) in wh {
                out.push(Anchor {
                    cx,
                    cy,
                    w: *aw,
                    h: *ah,
                });
            }
        }
    }
    out
}

/// 按特征图尺寸铺 anchor（`stride` 为下采样倍数，默认 9 个 anchor）。
pub fn anchors(h: usize, w: usize, stride: usize, num: usize) -> Vec<Anchor> {
    let mut out = Vec::with_capacity(h * w * num);
    for y in 0..h {
        for x in 0..w {
            let cx = (x as f32 + 0.5) * stride as f32;
            let cy = (y as f32 + 0.5) * stride as f32;
            for scale in SCALES {
                for ratio in RATIOS {
                    let aw = scale * ratio.sqrt();
                    let ah = scale / ratio.sqrt();
                    out.push(Anchor {
                        cx,
                        cy,
                        w: aw,
                        h: ah,
                    });
                }
            }
        }
    }
    out
}

#[inline]
pub fn decode(a: &Anchor, d: [f32; 4]) -> (f32, f32, f32, f32) {
    let cx = d[0] * a.w + a.cx;
    let cy = d[1] * a.h + a.cy;
    let w = d[2].clamp(-10.0, 10.0).exp() * a.w;
    let h = d[3].clamp(-10.0, 10.0).exp() * a.h;
    (cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0)
}

fn iou(a: &RpnBox, b: &RpnBox) -> f32 {
    let iw = (a.x2.min(b.x2) - a.x1.max(b.x1)).max(0.0);
    let ih = (a.y2.min(b.y2) - a.y1.max(b.y1)).max(0.0);
    let inter = iw * ih;
    let area_a = (a.x2 - a.x1).max(0.0) * (a.y2 - a.y1).max(0.0);
    let area_b = (b.x2 - b.x1).max(0.0) * (b.y2 - b.y1).max(0.0);
    let uni = area_a + area_b - inter;
    if uni <= 0.0 {
        0.0
    } else {
        inter / uni
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// 候选框：分数 sigmoid → 预排序 top-k → 解码 → 最小尺寸过滤 → CIoU-NMS → 截断。
pub fn proposals(
    anchors: &[Anchor],
    reg: &[f32],
    cls: &[f32],
    score_thr: f32,
    pre_topk: usize,
    post_topk: usize,
    min_size: f32,
) -> Vec<RpnBox> {
    proposals_with_options(
        anchors,
        reg,
        cls,
        score_thr,
        pre_topk,
        post_topk,
        min_size,
        false,
        0.5,
        Some(0.3),
        None,
    )
}

/// 可配置后处理：与 Python `propose` 对齐的分数过滤、解码、裁剪、CIoU/标准 NMS 与可选合并。
#[allow(clippy::too_many_arguments)]
pub fn proposals_with_options(
    anchors: &[Anchor],
    reg: &[f32],
    cls: &[f32],
    score_thr: f32,
    pre_topk: usize,
    post_topk: usize,
    min_size: f32,
    nms_ciou: bool,
    nms_thr: f32,
    merge_iom_thr: Option<f32>,
    canvas_size: Option<(f32, f32)>,
) -> Vec<RpnBox> {
    let n = cls.len().min(anchors.len());
    if reg.len() < n * 4 {
        return Vec::new();
    }
    let mut boxes: Vec<RpnBox> = Vec::with_capacity(n);
    for i in 0..n {
        let score = sigmoid(cls[i]);
        if score < score_thr {
            continue;
        }
        let d = [reg[i * 4], reg[i * 4 + 1], reg[i * 4 + 2], reg[i * 4 + 3]];
        let (mut x1, mut y1, mut x2, mut y2) = decode(&anchors[i], d);
        if let Some((w, h)) = canvas_size {
            x1 = x1.clamp(0.0, w);
            y1 = y1.clamp(0.0, h);
            x2 = x2.clamp(0.0, w);
            y2 = y2.clamp(0.0, h);
        }
        if (x2 - x1) < min_size || (y2 - y1) < min_size {
            continue;
        }
        boxes.push(RpnBox {
            x1,
            y1,
            x2,
            y2,
            score,
        });
    }

    boxes.sort_by(|a, b| b.score.total_cmp(&a.score));
    boxes.truncate(pre_topk);
    let mut keep: Vec<RpnBox> = Vec::new();
    let mut suppressed = vec![false; boxes.len()];
    for i in 0..boxes.len() {
        if suppressed[i] {
            continue;
        }
        keep.push(boxes[i]);
        if keep.len() >= post_topk {
            break;
        }
        for j in i + 1..boxes.len() {
            if suppressed[j] {
                continue;
            }
            let similarity = if nms_ciou {
                ciou(&boxes[i], &boxes[j])
            } else {
                iou(&boxes[i], &boxes[j])
            };
            if similarity > nms_thr {
                suppressed[j] = true;
            }
        }
    }
    match merge_iom_thr {
        Some(thr) => merge_overlapping(keep, thr),
        None => keep,
    }
}

fn area(b: &RpnBox) -> f32 {
    (b.x2 - b.x1).max(0.0) * (b.y2 - b.y1).max(0.0)
}

fn iom(a: &RpnBox, b: &RpnBox) -> f32 {
    let iw = (a.x2.min(b.x2) - a.x1.max(b.x1)).max(0.0);
    let ih = (a.y2.min(b.y2) - a.y1.max(b.y1)).max(0.0);
    let inter = iw * ih;
    let denom = area(a).min(area(b));
    if denom <= 0.0 {
        0.0
    } else {
        inter / denom
    }
}

fn center(a: &RpnBox) -> (f32, f32) {
    ((a.x1 + a.x2) * 0.5, (a.y1 + a.y2) * 0.5)
}

/// CIoU（论文式 3-12~3-15），值域 [-1, 1]，越大重叠越好。
pub fn ciou(a: &RpnBox, b: &RpnBox) -> f32 {
    let iou_v = iou(a, b);
    let cw = (a.x2.max(b.x2) - a.x1.min(b.x1)).max(0.0);
    let ch = (a.y2.max(b.y2) - a.y1.min(b.y1)).max(0.0);
    let c_diag2 = cw * cw + ch * ch;
    let (acx, acy) = center(a);
    let (bcx, bcy) = center(b);
    let rho2 = (acx - bcx).powi(2) + (acy - bcy).powi(2);
    let aw = (a.x2 - a.x1).max(1e-7);
    let ah = (a.y2 - a.y1).max(1e-7);
    let bw = (b.x2 - b.x1).max(1e-7);
    let bh = (b.y2 - b.y1).max(1e-7);
    let pi2 = std::f32::consts::PI * std::f32::consts::PI;
    let v = (4.0 / pi2) * ((aw / ah).atan() - (bw / bh).atan()).powi(2);
    let alpha = v / (1.0 - iou_v + v).max(1e-7);
    iou_v - rho2 / c_diag2.max(1e-7) - alpha * v
}

/// 把互相重叠（IoM > thr）的候选框合并为包围框（保留最高分）。
/// 用途：RPN 对同一条长胶条常给出多个相邻候选，合并后"一条胶条 = 一个 RoI"；
/// 断胶的两段在 x 方向不相交，不会被合并，从而保留"多 RoI → 断胶"的判定语义。
pub fn merge_overlapping(boxes: Vec<RpnBox>, iom_thr: f32) -> Vec<RpnBox> {
    if boxes.len() <= 1 {
        return boxes;
    }
    let n = boxes.len();
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    for (i, a) in boxes.iter().enumerate() {
        for (j, b) in boxes.iter().enumerate().skip(i + 1) {
            if iom(a, b) > iom_thr {
                let (ri, rj) = (find(&mut parent, i), find(&mut parent, j));
                if ri != rj {
                    parent[rj] = ri;
                }
            }
        }
    }
    let mut groups: Vec<(f32, f32, f32, f32, f32, usize)> = Vec::new();
    for (i, b) in boxes.iter().enumerate() {
        let root = find(&mut parent, i);
        match groups.iter_mut().find(|g| g.5 == root) {
            Some(g) => {
                g.0 = g.0.min(b.x1);
                g.1 = g.1.min(b.y1);
                g.2 = g.2.max(b.x2);
                g.3 = g.3.max(b.y2);
                g.4 = g.4.max(b.score);
            }
            None => groups.push((b.x1, b.y1, b.x2, b.y2, b.score, root)),
        }
    }
    let mut out: Vec<RpnBox> = groups
        .into_iter()
        .map(|(x1, y1, x2, y2, score, _)| RpnBox {
            x1,
            y1,
            x2,
            y2,
            score,
        })
        .collect();
    out.sort_by(|a, b| b.score.total_cmp(&a.score));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anchors_geometry() {
        let a = anchors(2, 3, 16, 9);
        assert_eq!(a.len(), 2 * 3 * 9);
        // 第一个格子中心 (8,8)，第一个 anchor 为 scale=32, ratio=0.5
        assert!((a[0].cx - 8.0).abs() < 1e-5);
        assert!((a[0].cy - 8.0).abs() < 1e-5);
        assert!((a[0].w - 32.0 * 0.5f32.sqrt()).abs() < 1e-4);
        assert!((a[0].h - 32.0 / 0.5f32.sqrt()).abs() < 1e-4);
        // 最后一个格子中心 (40,24)
        assert!((a[a.len() - 1].cx - 40.0).abs() < 1e-5);
        assert!((a[a.len() - 1].cy - 24.0).abs() < 1e-5);
    }

    #[test]
    fn decode_zero_delta_is_anchor_box() {
        let a = Anchor {
            cx: 100.0,
            cy: 50.0,
            w: 40.0,
            h: 20.0,
        };
        let (x1, y1, x2, y2) = decode(&a, [0.0, 0.0, 0.0, 0.0]);
        assert!((x1 - 80.0).abs() < 1e-5 && (y1 - 40.0).abs() < 1e-5);
        assert!((x2 - 120.0).abs() < 1e-5 && (y2 - 60.0).abs() < 1e-5);
    }

    #[test]
    fn merge_overlapping_merges_same_strip() {
        let boxes = vec![
            RpnBox {
                x1: 10.0,
                y1: 100.0,
                x2: 300.0,
                y2: 140.0,
                score: 0.9,
            },
            RpnBox {
                x1: 60.0,
                y1: 100.0,
                x2: 340.0,
                y2: 140.0,
                score: 0.8,
            },
            RpnBox {
                x1: 400.0,
                y1: 100.0,
                x2: 700.0,
                y2: 140.0,
                score: 0.7,
            },
        ];
        let merged = merge_overlapping(boxes, 0.5);
        assert_eq!(merged.len(), 2, "{merged:?}");
        assert!((merged[0].x1 - 10.0).abs() < 1e-3 && (merged[0].x2 - 340.0).abs() < 1e-3);
    }

    #[test]
    fn nms_suppresses_overlap() {
        let anchors = vec![
            Anchor {
                cx: 100.0,
                cy: 100.0,
                w: 40.0,
                h: 20.0,
            },
            Anchor {
                cx: 101.0,
                cy: 100.0,
                w: 40.0,
                h: 20.0,
            },
            Anchor {
                cx: 400.0,
                cy: 100.0,
                w: 40.0,
                h: 20.0,
            },
        ];
        let reg = vec![0.0; 12];
        // 分数：第一个最高、第二个次之、第三个较低
        let cls = vec![4.0, 3.0, 1.0];
        let out = proposals(&anchors, &reg, &cls, 0.5, 10, 10, 1.0);
        assert_eq!(out.len(), 2, "overlap should be suppressed: {out:?}");
        assert!(out[0].score > out[1].score);
    }

    #[test]
    fn ciou_nms_without_merge_keeps_far_box() {
        let anchors = vec![
            Anchor {
                cx: 100.0,
                cy: 100.0,
                w: 40.0,
                h: 20.0,
            },
            Anchor {
                cx: 100.0,
                cy: 100.0,
                w: 40.0,
                h: 20.0,
            },
            Anchor {
                cx: 400.0,
                cy: 100.0,
                w: 40.0,
                h: 20.0,
            },
        ];
        let reg = vec![0.0; 12];
        let cls = vec![4.0, 3.0, 1.0];
        let out = proposals_with_options(
            &anchors,
            &reg,
            &cls,
            0.5,
            10,
            10,
            1.0,
            true,
            0.5,
            None,
            Some((640.0, 640.0)),
        );
        assert_eq!(out.len(), 2, "unexpected boxes: {out:?}");
    }
}
