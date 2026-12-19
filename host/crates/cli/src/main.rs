//! `glue-cli`：检测单图/目录、生成合成样本、性能基准。

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use glue_core::Config;
use glue_pipeline::Inspector;
use glue_vision::GrayImage;

#[derive(Parser)]
#[command(name = "glue-cli", version, about = "涂胶检测上位机（Rust）命令行入口")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// 检测单张图片或整个目录
    Inspect {
        #[arg(long, default_value = "configs/default.yaml")]
        config: PathBuf,
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long)]
        mm_per_px: Option<f64>,
    },
    /// 生成合成样例
    Gen {
        #[arg(long, default_value = "outputs/rust_samples")]
        out: PathBuf,
        #[arg(long, default_value_t = 20)]
        count: usize,
        #[arg(long, default_value = "1280x960")]
        size: String,
        /// 生成用标定比例（mm/px），决定胶条像素宽度
        #[arg(long, default_value_t = 0.0833)]
        mm_per_px: f64,
    },
    /// 性能基准
    Bench {
        #[arg(long, default_value = "configs/default.yaml")]
        config: PathBuf,
        #[arg(long)]
        input: PathBuf,
        #[arg(long, default_value_t = 50)]
        iters: usize,
    },
    /// 用 Rust/ONNX RPN 在指定 split 上评测并测速
    EvalRpn {
        #[arg(long, default_value = "configs/default.yaml")]
        config: PathBuf,
        #[arg(long)]
        manifest: PathBuf,
        #[arg(long)]
        split: PathBuf,
        #[arg(long, default_value = "data/raw")]
        image_root: PathBuf,
        #[arg(long, default_value = "data/labels/roi")]
        labels: PathBuf,
        #[arg(long, default_value_t = 10)]
        iters: usize,
        #[arg(long)]
        score_thr: Option<f64>,
        #[arg(long)]
        post_topk: Option<usize>,
        #[arg(long)]
        no_merge: bool,
        #[arg(long)]
        out: Option<PathBuf>,
    },
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Inspect {
            config,
            input,
            out,
            mm_per_px,
        } => inspect(&config, &input, out, mm_per_px),
        Cmd::Gen {
            out,
            count,
            size,
            mm_per_px,
        } => gen(&out, count, &size, mm_per_px),
        Cmd::Bench {
            config,
            input,
            iters,
        } => bench(&config, &input, iters),
        Cmd::EvalRpn {
            config,
            manifest,
            split,
            image_root,
            labels,
            iters,
            score_thr,
            post_topk,
            no_merge,
            out,
        } => eval_rpn(
            &config,
            &manifest,
            &split,
            &image_root,
            &labels,
            iters,
            score_thr,
            post_topk,
            no_merge,
            out,
        ),
    }
}

/// 按配置构建检测器（RPN 定位 / YOLO 反光）；推理配置有误时打印告警并回退启发式链路。
fn inspector(cfg: Config) -> Inspector {
    let mut detectors = glue_pipeline::Detectors::default();
    match glue_infer::detectors_from_config(&cfg) {
        Ok((locate, reflect)) => {
            detectors.locate = locate;
            detectors.reflect = reflect;
        }
        Err(e) => eprintln!("[warn] 推理模块未启用：{e}"),
    }
    Inspector::with_detectors(cfg, detectors)
}

fn load_config(path: &Path, mm_per_px: Option<f64>) -> Result<Config> {
    let mut cfg =
        Config::from_yaml(path).with_context(|| format!("读取配置失败：{}", path.display()))?;
    if let Some(mm) = mm_per_px {
        cfg.calib.enabled = true;
        cfg.calib.mm_per_px = Some(mm);
    }
    Ok(cfg)
}

fn collect_images(input: &Path) -> Result<Vec<PathBuf>> {
    if input.is_file() {
        return Ok(vec![input.to_path_buf()]);
    }
    if !input.is_dir() {
        bail!("输入路径不存在：{}", input.display());
    }
    let mut files: Vec<PathBuf> = std::fs::read_dir(input)?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            matches!(
                p.extension()
                    .and_then(|s| s.to_str())
                    .map(|s| s.to_ascii_lowercase())
                    .as_deref(),
                Some("png" | "jpg" | "jpeg" | "bmp")
            )
        })
        .collect();
    files.sort();
    Ok(files)
}

fn inspect(
    config: &Path,
    input: &Path,
    out: Option<PathBuf>,
    mm_per_px: Option<f64>,
) -> Result<()> {
    let cfg = load_config(config, mm_per_px)?;
    let inspector = inspector(cfg);
    let files = collect_images(input)?;
    let mut records = Vec::with_capacity(files.len());
    for path in &files {
        let img = GrayImage::from_file(path)?;
        let result = inspector.inspect(&img);
        records.push(serde_json::json!({
            "file": path.file_name().and_then(|s| s.to_str()).unwrap_or(""),
            "verdict": result.decision.code,
            "message": result.decision.message,
            "width_mm": result.decision.width_mm,
            "rois": result.rois.iter().map(|b| b.to_array()).collect::<Vec<_>>(),
            "measure": result.measure,
            "timings_ms": result.timings,
            "route": result.route,
            "notes": result.notes,
        }));
    }
    let summary = serde_json::json!({
        "count": records.len(),
        "ok": records.iter().filter(|r| r["verdict"] == "OK").count(),
        "results": records,
    });
    let text = serde_json::to_string_pretty(&summary)?;
    match out {
        Some(path) => {
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent).ok();
            }
            std::fs::write(&path, &text)?;
            println!("已写入 {}", path.display());
        }
        None => println!("{text}"),
    }
    Ok(())
}

fn gen(out: &Path, count: usize, size: &str, mm_per_px: f64) -> Result<()> {
    std::fs::create_dir_all(out)?;
    let (w, h) = parse_size(size)?;
    let kinds = [
        "normal",
        "narrow",
        "wide",
        "broken",
        "no_roi",
        "dark",
        "overexposed",
        "blurry",
    ];
    let mut truth = Vec::new();
    for i in 0..count {
        let kind = kinds[i % kinds.len()];
        // 按物理宽度换算像素宽度：标准 10 mm，过窄 5 mm，过宽 15 mm（按 1280 宽度等比缩放）
        let mm = match kind {
            "narrow" => 5.0,
            "wide" => 15.0,
            _ => 10.0,
        };
        let scale = (w as f64 / 1280.0).max(0.05);
        let strip_w = ((mm / mm_per_px) * scale).round().max(3.0) as usize;
        let base: u8 = match kind {
            "dark" => 6,
            "overexposed" => 252,
            "no_roi" => 90,
            _ => 18,
        };
        let mut img = GrayImage::new(w, h, base);
        if kind == "no_roi" {
            // 有对比度但无胶条：6×6 亮点、间隔 16 px（单个面积远小于 min_area_px）
            for y in 0..h {
                for x in 0..w {
                    let on = x % 16 < 6 && y % 16 < 6;
                    img.set(x, y, if on { 200 } else { 60 });
                }
            }
        }
        let draw_strip = matches!(kind, "normal" | "narrow" | "wide" | "broken" | "blurry");
        if draw_strip {
            let y0 = h / 2 - strip_w / 2;
            let (x0, x1) = (40usize, w.saturating_sub(40));
            if kind == "broken" {
                let mid = (x0 + x1) / 2;
                for y in y0..y0 + strip_w {
                    for x in x0..mid.saturating_sub(15) {
                        img.set(x, y, 225);
                    }
                    for x in mid + 15..x1 {
                        img.set(x, y, 225);
                    }
                }
            } else {
                for y in y0..y0 + strip_w {
                    for x in x0..x1 {
                        img.set(x, y, 225);
                    }
                }
            }
        }
        let mut state: u32 = (i as u32).wrapping_mul(7919).wrapping_add(17);
        let amp: i32 = match kind {
            "dark" | "overexposed" => 3,
            "no_roi" => 30,
            _ => 8,
        };
        for v in img.data.iter_mut() {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            let n = ((state >> 24) as i32 % (2 * amp + 1)) - amp;
            *v = (*v as i32 + n).clamp(0, 255) as u8;
        }
        if kind == "blurry" {
            img = box_blur(&img, 12);
        }
        let path = out.join(format!("{i:04}_{kind}.png"));
        image::GrayImage::from_raw(w as u32, h as u32, img.data.clone())
            .unwrap()
            .save(&path)?;
        truth.push(serde_json::json!({"file": path.file_name().unwrap(), "kind": kind, "strip_px": strip_w}));
    }
    std::fs::write(
        out.join("truth.json"),
        serde_json::to_string_pretty(&truth)?,
    )?;
    println!("已生成 {count} 张样例到 {}", out.display());
    Ok(())
}

fn bench(config: &Path, input: &Path, iters: usize) -> Result<()> {
    let cfg = load_config(config, None)?;
    let inspector = inspector(cfg);
    let files = collect_images(input)?;
    let images: Vec<GrayImage> = files
        .iter()
        .map(GrayImage::from_file)
        .collect::<Result<Vec<_>>>()?;
    if images.is_empty() {
        bail!("目录中没有图片");
    }
    let mut samples: Vec<f64> = Vec::with_capacity(iters * images.len());
    let t0 = Instant::now();
    for _ in 0..iters {
        for img in &images {
            samples.push(inspector.inspect(img).timings.total_ms);
        }
    }
    let wall = t0.elapsed().as_secs_f64() * 1000.0;
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let pct = |p: f64| samples[((samples.len() as f64 - 1.0) * p) as usize];
    println!(
        "帧数 {} ｜ p50 {:.2} ms ｜ p95 {:.2} ms ｜ max {:.2} ms ｜ 吞吐 {:.1} fps",
        samples.len(),
        pct(0.5),
        pct(0.95),
        samples.last().unwrap(),
        1000.0 * samples.len() as f64 / wall
    );
    Ok(())
}

fn parse_csv_row(line: &str) -> Vec<String> {
    let mut fields = Vec::new();
    let mut cur = String::new();
    let mut quoted = false;
    let mut chars = line.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '"' if quoted && chars.peek() == Some(&'"') => {
                cur.push('"');
                chars.next();
            }
            '"' => quoted = !quoted,
            ',' if !quoted => fields.push(std::mem::take(&mut cur)),
            _ => cur.push(ch),
        }
    }
    fields.push(cur);
    fields
}

fn read_manifest_paths(path: &Path) -> Result<HashMap<String, String>> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("读取 manifest 失败：{}", path.display()))?;
    let mut lines = text.lines();
    let header = parse_csv_row(lines.next().context("manifest 为空")?);
    let clean = |s: &String| s.trim().trim_start_matches('\u{feff}').to_string();
    let id_idx = header
        .iter()
        .position(|h| clean(h) == "image_id")
        .context("manifest 缺少 image_id 列")?;
    let path_idx = header
        .iter()
        .position(|h| clean(h) == "path")
        .context("manifest 缺少 path 列")?;
    let mut out = HashMap::new();
    for line in lines.filter(|l| !l.trim().is_empty()) {
        let fields = parse_csv_row(line);
        if fields.len() <= id_idx.max(path_idx) {
            continue;
        }
        out.insert(clean(&fields[id_idx]), fields[path_idx].trim().to_string());
    }
    Ok(out)
}

fn read_split_order(path: &Path) -> Result<Vec<String>> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("读取 split 失败：{}", path.display()))?;
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for line in text.lines() {
        let id = line.trim().trim_start_matches('\u{feff}');
        if !id.is_empty() && seen.insert(id.to_string()) {
            out.push(id.to_string());
        }
    }
    Ok(out)
}

fn read_label_boxes(path: &Path) -> Result<Vec<[f64; 4]>> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("读取标注失败：{}", path.display()))?;
    let value: serde_json::Value = serde_json::from_str(text.trim_start_matches('\u{feff}'))?;
    let boxes = value
        .get("boxes")
        .and_then(|v| v.as_array())
        .context("标注 JSON 缺少 boxes 数组")?;
    let mut out = Vec::with_capacity(boxes.len());
    for box_value in boxes {
        let arr = box_value.as_array().context("bbox 不是数组")?;
        if arr.len() != 4 {
            bail!("bbox 必须包含 4 个数");
        }
        let mut b = [0.0f64; 4];
        for (i, value) in arr.iter().enumerate() {
            b[i] = value.as_f64().context("bbox 含非数值")?;
        }
        out.push(b);
    }
    Ok(out)
}

fn iou_xyxy(a: &[f64; 4], b: &[f64; 4]) -> f64 {
    let iw = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let ih = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let inter = iw * ih;
    let area_a = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
    let area_b = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
    let union = area_a + area_b - inter;
    if union <= 0.0 {
        0.0
    } else {
        inter / union
    }
}

fn best_iou(preds: &[glue_core::BBox], gts: &[[f64; 4]]) -> f64 {
    let mut best = 0.0f64;
    for pred in preds {
        let pa = pred.to_array();
        for gt in gts {
            best = best.max(iou_xyxy(&pa, gt));
        }
    }
    best
}

fn top1_iou(preds: &[glue_core::BBox], gts: &[[f64; 4]]) -> f64 {
    let Some(pred) = preds.first() else {
        return 0.0;
    };
    let pa = pred.to_array();
    gts.iter()
        .map(|gt| iou_xyxy(&pa, gt))
        .fold(0.0f64, f64::max)
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    sorted[((sorted.len() as f64 - 1.0) * p).round() as usize]
}

struct EvalCase {
    image_id: String,
    image: GrayImage,
    gts: Vec<[f64; 4]>,
}

#[allow(clippy::too_many_arguments)]
fn eval_rpn(
    config: &Path,
    manifest: &Path,
    split: &Path,
    image_root: &Path,
    labels: &Path,
    iters: usize,
    score_thr: Option<f64>,
    post_topk: Option<usize>,
    no_merge: bool,
    out: Option<PathBuf>,
) -> Result<()> {
    let mut cfg = load_config(config, None)?;
    if let Some(thr) = score_thr {
        cfg.locate.score_thr = thr;
    }
    if let Some(k) = post_topk {
        cfg.locate.post_topk = k;
    }
    if no_merge {
        cfg.locate.merge_iom_thr = None;
    }
    if !cfg.locate.enabled {
        bail!("eval-rpn 需要配置中 locate.enabled=true");
    }
    let (locate, _) = glue_infer::detectors_from_config(&cfg)?;
    let detector = locate.context("未构建 RPN 检测器")?;
    let manifest_paths = read_manifest_paths(manifest)?;
    let split_ids = read_split_order(split)?;

    let mut skipped_unlabeled = Vec::new();
    let mut missing_manifest = Vec::new();
    let mut cases = Vec::new();
    for image_id in split_ids {
        let Some(rel_path) = manifest_paths.get(&image_id) else {
            missing_manifest.push(image_id);
            continue;
        };
        let label_path = labels.join(format!("{image_id}.json"));
        if !label_path.exists() {
            skipped_unlabeled.push(image_id);
            continue;
        }
        let image = GrayImage::from_file(image_root.join(rel_path))
            .with_context(|| format!("读取图像失败：{rel_path}"))?;
        let gts = read_label_boxes(&label_path)?;
        cases.push(EvalCase {
            image_id,
            image,
            gts,
        });
    }
    if cases.is_empty() {
        bail!("split 中没有可评测的已标注图像");
    }
    let iters = iters.max(1);

    let cold_t0 = Instant::now();
    let _ = detector.detect(&cases[0].image.data, cases[0].image.w, cases[0].image.h)?;
    let cold_start_ms = cold_t0.elapsed().as_secs_f64() * 1000.0;

    let mut times_ms = Vec::with_capacity(cases.len() * iters);
    let mut top1_values = Vec::with_capacity(cases.len());
    let mut best_values = Vec::with_capacity(cases.len());
    let mut per_case = Vec::with_capacity(cases.len());
    let total_t0 = Instant::now();
    for iter in 0..iters {
        for case in &cases {
            let t0 = Instant::now();
            let preds = detector.detect(&case.image.data, case.image.w, case.image.h)?;
            times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            if iter == 0 {
                let top1 = top1_iou(&preds, &case.gts);
                let best = best_iou(&preds, &case.gts);
                top1_values.push(top1);
                best_values.push(best);
                per_case.push(serde_json::json!({
                    "image_id": case.image_id,
                    "rois": preds.len(),
                    "top1_iou": top1,
                    "best_iou": best,
                }));
            }
        }
    }
    let wall_ms = total_t0.elapsed().as_secs_f64() * 1000.0;
    times_ms.sort_by(|a, b| a.total_cmp(b));
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
    let hit_rate =
        |v: &[f64]| v.iter().filter(|&&x| x >= 0.5).count() as f64 / v.len().max(1) as f64;
    let n = cases.len();
    let summary = serde_json::json!({
        "model": cfg.locate.weights,
        "input_size": cfg.locate.input_size,
        "score_thr": cfg.locate.score_thr,
        "post_topk": cfg.locate.post_topk,
        "n": n,
        "iters": iters,
        "skipped_unlabeled": skipped_unlabeled,
        "missing_manifest": missing_manifest,
        "cold_start_ms": cold_start_ms,
        "infer_p50_ms": percentile(&times_ms, 0.5),
        "infer_p95_ms": percentile(&times_ms, 0.95),
        "infer_mean_ms": mean(&times_ms),
        "throughput_fps": (n * iters) as f64 * 1000.0 / wall_ms.max(1e-9),
        "mean_iou": mean(&best_values),
        "hit_rate": hit_rate(&best_values),
        "top1_mean_iou": mean(&top1_values),
        "top1_hit_rate": hit_rate(&top1_values),
        "cases": per_case,
    });
    println!(
        "Rust RPN n={} ｜ mean IoU={:.4} ｜ Top-1 IoU={:.4} ｜ Top-1 hit={:.3} ｜ p50 {:.2} ms ｜ p95 {:.2} ms ｜ {:.1} fps",
        n,
        summary["mean_iou"].as_f64().unwrap_or(0.0),
        summary["top1_mean_iou"].as_f64().unwrap_or(0.0),
        summary["top1_hit_rate"].as_f64().unwrap_or(0.0),
        summary["infer_p50_ms"].as_f64().unwrap_or(0.0),
        summary["infer_p95_ms"].as_f64().unwrap_or(0.0),
        summary["throughput_fps"].as_f64().unwrap_or(0.0),
    );
    if let Some(path) = out {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).ok();
        }
        std::fs::write(&path, serde_json::to_string_pretty(&summary)?)?;
        println!("已写入 {}", path.display());
    }
    Ok(())
}

fn box_blur(img: &GrayImage, r: usize) -> GrayImage {
    let (w, h) = (img.w, img.h);
    let mut out = GrayImage::new(w, h, 0);
    for y in 0..h {
        for x in 0..w {
            let mut sum = 0u32;
            let mut cnt = 0u32;
            for dy in y.saturating_sub(r)..=(y + r).min(h - 1) {
                for dx in x.saturating_sub(r)..=(x + r).min(w - 1) {
                    sum += img.get(dx, dy) as u32;
                    cnt += 1;
                }
            }
            out.set(x, y, (sum / cnt) as u8);
        }
    }
    out
}

fn parse_size(s: &str) -> Result<(usize, usize)> {
    let mut parts = s.split('x');
    let w: usize = parts.next().unwrap_or("1280").parse()?;
    let h: usize = parts.next().unwrap_or("960").parse()?;
    Ok((w, h))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_csv_row_handles_quotes() {
        let fields = parse_csv_row("id,\"a,b\",value");
        assert_eq!(fields, vec!["id", "a,b", "value"]);
    }

    #[test]
    fn iou_uses_xyxy_coordinates() {
        let a = [10.0, 10.0, 20.0, 20.0];
        let b = [12.0, 12.0, 22.0, 22.0];
        let expected = 64.0 / (100.0 + 100.0 - 64.0);
        assert!((iou_xyxy(&a, &b) - expected).abs() < 1e-9);
    }
}
