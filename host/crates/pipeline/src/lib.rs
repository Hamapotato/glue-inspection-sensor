//! 检测流水线：质量门控 → 定位（启发式 / RPN）→ 裁剪 → 量测 → 判定（含反光复判）。
//!
//! 推理由 `glue-core::ObjectDetector` 抽象注入（实现位于 `glue-infer`），
//! 这样 pipeline 不依赖具体推理运行时；配置关闭时走原启发式链路。

use std::time::Instant;

use glue_core::{
    decide, decide_quality, BBox, Config, Decision, FrameResult, ObjectDetector,
    RouteCoordinateSpace, Timings, VerdictCode,
};
use glue_vision::{
    inspect_route_mask_in_roi, locate, measure_mask, morph, otsu_threshold, quality_metrics,
    roi_route_transform, threshold, BinaryMask, GrayImage, RouteTemplate,
};
use rayon::prelude::*;

#[derive(Default)]
pub struct Detectors {
    pub locate: Option<Box<dyn ObjectDetector>>,
    pub reflect: Option<Box<dyn ObjectDetector>>,
}

pub struct Inspector {
    cfg: Config,
    mm_per_px: Option<f64>,
    detectors: Detectors,
    route_template: Option<RouteTemplate>,
    route_error: Option<String>,
}

impl Inspector {
    pub fn new(cfg: Config) -> Self {
        Self::with_detectors(cfg, Detectors::default())
    }

    pub fn with_detectors(cfg: Config, detectors: Detectors) -> Self {
        let mm_per_px = cfg.mm_per_px();
        let (route_template, route_error) = if cfg.route_inspection.enabled {
            match cfg.route_inspection.route_path.as_deref() {
                Some(path) => match RouteTemplate::from_json(path) {
                    Ok(route) => (Some(route), None),
                    Err(error) => (None, Some(format!("标准胶路模板加载失败：{error}"))),
                },
                None => (
                    None,
                    Some("route_inspection.enabled=true，但未配置 route_path".to_string()),
                ),
            }
        } else {
            (None, None)
        };
        Self {
            cfg,
            mm_per_px,
            detectors,
            route_template,
            route_error,
        }
    }

    pub fn config(&self) -> &Config {
        &self.cfg
    }

    fn measure_roi(
        &self,
        img: &GrayImage,
        mask: Option<&BinaryMask>,
        bbox: &glue_core::BBox,
    ) -> glue_core::Measure {
        let pad = (self.cfg.preprocess.morph.ksize as f64 / 2.0 + 1.0).max(1.0);
        let bb = glue_core::BBox {
            x1: (bbox.x1 - pad).max(0.0),
            y1: (bbox.y1 - pad).max(0.0),
            x2: (bbox.x2 + pad).min(img.w as f64),
            y2: (bbox.y2 + pad).min(img.h as f64),
        };
        let ksize = self.cfg.preprocess.morph.ksize;
        let order = &self.cfg.preprocess.morph.order;
        let roi_mask = match mask {
            Some(m) => morph(&m.crop(&bb), ksize, order),
            None => {
                // 推理路径没有整图掩膜：在 RoI 内做 Otsu 分割后量测
                let roi = img.crop(&bb);
                let t = otsu_threshold(&roi);
                morph(&threshold(&roi, t), ksize, order)
            }
        };
        measure_mask(&roi_mask, self.mm_per_px)
    }

    pub fn inspect(&self, img: &GrayImage) -> FrameResult {
        self.inspect_with_mask(img, None)
    }

    /// 使用调用方提供的同尺寸分割掩膜执行检测。
    ///
    /// 该入口用于带配套真值掩膜的数据集回放；调用方必须在结果说明中明确
    /// 掩膜来源，不能伪称为分割模型推理。
    pub fn inspect_with_mask(
        &self,
        img: &GrayImage,
        provided_mask: Option<&BinaryMask>,
    ) -> FrameResult {
        let t0 = Instant::now();
        let mut notes: Vec<String> = Vec::new();

        // 质量门控：太暗/过曝/模糊/低对比度直接"无法判定"，不进入定位与量测。
        let quality = quality_metrics(img);
        if let Some(decision) = decide_quality(&self.cfg, &quality) {
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            return FrameResult {
                rois: Vec::new(),
                measure: None,
                decision,
                timings: Timings {
                    quality_ms: ms,
                    locate_ms: 0.0,
                    measure_ms: 0.0,
                    route_ms: 0.0,
                    total_ms: ms,
                },
                notes,
                route: None,
            };
        }
        let quality_ms = t0.elapsed().as_secs_f64() * 1000.0;

        // 定位：优先推理（若注入），失败/空结果时回退启发式并记录 note（不静默降级）。
        let (rois, mask) = if let Some(det) = &self.detectors.locate {
            match det.detect(&img.data, img.w, img.h) {
                Ok(boxes) if !boxes.is_empty() => (boxes, None),
                Ok(_) => {
                    notes.push("RPN 未检出 RoI，回退启发式定位".into());
                    let (r, m) = locate(img, &self.cfg);
                    (r, Some(m))
                }
                Err(e) => {
                    notes.push(format!("RPN 推理失败：{e}；回退启发式定位"));
                    let (r, m) = locate(img, &self.cfg);
                    (r, Some(m))
                }
            }
        } else {
            let (r, m) = locate(img, &self.cfg);
            (r, Some(m))
        };
        let locate_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        let mut measure = rois
            .first()
            .map(|bbox| self.measure_roi(img, mask.as_ref(), bbox));
        let measure_ms = t1.elapsed().as_secs_f64() * 1000.0;

        let mut decision = decide(&self.cfg, rois.len(), measure.as_ref());

        // 反光复判（可选）：检测到反光框时提示调光，而不是直接判废。
        if let Some(det) = &self.detectors.reflect {
            match det.detect(&img.data, img.w, img.h) {
                Ok(boxes) if !boxes.is_empty() => {
                    decision = glue_core::decide_with_reflection(&self.cfg, decision, boxes.len());
                }
                Ok(_) => {}
                Err(e) => notes.push(format!("YOLO 反光推理失败：{e}")),
            }
        }

        let mut route_result = None;
        let route_started = Instant::now();
        if self.cfg.route_inspection.enabled {
            if let Some(route) = &self.route_template {
                let route_roi = if self.cfg.route_inspection.roi.enabled {
                    rois.first().map(|bbox| {
                        expand_roi(*bbox, img.w, img.h, self.cfg.route_inspection.roi.margin_px)
                    })
                } else {
                    None
                };
                let route_transform = if self.cfg.route_inspection.roi.enabled
                    && self.cfg.route_inspection.roi.route_space == RouteCoordinateSpace::RoiLocal
                {
                    route_roi.map(|roi| {
                        roi_route_transform(roi, self.cfg.route_inspection.nominal_transform())
                    })
                } else {
                    Some(self.cfg.route_inspection.nominal_transform())
                };
                if self.cfg.route_inspection.roi.enabled && route_roi.is_none() {
                    let message = "ROI 门控已启用，但 RPN 未检出可用 ROI".to_string();
                    notes.push(message.clone());
                    decision = Decision {
                        code: VerdictCode::InvalidLocation,
                        width_mm: measure.as_ref().and_then(|item| item.width_mm),
                        message,
                    };
                } else {
                    let (route_mask, mask_degradation) = if let Some(provided) = provided_mask {
                        if provided.w != img.w || provided.h != img.h {
                            notes.push(format!(
                                "配套掩膜尺寸 {}x{} 与图像 {}x{} 不一致，忽略该掩膜",
                                provided.w, provided.h, img.w, img.h
                            ));
                            let t = otsu_threshold(img);
                            (
                                morph(
                                    &threshold(img, t),
                                    self.cfg.preprocess.morph.ksize,
                                    &self.cfg.preprocess.morph.order,
                                ),
                                Some("配套掩膜尺寸不匹配，使用 Otsu 开发掩膜".to_string()),
                            )
                        } else {
                            (
                                provided.clone(),
                                Some("总体胶路检测使用配套真值掩膜（非模型推理）".to_string()),
                            )
                        }
                    } else if let Some(mask) = mask.as_ref() {
                        (mask.clone(), None)
                    } else {
                        let t = otsu_threshold(img);
                        let route_mask = morph(
                            &threshold(img, t),
                            self.cfg.preprocess.morph.ksize,
                            &self.cfg.preprocess.morph.order,
                        );
                        (
                            route_mask,
                            Some(
                                "总体胶路检测使用当前 Otsu 阈值开发掩膜，未接入独立分割模型"
                                    .to_string(),
                            ),
                        )
                    };
                    let mut route = inspect_route_mask_in_roi(
                        &route_mask,
                        route,
                        route_transform.unwrap_or(self.cfg.route_inspection.nominal_transform()),
                        route_roi,
                        &self.cfg.route_inspection,
                    );
                    if let Some(note) = mask_degradation {
                        route.notes.push(note.clone());
                        notes.push(note);
                    }
                    if route.statistics.valid_count > 0 {
                        if let Some(measure) = measure.as_mut() {
                            measure.width_px = route.statistics.median_width_px;
                            measure.width_mm = self.mm_per_px.map(|scale| measure.width_px * scale);
                        }
                    }
                    let width_mm = measure.as_ref().and_then(|item| item.width_mm);
                    decision = Decision {
                        code: route.verdict(),
                        width_mm,
                        message: route.message.clone(),
                    };
                    for note in &route.notes {
                        if !notes.contains(note) {
                            notes.push(note.clone());
                        }
                    }
                    route_result = Some(route);
                }
            } else {
                let message = self
                    .route_error
                    .clone()
                    .unwrap_or_else(|| "总体胶路模板不可用".to_string());
                notes.push(message.clone());
                decision = Decision {
                    code: VerdictCode::InvalidLocation,
                    width_mm: measure.as_ref().and_then(|item| item.width_mm),
                    message,
                };
            }
        }
        let route_ms = route_started.elapsed().as_secs_f64() * 1000.0;

        FrameResult {
            rois,
            measure,
            decision,
            timings: Timings {
                quality_ms,
                locate_ms,
                measure_ms,
                route_ms,
                total_ms: t0.elapsed().as_secs_f64() * 1000.0,
            },
            notes,
            route: route_result,
        }
    }

    pub fn inspect_batch(&self, images: &[GrayImage]) -> Vec<FrameResult> {
        images.par_iter().map(|img| self.inspect(img)).collect()
    }
}

fn expand_roi(roi: BBox, width: usize, height: usize, margin: f64) -> BBox {
    BBox {
        x1: (roi.x1 - margin).max(0.0),
        y1: (roi.y1 - margin).max(0.0),
        x2: (roi.x2 + margin).min(width as f64),
        y2: (roi.y2 + margin).min(height as f64),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Result;
    use glue_core::VerdictCode;

    fn strip(w: usize, h: usize, strip_w: usize) -> GrayImage {
        let mut img = GrayImage::new(w, h, 15);
        let y0 = h / 2 - strip_w / 2;
        for y in y0..y0 + strip_w {
            for x in 10..w - 10 {
                img.set(x, y, 220);
            }
        }
        img
    }

    struct Fixed(Vec<glue_core::BBox>);
    impl ObjectDetector for Fixed {
        fn detect(&self, _gray: &[u8], _w: usize, _h: usize) -> Result<Vec<glue_core::BBox>> {
            Ok(self.0.clone())
        }
    }

    struct Failing;
    impl ObjectDetector for Failing {
        fn detect(&self, _gray: &[u8], _w: usize, _h: usize) -> Result<Vec<glue_core::BBox>> {
            anyhow::bail!("模拟推理失败")
        }
    }

    #[test]
    fn normal_strip_ok() {
        let insp = Inspector::new(Config::default());
        let r = insp.inspect(&strip(320, 120, 10));
        assert_eq!(r.decision.code, VerdictCode::Ok);
        assert_eq!(r.rois.len(), 1);
    }

    #[test]
    fn detector_roi_used_for_measure() {
        let bbox = glue_core::BBox {
            x1: 10.0,
            y1: 55.0,
            x2: 310.0,
            y2: 65.0,
        };
        let insp = Inspector::with_detectors(
            Config::default(),
            Detectors {
                locate: Some(Box::new(Fixed(vec![bbox]))),
                reflect: None,
            },
        );
        let r = insp.inspect(&strip(320, 120, 10));
        let m = r.measure.expect("measure");
        assert!((m.width_px - 10.0).abs() < 1.5, "width={}", m.width_px);
        assert!(r.notes.is_empty());
    }

    #[test]
    fn failing_detector_falls_back_with_note() {
        let insp = Inspector::with_detectors(
            Config::default(),
            Detectors {
                locate: Some(Box::new(Failing)),
                reflect: None,
            },
        );
        let r = insp.inspect(&strip(320, 120, 10));
        assert_eq!(r.decision.code, VerdictCode::Ok);
        assert_eq!(r.rois.len(), 1, "fallback heuristic should find the strip");
        assert!(
            r.notes.iter().any(|n| n.contains("RPN 推理失败")),
            "notes={:?}",
            r.notes
        );
    }

    #[test]
    fn reflection_marks_suspect() {
        let bbox = glue_core::BBox {
            x1: 60.0,
            y1: 55.0,
            x2: 120.0,
            y2: 65.0,
        };
        let insp = Inspector::with_detectors(
            Config::default(),
            Detectors {
                locate: None,
                reflect: Some(Box::new(Fixed(vec![bbox]))),
            },
        );
        let r = insp.inspect(&strip(320, 120, 10));
        assert_eq!(
            r.decision.code,
            VerdictCode::ReflectionSuspect,
            "{}",
            r.decision.message
        );
    }

    #[test]
    fn broken_when_two_rois() {
        let mut img = GrayImage::new(400, 120, 15);
        for y in 50..60 {
            for x in 20..180 {
                img.set(x, y, 220);
            }
            for x in 220..380 {
                img.set(x, y, 220);
            }
        }
        let insp = Inspector::new(Config::default());
        assert_eq!(insp.inspect(&img).decision.code, VerdictCode::Broken);
    }

    #[test]
    fn empty_dark_is_no_quality() {
        let insp = Inspector::new(Config::default());
        let r = insp.inspect(&GrayImage::new(200, 100, 10));
        assert_eq!(r.decision.code, VerdictCode::NoQuality);
    }

    #[test]
    fn textured_but_no_strip_is_no_roi() {
        let (w, h) = (200usize, 100usize);
        let mut img = GrayImage::new(w, h, 60);
        for y in 0..h {
            for x in 0..w {
                if x % 16 < 6 && y % 16 < 6 {
                    img.set(x, y, 200);
                }
            }
        }
        let insp = Inspector::new(Config::default());
        let r = insp.inspect(&img);
        assert_eq!(
            r.decision.code,
            VerdictCode::NoRoi,
            "message={}",
            r.decision.message
        );
    }

    #[test]
    fn overexposed_is_no_quality() {
        let insp = Inspector::new(Config::default());
        assert_eq!(
            insp.inspect(&GrayImage::new(200, 100, 250)).decision.code,
            VerdictCode::NoQuality
        );
    }

    #[test]
    fn blurred_strip_is_no_quality() {
        let img = strip(320, 120, 10);
        let (w, h) = (img.w, img.h);
        let r = 12usize;
        let mut blurred = GrayImage::new(w, h, 0);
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
                blurred.set(x, y, (sum / cnt) as u8);
            }
        }
        let insp = Inspector::new(Config::default());
        assert_eq!(insp.inspect(&blurred).decision.code, VerdictCode::NoQuality);
    }

    fn write_test_route_with(x0: f64, y0: f64, length_px: f64) -> std::path::PathBuf {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT_ROUTE: AtomicU64 = AtomicU64::new(0);
        std::fs::create_dir_all("target").ok();
        let suffix = NEXT_ROUTE.fetch_add(1, Ordering::Relaxed);
        let path = std::path::Path::new("target").join(format!(
            "route_edge_pair_{}_{}.json",
            std::process::id(),
            suffix
        ));
        let count = 51;
        let s: Vec<f64> = (0..count)
            .map(|index| index as f64 / (count - 1) as f64)
            .collect();
        let x: Vec<f64> = s.iter().map(|value| x0 + value * length_px).collect();
        let y = vec![y0; count];
        let tangent_x = vec![1.0; count];
        let tangent_y = vec![0.0; count];
        let normal_x = vec![0.0; count];
        let normal_y = vec![1.0; count];
        let width_px = vec![10.0; count];
        let payload = serde_json::json!({
            "route_id": "pipeline-test",
            "s": s,
            "x": x,
            "y": y,
            "tangent_x": tangent_x,
            "tangent_y": tangent_y,
            "normal_x": normal_x,
            "normal_y": normal_y,
            "width_px": width_px,
            "length_px": length_px
        });
        std::fs::write(&path, serde_json::to_vec(&payload).unwrap()).unwrap();
        path
    }

    fn write_test_route() -> std::path::PathBuf {
        write_test_route_with(20.0, 60.0, 280.0)
    }

    #[test]
    fn route_inspection_overrides_decision_and_reports_summary() {
        let route_path = write_test_route();
        let mut cfg = Config::default();
        cfg.route_inspection.enabled = true;
        cfg.route_inspection.route_path = Some(route_path.to_string_lossy().into_owned());
        let insp = Inspector::new(cfg);
        let result = insp.inspect(&strip(320, 120, 10));
        let route = result.route.expect("route result");
        assert_eq!(result.decision.code, VerdictCode::Ok);
        assert_eq!(route.verdict_code, "OK");
        assert!(!route.calipers.is_empty());
        assert!(result.timings.route_ms >= 0.0);
        let _ = std::fs::remove_file(route_path);
    }

    #[test]
    fn route_inspection_accepts_explicit_truth_mask_with_note() {
        let route_path = write_test_route();
        let mut cfg = Config::default();
        cfg.route_inspection.enabled = true;
        cfg.route_inspection.route_path = Some(route_path.to_string_lossy().into_owned());
        let insp = Inspector::new(cfg);
        let image = strip(320, 120, 10);
        let mask = threshold(&image, 128);
        let result = insp.inspect_with_mask(&image, Some(&mask));
        assert_eq!(result.decision.code, VerdictCode::Ok);
        assert!(result.route.is_some());
        assert!(
            result
                .notes
                .iter()
                .any(|note| note.contains("配套真值掩膜")),
            "notes={:?}",
            result.notes
        );
        let _ = std::fs::remove_file(route_path);
    }

    #[test]
    fn enabled_route_without_template_fails_closed() {
        let mut cfg = Config::default();
        cfg.route_inspection.enabled = true;
        let insp = Inspector::new(cfg);
        let result = insp.inspect(&strip(320, 120, 10));
        assert_eq!(result.decision.code, VerdictCode::InvalidLocation);
        assert!(result.route.is_none());
        assert!(
            result.notes.iter().any(|note| note.contains("route_path")),
            "notes={:?}",
            result.notes
        );
    }

    #[test]
    fn roi_local_route_moves_with_rpn_roi_and_stays_inside() {
        let route_path = write_test_route_with(0.0, 30.0, 240.0);
        let mut cfg = Config::default();
        cfg.route_inspection.enabled = true;
        cfg.route_inspection.route_path = Some(route_path.to_string_lossy().into_owned());
        cfg.route_inspection.roi.enabled = true;
        cfg.route_inspection.roi.margin_px = 0.0;
        cfg.route_inspection.roi.route_space = RouteCoordinateSpace::RoiLocal;
        let roi = BBox {
            x1: 40.0,
            y1: 30.0,
            x2: 280.0,
            y2: 90.0,
        };
        let insp = Inspector::with_detectors(
            cfg,
            Detectors {
                locate: Some(Box::new(Fixed(vec![roi]))),
                reflect: None,
            },
        );
        let result = insp.inspect(&strip(320, 120, 10));
        let route = result.route.expect("route result");
        assert_eq!(result.decision.code, VerdictCode::Ok);
        assert_eq!(route.roi, Some(roi));
        assert!(!route.calipers.is_empty());
        for caliper in &route.calipers {
            assert!(caliper.center[0] >= roi.x1 && caliper.center[0] <= roi.x2);
            assert!(caliper.center[1] >= roi.y1 && caliper.center[1] <= roi.y2);
        }
        let _ = std::fs::remove_file(route_path);
    }
}
