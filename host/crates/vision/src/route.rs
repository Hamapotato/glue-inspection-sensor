//! 总体胶路理论卡尺、边缘对搜索、受限位姿修正和缺陷判定。
//!
//! Rust 语义对齐 `feat/route-edge-pair-inspection` 的 `algo/route_model.py` 与
//! `algo/edge_pair.py`。卡尺位置来自标准胶路，不根据当前帧骨架反向定义。

use std::path::Path;

use anyhow::{bail, Context, Result};
use glue_core::{
    BBox, RouteCaliper, RouteDefect, RouteEdgeSample, RouteInspectionCfg, RouteInspectionSummary,
    RoutePoseResult, RouteStatistics,
};
use serde::Deserialize;

use crate::BinaryMask;

type Point = [f64; 2];
type Affine2D = [[f64; 3]; 2];

#[derive(Debug, Clone)]
pub struct RouteTemplate {
    pub route_id: String,
    pub s: Vec<f64>,
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub tangent_x: Vec<f64>,
    pub tangent_y: Vec<f64>,
    pub normal_x: Vec<f64>,
    pub normal_y: Vec<f64>,
    pub width_px: Vec<f64>,
    pub length_px: f64,
}

#[derive(Deserialize)]
struct RouteTemplateJson {
    route_id: String,
    s: Vec<f64>,
    x: Vec<f64>,
    y: Vec<f64>,
    tangent_x: Vec<f64>,
    tangent_y: Vec<f64>,
    normal_x: Vec<f64>,
    normal_y: Vec<f64>,
    width_px: Vec<f64>,
    length_px: f64,
}

impl RouteTemplate {
    pub fn from_json(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("读取标准胶路失败：{}", path.display()))?;
        let raw: RouteTemplateJson = serde_json::from_str(&text)
            .with_context(|| format!("解析标准胶路 JSON 失败：{}", path.display()))?;
        let lengths = [
            raw.s.len(),
            raw.x.len(),
            raw.y.len(),
            raw.tangent_x.len(),
            raw.tangent_y.len(),
            raw.normal_x.len(),
            raw.normal_y.len(),
            raw.width_px.len(),
        ];
        if lengths.iter().any(|&len| len != lengths[0]) || lengths[0] < 2 {
            bail!("route.json 中路线数组长度必须一致且至少为 2");
        }
        if !raw.length_px.is_finite() || raw.length_px <= 0.0 {
            bail!("route.json 的 length_px 必须为正数");
        }
        if raw.s.windows(2).any(|pair| pair[1] < pair[0]) {
            bail!("route.json 的 s 必须按非递减顺序排列");
        }
        Ok(Self {
            route_id: raw.route_id,
            s: raw.s,
            x: raw.x,
            y: raw.y,
            tangent_x: raw.tangent_x,
            tangent_y: raw.tangent_y,
            normal_x: raw.normal_x,
            normal_y: raw.normal_y,
            width_px: raw.width_px,
            length_px: raw.length_px,
        })
    }
}

#[derive(Debug, Clone)]
struct CaliperSpec {
    index: usize,
    s: f64,
    center: Point,
    normal: Point,
    ideal_width_px: f64,
    length_px: f64,
}

#[derive(Debug, Clone, Copy)]
struct RigidTransform2D {
    angle_rad: f64,
    tx: f64,
    ty: f64,
}

impl Default for RigidTransform2D {
    fn default() -> Self {
        Self {
            angle_rad: 0.0,
            tx: 0.0,
            ty: 0.0,
        }
    }
}

impl RigidTransform2D {
    fn apply_point(self, point: Point) -> Point {
        let (sin, cos) = self.angle_rad.sin_cos();
        [
            cos * point[0] - sin * point[1] + self.tx,
            sin * point[0] + cos * point[1] + self.ty,
        ]
    }

    fn apply_vector(self, vector: Point) -> Point {
        let (sin, cos) = self.angle_rad.sin_cos();
        [
            cos * vector[0] - sin * vector[1],
            sin * vector[0] + cos * vector[1],
        ]
    }
}

#[derive(Debug, Clone)]
struct PoseEstimate {
    valid: bool,
    transform: RigidTransform2D,
    inlier_ratio: f64,
    robust_residual_px: f64,
    sample_count: usize,
    reason: String,
    basis: String,
}

impl PoseEstimate {
    fn invalid(sample_count: usize, reason: &str) -> Self {
        Self {
            valid: false,
            transform: RigidTransform2D::default(),
            inlier_ratio: 0.0,
            robust_residual_px: f64::INFINITY,
            sample_count,
            reason: reason.to_string(),
            basis: "glue_mask_constrained_registration".to_string(),
        }
    }

    fn to_core(&self) -> RoutePoseResult {
        RoutePoseResult {
            valid: self.valid,
            angle_deg: self.transform.angle_rad.to_degrees(),
            tx: self.transform.tx,
            ty: self.transform.ty,
            inlier_ratio: self.inlier_ratio,
            robust_residual_px: self.robust_residual_px,
            sample_count: self.sample_count,
            reason: self.reason.clone(),
            basis: self.basis.clone(),
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct Candidate {
    start_distance: f64,
    end_distance: f64,
    strength: f64,
}

impl Candidate {
    fn width(self) -> f64 {
        self.end_distance - self.start_distance
    }

    fn midpoint_distance(self) -> f64 {
        0.5 * (self.start_distance + self.end_distance)
    }
}

fn transform_points(points: &[Point], transform: Affine2D) -> Vec<Point> {
    points
        .iter()
        .map(|point| {
            [
                transform[0][0] * point[0] + transform[0][1] * point[1] + transform[0][2],
                transform[1][0] * point[0] + transform[1][1] * point[1] + transform[1][2],
            ]
        })
        .collect()
}

fn transform_vector(vector: Point, transform: Affine2D) -> Point {
    let x = transform[0][0] * vector[0] + transform[0][1] * vector[1];
    let y = transform[1][0] * vector[0] + transform[1][1] * vector[1];
    let norm = x.hypot(y);
    if norm <= 1e-12 {
        [x, y]
    } else {
        [x / norm, y / norm]
    }
}

fn compose_affine(outer: Affine2D, inner: Affine2D) -> Affine2D {
    [
        [
            outer[0][0] * inner[0][0] + outer[0][1] * inner[1][0],
            outer[0][0] * inner[0][1] + outer[0][1] * inner[1][1],
            outer[0][0] * inner[0][2] + outer[0][1] * inner[1][2] + outer[0][2],
        ],
        [
            outer[1][0] * inner[0][0] + outer[1][1] * inner[1][0],
            outer[1][0] * inner[0][1] + outer[1][1] * inner[1][1],
            outer[1][0] * inner[0][2] + outer[1][1] * inner[1][2] + outer[1][2],
        ],
    ]
}

pub fn roi_route_transform(roi: BBox, nominal_transform: Affine2D) -> Affine2D {
    compose_affine([[1.0, 0.0, roi.x1], [0.0, 1.0, roi.y1]], nominal_transform)
}

fn point_in_roi(point: Point, roi: Option<BBox>) -> bool {
    roi.map_or(true, |bounds| {
        point[0] >= bounds.x1
            && point[0] <= bounds.x2
            && point[1] >= bounds.y1
            && point[1] <= bounds.y2
    })
}

fn segment_in_roi(center: Point, normal: Point, half_length: f64, roi: Option<BBox>) -> bool {
    let start = [
        center[0] - normal[0] * half_length,
        center[1] - normal[1] * half_length,
    ];
    let end = [
        center[0] + normal[0] * half_length,
        center[1] + normal[1] * half_length,
    ];
    point_in_roi(start, roi) && point_in_roi(end, roi)
}

fn longest_true_run(values: &[bool]) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize)> = None;
    let mut index = 0;
    while index < values.len() {
        if !values[index] {
            index += 1;
            continue;
        }
        let mut end = index;
        while end + 1 < values.len() && values[end + 1] {
            end += 1;
        }
        if best.map_or(true, |(start, old_end)| end - index > old_end - start) {
            best = Some((index, end));
        }
        index = end + 1;
    }
    best
}

fn interpolate(value: f64, xs: &[f64], ys: &[f64]) -> f64 {
    if value <= xs[0] {
        return ys[0];
    }
    let last = xs.len() - 1;
    if value >= xs[last] {
        return ys[last];
    }
    let upper = xs.partition_point(|&item| item < value).min(last);
    let lower = upper.saturating_sub(1);
    let span = xs[upper] - xs[lower];
    if span.abs() <= 1e-12 {
        ys[lower]
    } else {
        let t = (value - xs[lower]) / span;
        ys[lower] + t * (ys[upper] - ys[lower])
    }
}

fn normalize(point: Point) -> Point {
    let norm = point[0].hypot(point[1]);
    if norm <= 1e-12 {
        [0.0, 0.0]
    } else {
        [point[0] / norm, point[1] / norm]
    }
}

fn interpolate_route(
    route: &RouteTemplate,
    transform: Affine2D,
    s_values: &[f64],
) -> (Vec<Point>, Vec<Point>, Vec<f64>) {
    let world_centers: Vec<Point> = route
        .x
        .iter()
        .zip(&route.y)
        .map(|(&x, &y)| [x, y])
        .collect();
    let local_centers = transform_points(&world_centers, transform);
    let local_normals: Vec<Point> = route
        .normal_x
        .iter()
        .zip(&route.normal_y)
        .map(|(&x, &y)| transform_vector([x, y], transform))
        .collect();
    let center_x: Vec<f64> = local_centers.iter().map(|point| point[0]).collect();
    let center_y: Vec<f64> = local_centers.iter().map(|point| point[1]).collect();
    let normal_x: Vec<f64> = local_normals.iter().map(|point| point[0]).collect();
    let normal_y: Vec<f64> = local_normals.iter().map(|point| point[1]).collect();

    let mut centers = Vec::with_capacity(s_values.len());
    let mut normals = Vec::with_capacity(s_values.len());
    let mut widths = Vec::with_capacity(s_values.len());
    for &s_value in s_values {
        centers.push([
            interpolate(s_value, &route.s, &center_x),
            interpolate(s_value, &route.s, &center_y),
        ]);
        normals.push(normalize([
            interpolate(s_value, &route.s, &normal_x),
            interpolate(s_value, &route.s, &normal_y),
        ]));
        widths.push(interpolate(s_value, &route.s, &route.width_px));
    }
    (centers, normals, widths)
}

fn build_route_calipers(
    route: &RouteTemplate,
    transform: Affine2D,
    image_size: (usize, usize),
    roi: Option<BBox>,
    cfg: &RouteInspectionCfg,
    length_factor: f64,
) -> Vec<CaliperSpec> {
    let (image_width, image_height) = image_size;
    let margin = cfg.geometry.image_edge_margin_px;
    let world_centers: Vec<Point> = route
        .x
        .iter()
        .zip(&route.y)
        .map(|(&x, &y)| [x, y])
        .collect();
    let local_centers = transform_points(&world_centers, transform);
    let visible: Vec<bool> = local_centers
        .iter()
        .map(|point| {
            point[0] >= margin
                && point[0] < image_width as f64 - margin
                && point[1] >= margin
                && point[1] < image_height as f64 - margin
        })
        .zip(local_centers.iter())
        .map(|(image_visible, &center)| image_visible && point_in_roi(center, roi))
        .collect::<Vec<_>>();
    let Some((start_index, end_index)) = longest_true_run(&visible) else {
        return Vec::new();
    };
    let s_start = route.s[start_index];
    let s_end = route.s[end_index];
    let local_arc_length = (route.length_px * (s_end - s_start)).max(0.0);
    let step_px = cfg.geometry.step_px.max(1e-6);
    let sample_count = ((local_arc_length / step_px).floor() as usize + 1).max(2);
    let mut s_values = Vec::with_capacity(sample_count);
    for index in 0..sample_count {
        let fraction = index as f64 / (sample_count - 1) as f64;
        s_values.push(s_start + fraction * (s_end - s_start));
    }
    let (centers, normals, widths) = interpolate_route(route, transform, &s_values);
    let mut calipers: Vec<CaliperSpec> = s_values
        .into_iter()
        .zip(centers)
        .zip(normals)
        .zip(widths)
        .enumerate()
        .map(
            |(index, (((s, center), normal), ideal_width_px))| CaliperSpec {
                index,
                s,
                center,
                normal,
                ideal_width_px,
                length_px: ideal_width_px * length_factor,
            },
        )
        .collect();
    calipers.retain(|caliper| {
        segment_in_roi(caliper.center, caliper.normal, caliper.length_px / 2.0, roi)
    });
    calipers
}

fn transform_calipers(
    calipers: &[CaliperSpec],
    transform: RigidTransform2D,
    length_factor: f64,
) -> Vec<CaliperSpec> {
    calipers
        .iter()
        .map(|caliper| CaliperSpec {
            index: caliper.index,
            s: caliper.s,
            center: transform.apply_point(caliper.center),
            normal: normalize(transform.apply_vector(caliper.normal)),
            ideal_width_px: caliper.ideal_width_px,
            length_px: caliper.ideal_width_px * length_factor,
        })
        .collect()
}

fn sample_mask_bilinear(mask: &BinaryMask, coordinates: &[Point], roi: Option<BBox>) -> Vec<f64> {
    if mask.w == 0 || mask.h == 0 {
        return vec![0.0; coordinates.len()];
    }
    let max_x = mask.w.saturating_sub(1) as f64;
    let max_y = mask.h.saturating_sub(1) as f64;
    coordinates
        .iter()
        .map(|&[x, y]| {
            if !point_in_roi([x, y], roi) {
                return 0.0;
            }
            if x < 0.0 || x > max_x || y < 0.0 || y > max_y {
                return 0.0;
            }
            let x0 = x.floor() as usize;
            let y0 = y.floor() as usize;
            let x1 = (x0 + 1).min(mask.w - 1);
            let y1 = (y0 + 1).min(mask.h - 1);
            let dx = x - x0 as f64;
            let dy = y - y0 as f64;
            let value = |px: usize, py: usize| {
                if mask.data[py * mask.w + px] {
                    1.0
                } else {
                    0.0
                }
            };
            value(x0, y0) * (1.0 - dx) * (1.0 - dy)
                + value(x1, y0) * dx * (1.0 - dy)
                + value(x0, y1) * (1.0 - dx) * dy
                + value(x1, y1) * dx * dy
        })
        .collect()
}

fn refine_crossing(
    distance_a: f64,
    value_a: f64,
    distance_b: f64,
    value_b: f64,
    threshold: f64,
) -> f64 {
    let denominator = value_b - value_a;
    if denominator.abs() <= 1e-12 {
        return 0.5 * (distance_a + distance_b);
    }
    let fraction = ((threshold - value_a) / denominator).clamp(0.0, 1.0);
    distance_a + fraction * (distance_b - distance_a)
}

fn foreground_candidates(
    values: &[f64],
    distances: &[f64],
    ideal_width_px: f64,
    cfg: &RouteInspectionCfg,
) -> Vec<Candidate> {
    let min_width = ideal_width_px * cfg.geometry.min_pair_ratio;
    let max_width = ideal_width_px * cfg.geometry.max_pair_ratio;
    let threshold = cfg.geometry.mask_foreground_threshold;
    let mut candidates = Vec::new();
    let mut entry: Option<(f64, f64)> = None;
    let mut strength = 0.0;
    for index in 1..values.len() {
        let previous_inside = values[index - 1] >= threshold;
        let current_inside = values[index] >= threshold;
        if !previous_inside && current_inside {
            let entry_distance = refine_crossing(
                distances[index - 1],
                values[index - 1],
                distances[index],
                values[index],
                threshold,
            );
            entry = Some((entry_distance, values[index]));
            strength = (values[index] - values[index - 1]).abs();
        } else if previous_inside && !current_inside {
            if let Some((entry_distance, _)) = entry {
                let exit_distance = refine_crossing(
                    distances[index],
                    values[index],
                    distances[index - 1],
                    values[index - 1],
                    threshold,
                );
                let current_strength = (values[index - 1] - values[index]).abs();
                let candidate = Candidate {
                    start_distance: entry_distance,
                    end_distance: exit_distance,
                    strength: strength.max(current_strength),
                };
                if candidate.width() >= min_width && candidate.width() <= max_width {
                    candidates.push(candidate);
                }
                entry = None;
                strength = 0.0;
            }
        }
    }
    candidates
}

fn candidate_cost(
    candidate: Candidate,
    search_half_px: f64,
    ideal_width_px: f64,
    cfg: &RouteInspectionCfg,
    previous_midpoint_distance: Option<f64>,
) -> f64 {
    let measure = &cfg.measure;
    let search = search_half_px.max(1e-6);
    let ideal = ideal_width_px.max(1e-6);
    let mut cost = measure.midpoint_cost_weight * candidate.midpoint_distance().abs() / search
        + measure.width_cost_weight * (candidate.width() - ideal_width_px).abs() / ideal
        - measure.strength_cost_weight * candidate.strength;
    if let Some(previous) = previous_midpoint_distance {
        cost +=
            measure.continuity_weight * (candidate.midpoint_distance() - previous).abs() / search;
    }
    cost
}

fn measure_edge_pairs(
    mask: &BinaryMask,
    calipers: &[CaliperSpec],
    roi: Option<BBox>,
    cfg: &RouteInspectionCfg,
) -> Vec<RouteEdgeSample> {
    let ray_step = cfg.geometry.ray_step_px.max(1e-6);
    let mut samples = Vec::with_capacity(calipers.len());
    let mut previous_midpoint_distance: Option<f64> = None;
    for caliper in calipers {
        let search_half = (caliper.length_px / 2.0).max(ray_step);
        let mut distances = Vec::new();
        let mut distance = -search_half;
        while distance <= search_half + ray_step * 0.5 {
            distances.push(distance);
            distance += ray_step;
        }
        let coordinates: Vec<Point> = distances
            .iter()
            .map(|&offset| {
                [
                    caliper.center[0] + caliper.normal[0] * offset,
                    caliper.center[1] + caliper.normal[1] * offset,
                ]
            })
            .collect();
        let values = sample_mask_bilinear(mask, &coordinates, roi);
        let candidates = foreground_candidates(&values, &distances, caliper.ideal_width_px, cfg);
        let Some(best) = candidates.into_iter().min_by(|left, right| {
            candidate_cost(
                *left,
                search_half,
                caliper.ideal_width_px,
                cfg,
                previous_midpoint_distance,
            )
            .total_cmp(&candidate_cost(
                *right,
                search_half,
                caliper.ideal_width_px,
                cfg,
                previous_midpoint_distance,
            ))
        }) else {
            previous_midpoint_distance = None;
            samples.push(RouteEdgeSample {
                index: caliper.index,
                s: caliper.s,
                center: caliper.center,
                normal: caliper.normal,
                ideal_width_px: caliper.ideal_width_px,
                left: None,
                right: None,
                midpoint: None,
                width_px: None,
                width_ratio: None,
                signed_offset_px: None,
                edge_strength: 0.0,
                status: "MISSING_EDGE_PAIR".to_string(),
            });
            continue;
        };
        let left = [
            caliper.center[0] + caliper.normal[0] * best.start_distance,
            caliper.center[1] + caliper.normal[1] * best.start_distance,
        ];
        let right = [
            caliper.center[0] + caliper.normal[0] * best.end_distance,
            caliper.center[1] + caliper.normal[1] * best.end_distance,
        ];
        let midpoint_distance = best.midpoint_distance();
        let midpoint = [
            caliper.center[0] + caliper.normal[0] * midpoint_distance,
            caliper.center[1] + caliper.normal[1] * midpoint_distance,
        ];
        previous_midpoint_distance = Some(midpoint_distance);
        samples.push(RouteEdgeSample {
            index: caliper.index,
            s: caliper.s,
            center: caliper.center,
            normal: caliper.normal,
            ideal_width_px: caliper.ideal_width_px,
            left: Some(left),
            right: Some(right),
            midpoint: Some(midpoint),
            width_px: Some(best.width()),
            width_ratio: (caliper.ideal_width_px > 0.0)
                .then(|| best.width() / caliper.ideal_width_px),
            signed_offset_px: Some(midpoint_distance),
            edge_strength: best.strength,
            status: "OK".to_string(),
        });
    }
    samples
}

fn fit_rigid_transform(
    source: &[Point],
    target: &[Point],
    weights: Option<&[f64]>,
) -> RigidTransform2D {
    let count = source.len().min(target.len());
    if count == 0 {
        return RigidTransform2D::default();
    }
    let weight = |index: usize| weights.map_or(1.0, |items| items[index]);
    let total: f64 = (0..count).map(weight).sum();
    if total <= 1e-12 {
        return RigidTransform2D::default();
    }
    let mut src_center = [0.0, 0.0];
    let mut dst_center = [0.0, 0.0];
    for index in 0..count {
        let w = weight(index);
        src_center[0] += source[index][0] * w;
        src_center[1] += source[index][1] * w;
        dst_center[0] += target[index][0] * w;
        dst_center[1] += target[index][1] * w;
    }
    src_center[0] /= total;
    src_center[1] /= total;
    dst_center[0] /= total;
    dst_center[1] /= total;
    let mut cosine_term = 0.0;
    let mut sine_term = 0.0;
    for index in 0..count {
        let w = weight(index);
        let src = [
            source[index][0] - src_center[0],
            source[index][1] - src_center[1],
        ];
        let dst = [
            target[index][0] - dst_center[0],
            target[index][1] - dst_center[1],
        ];
        cosine_term += w * (src[0] * dst[0] + src[1] * dst[1]);
        sine_term += w * (src[0] * dst[1] - src[1] * dst[0]);
    }
    let angle = sine_term.atan2(cosine_term);
    let (sin, cos) = angle.sin_cos();
    let tx = dst_center[0] - (cos * src_center[0] - sin * src_center[1]);
    let ty = dst_center[1] - (sin * src_center[0] + cos * src_center[1]);
    RigidTransform2D {
        angle_rad: angle,
        tx,
        ty,
    }
}

fn transform_residuals(
    transform: RigidTransform2D,
    source: &[Point],
    target: &[Point],
) -> Vec<f64> {
    source
        .iter()
        .zip(target)
        .map(|(&src, &dst)| {
            let transformed = transform.apply_point(src);
            (transformed[0] - dst[0]).hypot(transformed[1] - dst[1])
        })
        .collect()
}

fn transform_within_limits(transform: RigidTransform2D, cfg: &RouteInspectionCfg) -> bool {
    transform.angle_rad.abs() <= cfg.pose.max_rotation_deg.to_radians()
        && transform.tx.hypot(transform.ty) <= cfg.pose.max_translation_px
}

fn pair_hypothesis(
    source_a: Point,
    source_b: Point,
    target_a: Point,
    target_b: Point,
) -> Option<RigidTransform2D> {
    let source_vector = [source_b[0] - source_a[0], source_b[1] - source_a[1]];
    let target_vector = [target_b[0] - target_a[0], target_b[1] - target_a[1]];
    let source_length = source_vector[0].hypot(source_vector[1]);
    let target_length = target_vector[0].hypot(target_vector[1]);
    if source_length <= 1e-9 || target_length <= 1e-9 {
        return None;
    }
    if (source_length - target_length).abs() > (source_length * 0.08).max(1.0) {
        return None;
    }
    let angle = target_vector[1].atan2(target_vector[0]) - source_vector[1].atan2(source_vector[0]);
    let (sin, cos) = angle.sin_cos();
    let source_center = [
        0.5 * (source_a[0] + source_b[0]),
        0.5 * (source_a[1] + source_b[1]),
    ];
    let target_center = [
        0.5 * (target_a[0] + target_b[0]),
        0.5 * (target_a[1] + target_b[1]),
    ];
    let tx = target_center[0] - (cos * source_center[0] - sin * source_center[1]);
    let ty = target_center[1] - (sin * source_center[0] + cos * source_center[1]);
    Some(RigidTransform2D {
        angle_rad: angle,
        tx,
        ty,
    })
}

fn refine_pose_irls(
    initial: RigidTransform2D,
    source: &[Point],
    target: &[Point],
    cfg: &RouteInspectionCfg,
) -> Option<RigidTransform2D> {
    let cutoff = cfg.pose.robust_cutoff_px.max(1e-6);
    let mut refined = initial;
    for _ in 0..cfg.pose.iterations {
        let residuals = transform_residuals(refined, source, target);
        let weights: Vec<f64> = residuals
            .iter()
            .map(|residual| 1.0 / (1.0 + (residual / cutoff).powi(2)))
            .collect();
        refined = fit_rigid_transform(source, target, Some(&weights));
        if !transform_within_limits(refined, cfg) {
            return None;
        }
    }
    Some(refined)
}

fn median(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let middle = sorted.len() / 2;
    if sorted.len() % 2 == 0 {
        0.5 * (sorted[middle - 1] + sorted[middle])
    } else {
        sorted[middle]
    }
}

fn finalize_pose(
    transform: RigidTransform2D,
    source: &[Point],
    target: &[Point],
    cfg: &RouteInspectionCfg,
) -> PoseEstimate {
    let residuals = transform_residuals(transform, source, target);
    let inliers = residuals
        .iter()
        .filter(|residual| **residual <= cfg.pose.inlier_threshold_px)
        .count();
    let inlier_ratio = inliers as f64 / residuals.len().max(1) as f64;
    let robust_residual = median(&residuals);
    PoseEstimate {
        valid: inlier_ratio >= cfg.pose.min_inlier_ratio,
        transform,
        inlier_ratio,
        robust_residual_px: robust_residual,
        sample_count: source.len(),
        reason: if inlier_ratio >= cfg.pose.min_inlier_ratio {
            "OK".to_string()
        } else {
            "POSE_INLIER_RATIO_LOW".to_string()
        },
        basis: "glue_mask_constrained_registration".to_string(),
    }
}

struct XorShift64(u64);

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            seed
        })
    }

    fn next(&mut self) -> u64 {
        let mut value = self.0;
        value ^= value << 13;
        value ^= value >> 7;
        value ^= value << 17;
        self.0 = value;
        value
    }

    fn index(&mut self, upper: usize) -> usize {
        if upper <= 1 {
            0
        } else {
            (self.next() as usize) % upper
        }
    }
}

fn estimate_constrained_rigid_pose(
    source: &[Point],
    target: &[Point],
    cfg: &RouteInspectionCfg,
) -> PoseEstimate {
    if source.len() < cfg.pose.min_samples || source.len() != target.len() {
        return PoseEstimate::invalid(source.len(), "INSUFFICIENT_POSE_SAMPLES");
    }
    let initial = fit_rigid_transform(source, target, None);
    if transform_within_limits(initial, cfg) {
        if let Some(refined) = refine_pose_irls(initial, source, target, cfg) {
            let fast = finalize_pose(refined, source, target, cfg);
            if fast.valid {
                return fast;
            }
        }
    }

    let hypotheses = cfg.pose.max_pair_hypotheses.max(1);
    let mut rng = XorShift64::new((source.len() * 1009 + cfg.pose.min_samples) as u64);
    let mut best_transform: Option<RigidTransform2D> = None;
    let mut best_score = -1.0;
    for _ in 0..hypotheses * 4 {
        if source.len() < 2 {
            break;
        }
        let left = rng.index(source.len() - 1);
        let right = left + 1 + rng.index(source.len() - left - 1);
        let pair_distance =
            (source[right][0] - source[left][0]).hypot(source[right][1] - source[left][1]);
        if pair_distance < cfg.pose.min_pair_distance_px {
            continue;
        }
        let Some(hypothesis) =
            pair_hypothesis(source[left], source[right], target[left], target[right])
        else {
            continue;
        };
        if !transform_within_limits(hypothesis, cfg) {
            continue;
        }
        let residuals = transform_residuals(hypothesis, source, target);
        let inliers: Vec<usize> = residuals
            .iter()
            .enumerate()
            .filter(|(_, residual)| **residual <= cfg.pose.inlier_threshold_px)
            .map(|(index, _)| index)
            .collect();
        if inliers.is_empty() {
            continue;
        }
        let score: f64 = residuals
            .iter()
            .map(|residual| (cfg.pose.inlier_threshold_px - residual).max(0.0))
            .sum();
        if score > best_score {
            best_score = score;
            let inlier_source: Vec<Point> = inliers.iter().map(|&i| source[i]).collect();
            let inlier_target: Vec<Point> = inliers.iter().map(|&i| target[i]).collect();
            best_transform = Some(fit_rigid_transform(&inlier_source, &inlier_target, None));
        }
    }
    let Some(best) = best_transform else {
        return PoseEstimate::invalid(source.len(), "POSE_OUT_OF_RANGE");
    };
    let Some(refined) = refine_pose_irls(best, source, target, cfg) else {
        return PoseEstimate::invalid(source.len(), "POSE_OUT_OF_RANGE");
    };
    finalize_pose(refined, source, target, cfg)
}

fn boolean_runs(values: &[bool]) -> Vec<(usize, usize)> {
    let mut runs = Vec::new();
    let mut index = 0;
    while index < values.len() {
        if !values[index] {
            index += 1;
            continue;
        }
        let mut end = index;
        while end + 1 < values.len() && values[end + 1] {
            end += 1;
        }
        runs.push((index, end));
        index = end + 1;
    }
    runs
}

fn push_defect(
    defects: &mut Vec<RouteDefect>,
    samples: &[RouteEdgeSample],
    run: (usize, usize),
    kind: &str,
    code: &str,
) {
    let (start, end) = run;
    defects.push(RouteDefect {
        kind: kind.to_string(),
        code: code.to_string(),
        start_index: samples[start].index,
        end_index: samples[end].index,
        sample_count: end - start + 1,
        s_start: samples[start].s,
        s_end: samples[end].s,
    });
}

fn classify_defects(samples: &[RouteEdgeSample], cfg: &RouteInspectionCfg) -> Vec<RouteDefect> {
    let minimum_run = cfg.decide.min_defect_samples;
    let mut defects = Vec::new();

    let break_flags: Vec<bool> = samples.iter().map(|sample| !sample.valid()).collect();
    for run in boolean_runs(&break_flags) {
        if run.1 - run.0 + 1 >= minimum_run {
            push_defect(&mut defects, samples, run, "break", "BROKEN");
        }
    }

    let narrow_flags: Vec<bool> = samples
        .iter()
        .map(|sample| {
            sample.valid()
                && sample
                    .width_ratio
                    .is_some_and(|ratio| ratio < cfg.decide.width_low_ratio)
        })
        .collect();
    for run in boolean_runs(&narrow_flags) {
        if run.1 - run.0 + 1 >= minimum_run {
            push_defect(&mut defects, samples, run, "width", "TOO_NARROW");
        }
    }

    let wide_flags: Vec<bool> = samples
        .iter()
        .map(|sample| {
            sample.valid()
                && sample
                    .width_ratio
                    .is_some_and(|ratio| ratio > cfg.decide.width_high_ratio)
        })
        .collect();
    for run in boolean_runs(&wide_flags) {
        if run.1 - run.0 + 1 >= minimum_run {
            push_defect(&mut defects, samples, run, "width", "TOO_WIDE");
        }
    }

    let position_flags: Vec<bool> = samples
        .iter()
        .map(|sample| {
            sample.valid()
                && sample.signed_offset_px.is_some_and(|offset| {
                    offset.abs() > sample.ideal_width_px * cfg.decide.position_alarm_width_factor
                })
        })
        .collect();
    for run in boolean_runs(&position_flags) {
        if run.1 - run.0 + 1 >= minimum_run {
            push_defect(&mut defects, samples, run, "bend", "BENT");
        }
    }

    let mut step_flags = vec![false; samples.len()];
    for index in 1..samples.len() {
        let previous = &samples[index - 1];
        let current = &samples[index];
        if !previous.valid() || !current.valid() {
            continue;
        }
        let (Some(previous_offset), Some(current_offset)) =
            (previous.signed_offset_px, current.signed_offset_px)
        else {
            continue;
        };
        let threshold = current.ideal_width_px * cfg.decide.step_alarm_width_factor;
        if (current_offset - previous_offset).abs() > threshold {
            step_flags[index] = true;
        }
    }
    for run in boolean_runs(&step_flags) {
        if run.1 - run.0 + 1 >= cfg.decide.min_step_transitions {
            push_defect(&mut defects, samples, run, "step", "STEP");
        }
    }
    defects
}

fn statistics(samples: &[RouteEdgeSample]) -> RouteStatistics {
    let valid: Vec<&RouteEdgeSample> = samples.iter().filter(|sample| sample.valid()).collect();
    let widths: Vec<f64> = valid.iter().filter_map(|sample| sample.width_px).collect();
    let ratios: Vec<f64> = valid
        .iter()
        .filter_map(|sample| sample.width_ratio)
        .collect();
    let offsets: Vec<f64> = valid
        .iter()
        .filter_map(|sample| sample.signed_offset_px.map(f64::abs))
        .collect();
    let mean = if widths.is_empty() {
        0.0
    } else {
        widths.iter().sum::<f64>() / widths.len() as f64
    };
    let variance = if widths.is_empty() {
        0.0
    } else {
        widths
            .iter()
            .map(|width| (width - mean).powi(2))
            .sum::<f64>()
            / widths.len() as f64
    };
    RouteStatistics {
        sample_count: samples.len(),
        valid_count: valid.len(),
        valid_ratio: if samples.is_empty() {
            0.0
        } else {
            valid.len() as f64 / samples.len() as f64
        },
        missing_count: samples.len() - valid.len(),
        min_width_px: widths.iter().copied().reduce(f64::min).unwrap_or(0.0),
        max_width_px: widths.iter().copied().reduce(f64::max).unwrap_or(0.0),
        median_width_px: median(&widths),
        width_std_px: variance.sqrt(),
        min_width_ratio: ratios.iter().copied().reduce(f64::min).unwrap_or(0.0),
        max_width_ratio: ratios.iter().copied().reduce(f64::max).unwrap_or(0.0),
        max_abs_position_offset_px: offsets.iter().copied().reduce(f64::max).unwrap_or(0.0),
    }
}

fn primary_verdict(defects: &[RouteDefect]) -> (&'static str, &'static str) {
    for code in ["BROKEN", "BENT", "TOO_WIDE", "TOO_NARROW", "STEP"] {
        if defects.iter().any(|defect| defect.code == code) {
            return ("NG", code);
        }
    }
    ("OK", "OK")
}

fn to_core_calipers(calipers: &[CaliperSpec]) -> Vec<RouteCaliper> {
    calipers
        .iter()
        .map(|caliper| RouteCaliper {
            index: caliper.index,
            s: caliper.s,
            center: caliper.center,
            normal: caliper.normal,
            ideal_width_px: caliper.ideal_width_px,
            length_px: caliper.length_px,
        })
        .collect()
}

fn invalid_summary(
    status: &str,
    message: &str,
    pose: PoseEstimate,
    calipers: &[CaliperSpec],
    samples: Vec<RouteEdgeSample>,
    statistics: RouteStatistics,
    roi: Option<BBox>,
) -> RouteInspectionSummary {
    RouteInspectionSummary {
        status: status.to_string(),
        verdict_code: status.to_string(),
        message: message.to_string(),
        pose: pose.to_core(),
        calipers: to_core_calipers(calipers),
        samples,
        defects: Vec::new(),
        statistics,
        notes: Vec::new(),
        local_shape_residual_px: 0.0,
        absolute_route_deviation_px: None,
        roi,
    }
}

pub fn inspect_route_mask(
    mask: &BinaryMask,
    route: &RouteTemplate,
    nominal_transform: Affine2D,
    cfg: &RouteInspectionCfg,
) -> RouteInspectionSummary {
    inspect_route_mask_in_roi(mask, route, nominal_transform, None, cfg)
}

pub fn inspect_route_mask_in_roi(
    mask: &BinaryMask,
    route: &RouteTemplate,
    nominal_transform: Affine2D,
    roi: Option<BBox>,
    cfg: &RouteInspectionCfg,
) -> RouteInspectionSummary {
    if cfg.roi.enabled && roi.is_none() {
        let pose = PoseEstimate::invalid(0, "ROI_REQUIRED");
        return invalid_summary(
            "INVALID_LOCATION",
            "ROI 门控已启用，但没有可用 ROI",
            pose,
            &[],
            Vec::new(),
            RouteStatistics::default(),
            None,
        );
    }
    let coarse_calipers = build_route_calipers(
        route,
        nominal_transform,
        (mask.w, mask.h),
        roi,
        cfg,
        cfg.geometry.coarse_length_factor,
    );
    if coarse_calipers.len() < 2 {
        let pose = PoseEstimate::invalid(coarse_calipers.len(), "NO_THEORETICAL_CALIPERS");
        return invalid_summary(
            "INVALID_MEASUREMENT",
            "理论胶路在图像内没有足够的可用卡尺",
            pose,
            &coarse_calipers,
            Vec::new(),
            RouteStatistics::default(),
            roi,
        );
    }

    let coarse_samples = measure_edge_pairs(mask, &coarse_calipers, roi, cfg);
    let mut valid_pairs: Vec<(Point, Point)> = Vec::new();
    for (index, sample) in coarse_samples.iter().enumerate() {
        if sample.valid() {
            if let Some(midpoint) = sample.midpoint {
                valid_pairs.push((coarse_calipers[index].center, midpoint));
            }
        }
    }
    let pose = if cfg.pose.enabled {
        let source: Vec<Point> = valid_pairs.iter().map(|pair| pair.0).collect();
        let target: Vec<Point> = valid_pairs.iter().map(|pair| pair.1).collect();
        let pose = estimate_constrained_rigid_pose(&source, &target, cfg);
        if !pose.valid {
            let message = format!("受限位姿修正失败：{}", pose.reason);
            let coarse_statistics = statistics(&coarse_samples);
            return invalid_summary(
                "INVALID_LOCATION",
                &message,
                pose,
                &coarse_calipers,
                coarse_samples,
                coarse_statistics,
                roi,
            );
        }
        pose
    } else {
        PoseEstimate {
            valid: true,
            transform: RigidTransform2D::default(),
            inlier_ratio: 1.0,
            robust_residual_px: 0.0,
            sample_count: valid_pairs.len(),
            reason: "POSE_DISABLED".to_string(),
            basis: "nominal_projection_only".to_string(),
        }
    };

    let mut fine_calipers = transform_calipers(
        &coarse_calipers,
        pose.transform,
        cfg.geometry.caliper_length_factor,
    );
    if roi.is_some() {
        fine_calipers.retain(|caliper| {
            segment_in_roi(caliper.center, caliper.normal, caliper.length_px / 2.0, roi)
        });
    }
    if fine_calipers.len() < 2 {
        let fine_statistics = RouteStatistics::default();
        return invalid_summary(
            "INVALID_LOCATION",
            "位姿修正后 ROI 内没有足够的理论卡尺",
            pose,
            &fine_calipers,
            Vec::new(),
            fine_statistics,
            roi,
        );
    }
    let samples = measure_edge_pairs(mask, &fine_calipers, roi, cfg);
    let stats = statistics(&samples);
    if stats.valid_ratio < cfg.decide.min_valid_ratio {
        return invalid_summary(
            "INVALID_MEASUREMENT",
            "有效边缘对比例过低，不能形成可靠质量判定",
            pose,
            &fine_calipers,
            samples,
            stats,
            roi,
        );
    }
    let defects = classify_defects(&samples, cfg);
    let (status, verdict_code) = primary_verdict(&defects);
    let message = if status == "OK" {
        "合格".to_string()
    } else {
        format!("检出缺陷：{verdict_code}")
    };
    let mut notes = Vec::new();
    if pose.basis == "glue_mask_constrained_registration" {
        notes.push(
            "没有独立机器人位姿或非胶条基准：仅输出受约束配准后的局部形状残差，绝对总体路线偏差未测量".to_string(),
        );
    }
    RouteInspectionSummary {
        status: status.to_string(),
        verdict_code: verdict_code.to_string(),
        message,
        pose: pose.to_core(),
        calipers: to_core_calipers(&fine_calipers),
        samples,
        defects,
        local_shape_residual_px: stats.max_abs_position_offset_px,
        statistics: stats,
        notes,
        absolute_route_deviation_px: None,
        roi,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn straight_route() -> RouteTemplate {
        let count = 101;
        let mut s = Vec::with_capacity(count);
        let mut x = Vec::with_capacity(count);
        let mut y = Vec::with_capacity(count);
        let mut tangent_x = Vec::with_capacity(count);
        let mut tangent_y = Vec::with_capacity(count);
        let mut normal_x = Vec::with_capacity(count);
        let mut normal_y = Vec::with_capacity(count);
        let mut width_px = Vec::with_capacity(count);
        for index in 0..count {
            let t = index as f64 / (count - 1) as f64;
            s.push(t);
            x.push(20.0 + t * 360.0);
            y.push(100.0);
            tangent_x.push(1.0);
            tangent_y.push(0.0);
            normal_x.push(0.0);
            normal_y.push(1.0);
            width_px.push(20.0);
        }
        RouteTemplate {
            route_id: "test-route".to_string(),
            s,
            x,
            y,
            tangent_x,
            tangent_y,
            normal_x,
            normal_y,
            width_px,
            length_px: 360.0,
        }
    }

    fn stripe_mask(x_ranges: &[(usize, usize)], half_height: usize) -> BinaryMask {
        let mut mask = BinaryMask::new(400, 200);
        for y in 100 - half_height..=100 + half_height {
            for &(start, end) in x_ranges {
                for x in start..=end {
                    mask.set(x, y, true);
                }
            }
        }
        mask
    }

    #[test]
    fn straight_strip_is_ok_and_uses_theoretical_calipers() {
        let cfg = RouteInspectionCfg {
            enabled: true,
            ..RouteInspectionCfg::default()
        };
        let result = inspect_route_mask(
            &stripe_mask(&[(20, 380)], 10),
            &straight_route(),
            cfg.nominal_transform(),
            &cfg,
        );
        assert_eq!(result.status, "OK", "{}", result.message);
        assert!(result.pose.valid);
        assert!(result.calipers.len() > 10);
        assert!(result.samples.iter().all(|sample| sample.valid()));
        assert!(result.absolute_route_deviation_px.is_none());
        assert!(result
            .notes
            .iter()
            .any(|note| note.contains("绝对总体路线偏差未测量")));
    }

    #[test]
    fn interrupted_strip_is_broken() {
        let cfg = RouteInspectionCfg {
            enabled: true,
            pose: glue_core::RoutePoseCfg {
                robust_cutoff_px: 4.0,
                inlier_threshold_px: 5.0,
                min_pair_distance_px: 20.0,
                min_samples: 8,
                ..glue_core::RoutePoseCfg::default()
            },
            decide: glue_core::RouteDecideCfg {
                min_defect_samples: 3,
                ..glue_core::RouteDecideCfg::default()
            },
            ..RouteInspectionCfg::default()
        };
        let result = inspect_route_mask(
            &stripe_mask(&[(20, 150), (250, 380)], 10),
            &straight_route(),
            cfg.nominal_transform(),
            &cfg,
        );
        assert_eq!(result.status, "NG");
        assert_eq!(result.verdict_code, "BROKEN");
    }

    #[test]
    fn narrow_strip_is_too_narrow() {
        let cfg = RouteInspectionCfg {
            enabled: true,
            ..RouteInspectionCfg::default()
        };
        let result = inspect_route_mask(
            &stripe_mask(&[(20, 380)], 5),
            &straight_route(),
            cfg.nominal_transform(),
            &cfg,
        );
        assert_eq!(result.status, "NG");
        assert_eq!(result.verdict_code, "TOO_NARROW");
    }

    #[test]
    fn empty_mask_fails_closed() {
        let cfg = RouteInspectionCfg {
            enabled: true,
            ..RouteInspectionCfg::default()
        };
        let result = inspect_route_mask(
            &BinaryMask::new(400, 200),
            &straight_route(),
            cfg.nominal_transform(),
            &cfg,
        );
        assert_eq!(result.verdict_code, "INVALID_LOCATION");
    }

    #[test]
    fn roi_gate_keeps_calipers_and_edges_inside_roi() {
        let cfg = RouteInspectionCfg {
            enabled: true,
            roi: glue_core::RouteRoiCfg {
                enabled: true,
                margin_px: 0.0,
                route_space: glue_core::RouteCoordinateSpace::Image,
            },
            ..RouteInspectionCfg::default()
        };
        let roi = BBox {
            x1: 80.0,
            y1: 40.0,
            x2: 270.0,
            y2: 160.0,
        };
        let result = inspect_route_mask_in_roi(
            &stripe_mask(&[(20, 380)], 10),
            &straight_route(),
            cfg.nominal_transform(),
            Some(roi),
            &cfg,
        );
        assert_eq!(result.status, "OK", "{}", result.message);
        assert_eq!(result.roi, Some(roi));
        assert!(!result.calipers.is_empty());
        for caliper in &result.calipers {
            let half = caliper.length_px / 2.0;
            let start = [
                caliper.center[0] - caliper.normal[0] * half,
                caliper.center[1] - caliper.normal[1] * half,
            ];
            let end = [
                caliper.center[0] + caliper.normal[0] * half,
                caliper.center[1] + caliper.normal[1] * half,
            ];
            assert!(point_in_roi(start, Some(roi)));
            assert!(point_in_roi(end, Some(roi)));
        }
        for sample in &result.samples {
            for point in [sample.left, sample.right, sample.midpoint]
                .into_iter()
                .flatten()
            {
                assert!(point_in_roi(point, Some(roi)));
            }
        }
    }

    #[test]
    fn required_roi_without_box_fails_closed() {
        let cfg = RouteInspectionCfg {
            enabled: true,
            roi: glue_core::RouteRoiCfg {
                enabled: true,
                margin_px: 0.0,
                route_space: glue_core::RouteCoordinateSpace::Image,
            },
            ..RouteInspectionCfg::default()
        };
        let result = inspect_route_mask_in_roi(
            &stripe_mask(&[(20, 380)], 10),
            &straight_route(),
            cfg.nominal_transform(),
            None,
            &cfg,
        );
        assert_eq!(result.verdict_code, "INVALID_LOCATION");
        assert!(result.calipers.is_empty());
    }
}
