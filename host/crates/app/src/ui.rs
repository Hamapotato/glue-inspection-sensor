//! egui 界面：检测 / 配方 / 历史 / 统计 / 设置。
//! 交互规范见 host/AGENTS.md 第 6 节。

use eframe::egui;
use eframe::egui::Color32;
use glue_core::{FrameResult, VerdictCode};
use glue_vision::GrayImage;

use crate::camera::{CamMsg, CameraDetection, CameraWorker};
use crate::dashboard::{DashboardState, DashboardVerdict};
use crate::state::{AppState, Page};

const BG: Color32 = Color32::from_rgb(244, 246, 249);
const NAV_BG: Color32 = Color32::from_rgb(30, 41, 59);
const NAV_ACTIVE: Color32 = Color32::from_rgb(37, 99, 235);
const TEXT: Color32 = Color32::from_rgb(17, 24, 39);
const MUTED: Color32 = Color32::from_rgb(107, 114, 128);
const OK: Color32 = Color32::from_rgb(22, 163, 74);
const WARN: Color32 = Color32::from_rgb(217, 119, 6);
const ALARM: Color32 = Color32::from_rgb(220, 38, 38);
const NEUTRAL: Color32 = Color32::from_rgb(107, 114, 128);
const CHIP_BG: Color32 = Color32::from_rgb(241, 245, 249);

pub struct HostApp {
    st: AppState,
    page: Page,
    texture: Option<egui::TextureHandle>,
    tex_key: String,
    selected: Option<i64>,
    cam: Option<CameraWorker>,
    cam_latest: Option<(GrayImage, u64)>,
    cam_snapshot: Option<(GrayImage, FrameResult, u64)>,
    cam_detecting: bool,
    cam_tex: Option<egui::TextureHandle>,
    cam_tex_seq: u64,
    cam_error: Option<String>,
    cam_frames: u64,
    cam_fps: f32,
    dashboard: DashboardState,
}

impl HostApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        install_fonts(&cc.egui_ctx);
        install_style(&cc.egui_ctx);
        let mut st = AppState::new();
        st.scan();
        st.refresh_history();
        st.refresh_stats();
        Self {
            st,
            page: Page::Inspect,
            texture: None,
            tex_key: String::new(),
            selected: None,
            cam: None,
            cam_latest: None,
            cam_snapshot: None,
            cam_detecting: false,
            cam_tex: None,
            cam_tex_seq: 0,
            cam_error: None,
            cam_frames: 0,
            cam_fps: 0.0,
            dashboard: DashboardState::default(),
        }
    }

    fn handle_shortcuts(&mut self, ctx: &egui::Context) {
        if ctx.wants_keyboard_input() {
            return;
        }
        let (prev, next, detect, batch, refresh) = ctx.input(|i| {
            (
                i.key_pressed(egui::Key::ArrowLeft),
                i.key_pressed(egui::Key::ArrowRight),
                i.key_pressed(egui::Key::Space),
                i.modifiers.command && i.key_pressed(egui::Key::B),
                i.key_pressed(egui::Key::F5),
            )
        });
        if prev && self.st.current > 0 {
            self.st.current -= 1;
            self.st.load_current();
        }
        if next && self.st.current + 1 < self.st.files.len() {
            self.st.current += 1;
            self.st.load_current();
        }
        if detect {
            self.detect_current_source();
        }
        if batch {
            self.detect_all_and_record();
        }
        if refresh {
            self.st.refresh_history();
            self.st.refresh_stats();
        }
    }

    fn detect_current_and_record(&mut self) {
        self.st.detect_current();
        if let Some(result) = self.st.result.as_ref() {
            self.dashboard.record(result);
        }
    }

    fn detect_current_source(&mut self) {
        if self.cam.is_some() {
            self.request_camera_detection();
        } else {
            self.detect_current_and_record();
        }
    }

    fn request_camera_detection(&mut self) {
        if self.cam_detecting {
            return;
        }
        if self.cam.is_none() {
            self.st.status = "相机未启动".into();
            return;
        }
        if self.cam_latest.is_none() {
            self.st.status = "等待相机画面".into();
            return;
        }
        if let Some(worker) = &self.cam {
            worker.request_detect();
            self.cam_detecting = true;
            self.st.status = "正在检测当前相机帧".into();
        }
    }

    fn detect_all_and_record(&mut self) {
        let results = self.st.detect_all();
        for result in &results {
            self.dashboard.record(result);
        }
    }

    fn ensure_texture(&mut self, ctx: &egui::Context) {
        let Some(img) = &self.st.image else { return };
        let key = format!("{}:{}x{}", self.st.current, img.w, img.h);
        if self.tex_key == key && self.texture.is_some() {
            return;
        }
        let rgba: Vec<u8> = img.data.iter().flat_map(|&v| [v, v, v, 255]).collect();
        let color = egui::ColorImage::from_rgba_unmultiplied([img.w, img.h], &rgba);
        self.texture = Some(ctx.load_texture(key.clone(), color, egui::TextureOptions::LINEAR));
        self.tex_key = key;
    }

    fn ensure_camera_texture(&mut self, ctx: &egui::Context) {
        let (img, seq) = if let Some((img, _, seq)) = self.cam_snapshot.as_ref() {
            (img, *seq)
        } else if let Some((img, seq)) = self.cam_latest.as_ref() {
            (img, *seq)
        } else {
            return;
        };
        if self.cam_tex.is_some() && self.cam_tex_seq == seq {
            return;
        }
        let rgba: Vec<u8> = img.data.iter().flat_map(|&v| [v, v, v, 255]).collect();
        let color = egui::ColorImage::from_rgba_unmultiplied([img.w, img.h], &rgba);
        if let Some(tex) = &mut self.cam_tex {
            tex.set(color, egui::TextureOptions::LINEAR);
        } else {
            self.cam_tex = Some(ctx.load_texture("cam-live", color, egui::TextureOptions::LINEAR));
        }
        self.cam_tex_seq = seq;
    }

    fn nav(&mut self, ctx: &egui::Context) {
        egui::SidePanel::left("nav")
            .resizable(false)
            .exact_width(168.0)
            .frame(egui::Frame::default().fill(NAV_BG).inner_margin(14.0))
            .show(ctx, |ui| {
                ui.visuals_mut().override_text_color = Some(Color32::from_rgb(226, 232, 240));
                ui.add_space(6.0);
                ui.label(
                    egui::RichText::new("涂胶检测")
                        .size(22.0)
                        .strong()
                        .color(Color32::WHITE),
                );
                ui.label(
                    egui::RichText::new("Glue Inspection HMI")
                        .size(11.0)
                        .color(Color32::from_rgb(148, 163, 184)),
                );
                ui.add_space(16.0);
                for (p, label) in [
                    (Page::Inspect, "检测"),
                    (Page::Camera, "相机"),
                    (Page::Recipe, "配方"),
                    (Page::History, "历史"),
                    (Page::Stats, "统计"),
                    (Page::Settings, "设置"),
                ] {
                    let text = egui::RichText::new(label).size(16.0);
                    let selected = self.page == p;
                    let btn = egui::Button::new(text)
                        .fill(if selected {
                            NAV_ACTIVE
                        } else {
                            Color32::TRANSPARENT
                        })
                        .min_size(egui::vec2(140.0, 34.0));
                    if ui.add(btn).clicked() {
                        self.page = p;
                    }
                }
                ui.add_space(10.0);
                ui.separator();
                ui.label(
                    egui::RichText::new(format!("图像 {} 张", self.st.files.len())).size(12.0),
                );
                ui.label(
                    egui::RichText::new("← → 切换 · 空格 检测")
                        .size(11.0)
                        .color(Color32::from_rgb(148, 163, 184)),
                );
            });
    }

    fn top_bar(&mut self, ctx: &egui::Context) {
        let title = match self.page {
            Page::Inspect => "涂胶在线检测工作台",
            Page::Camera => "相机检测",
            Page::Recipe => "配方",
            Page::History => "历史记录",
            Page::Stats => "统计",
            Page::Settings => "设置",
        };
        egui::TopBottomPanel::top("topbar")
            .frame(
                egui::Frame::default()
                    .fill(Color32::WHITE)
                    .inner_margin(10.0),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new(title).size(18.0).strong().color(TEXT));
                    ui.add_space(12.0);
                    let calib = self
                        .st
                        .mm_per_px
                        .map(|v| format!("标定 {v:.4} mm/px"))
                        .unwrap_or_else(|| "未标定".into());
                    chip(
                        ui,
                        &calib,
                        if self.st.mm_per_px.is_some() {
                            OK
                        } else {
                            WARN
                        },
                    );
                    chip(
                        ui,
                        &format!("标准 {:.1} mm", self.st.cfg.measure.width.standard_mm),
                        TEXT,
                    );
                    chip(ui, &format!("记录 {} 条", self.st.history.len()), TEXT);
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.button("快捷键").clicked() {
                            self.st.status =
                                "← → 上/下一张 ｜ 空格 检测当前 ｜ Ctrl+B 批量检测 ｜ F5 刷新统计"
                                    .into();
                        }
                    });
                });
            });
    }

    fn bottom(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::bottom("status")
            .frame(
                egui::Frame::default()
                    .fill(Color32::WHITE)
                    .inner_margin(8.0),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    let (dot, color) = match self.st.result.as_ref().map(|r| r.decision.code) {
                        Some(VerdictCode::Ok) => ("●", OK),
                        Some(c) if c.is_defect() => ("●", ALARM),
                        Some(VerdictCode::NoQuality)
                        | Some(VerdictCode::InvalidLocation)
                        | Some(VerdictCode::InvalidMeasurement) => {
                            ("●", Color32::from_rgb(202, 138, 4))
                        }
                        Some(VerdictCode::NoRoi) => ("●", NEUTRAL),
                        _ => ("○", MUTED),
                    };
                    ui.colored_label(color, dot);
                    ui.label(egui::RichText::new(&self.st.status).size(13.0).color(TEXT));
                });
            });
    }

    fn camera_start(&mut self, ctx: &egui::Context) {
        if self.cam.is_some() {
            return;
        }
        match CameraWorker::start(self.st.cfg.clone(), self.st.mm_per_px, ctx.clone()) {
            Ok(w) => {
                self.cam = Some(w);
                self.cam_error = None;
                self.cam_frames = 0;
                self.cam_latest = None;
                self.cam_snapshot = None;
                self.cam_detecting = false;
                self.cam_tex = None;
                self.cam_tex_seq = 0;
                self.st.status = "相机采集中".into();
            }
            Err(e) => {
                self.cam_error = Some(e.clone());
                self.st.status = format!("相机启动失败：{e}");
            }
        }
    }

    fn camera_stop(&mut self) {
        self.cam = None;
        self.cam_latest = None;
        self.cam_snapshot = None;
        self.cam_detecting = false;
        self.cam_tex = None;
        self.cam_tex_seq = 0;
        self.cam_frames = 0;
        self.cam_fps = 0.0;
        self.cam_error = None;
        self.st.status = "相机已停止".into();
    }

    fn camera_poll(&mut self) {
        let (msgs, detections) = {
            let Some(w) = &self.cam else { return };
            let mut msgs = Vec::new();
            let mut detections = Vec::new();
            while let Some(m) = w.try_recv() {
                msgs.push(m);
            }
            while let Some(detection) = w.try_recv_detection() {
                detections.push(detection);
            }
            (msgs, detections)
        };
        for m in msgs {
            match m {
                CamMsg::Frame { img, seq } => {
                    self.cam_frames += 1;
                    let secs = self
                        .cam
                        .as_ref()
                        .map(|w| w.started.elapsed().as_secs_f32())
                        .unwrap_or(1.0)
                        .max(0.001);
                    self.cam_fps = self.cam_frames as f32 / secs;
                    self.cam_latest = Some((img, seq));
                }
                CamMsg::Error(e) => {
                    self.cam_error = Some(e.clone());
                    self.st.status = format!("相机错误：{e}");
                    self.cam = None;
                    self.cam_detecting = false;
                }
                CamMsg::Stopped => {
                    self.cam = None;
                    self.cam_detecting = false;
                }
            }
        }
        for detection in detections {
            self.camera_detection_received(detection);
        }
    }

    fn camera_detection_received(&mut self, detection: CameraDetection) {
        let CameraDetection { img, result, seq } = detection;
        if self
            .cam_latest
            .as_ref()
            .map_or(true, |(_, latest_seq)| seq >= *latest_seq)
        {
            self.cam_latest = Some((img.clone(), seq));
        }
        let verdict = result.decision.code.as_str().to_string();
        let width = result.decision.width_mm;
        let total = result.timings.total_ms;
        let name = format!("camera-{seq}");
        let insert_error = self.st.store.insert(&name, &verdict, width, total).err();
        self.dashboard.record(&result);
        self.cam_snapshot = Some((img, result, seq));
        self.cam_detecting = false;
        if let Some(e) = insert_error {
            self.st.status = format!("相机帧 #{seq} 已检测，但入库失败：{e}");
        } else {
            self.st.status = format!(
                "相机帧 #{seq}: {verdict}，{:.2} mm，{:.1} ms",
                width.unwrap_or(0.0),
                total
            );
        }
        self.st.refresh_history();
        self.st.refresh_stats();
    }

    fn camera_page(&mut self, ui: &mut egui::Ui) {
        egui::Frame::default()
            .fill(Color32::WHITE)
            .inner_margin(12)
            .corner_radius(8)
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    if ui.button("启动相机").clicked() {
                        self.camera_start(ui.ctx());
                    }
                    if ui.button("停止").clicked() {
                        self.camera_stop();
                    }
                    ui.separator();
                    let can_detect =
                        self.cam.is_some() && self.cam_latest.is_some() && !self.cam_detecting;
                    let detect_text = if self.cam_detecting {
                        "检测中..."
                    } else {
                        "检测当前（空格）"
                    };
                    if ui
                        .add_enabled(
                            can_detect,
                            egui::Button::new(egui::RichText::new(detect_text).strong())
                                .fill(Color32::from_rgb(37, 99, 235)),
                        )
                        .clicked()
                    {
                        self.request_camera_detection();
                    }
                    if ui
                        .add_enabled(self.cam_snapshot.is_some(), egui::Button::new("恢复实时"))
                        .clicked()
                    {
                        self.cam_snapshot = None;
                        self.cam_tex_seq = 0;
                        self.ensure_camera_texture(ui.ctx());
                        self.st.status = "已恢复实时预览".into();
                    }
                    ui.separator();
                    let status = if self.cam_detecting {
                        "检测中"
                    } else if self.cam.is_some() {
                        "采集中"
                    } else {
                        "已停止"
                    };
                    ui.label(format!("状态：{status}"));
                    if self.cam_frames > 0 {
                        ui.label(format!("帧数 {} ｜ {:.1} fps", self.cam_frames, self.cam_fps));
                    }
                    if let Some(e) = &self.cam_error {
                        ui.colored_label(ALARM, format!("错误：{e}"));
                    }
                });
                ui.label(
                    egui::RichText::new(format!(
                        "采集命令来自 {} 的 camera.command（可用 configs/experiments/camera-*.yaml）",
                        self.st.cfg_path
                    ))
                    .size(12.0)
                    .color(MUTED),
                );
            });
        ui.add_space(8.0);
        ui.horizontal_top(|ui| {
            let avail = ui.available_size();
            let img_w = (avail.x * 0.66).max(320.0);
            egui::Frame::default()
                .fill(Color32::from_rgb(15, 23, 42))
                .inner_margin(8)
                .corner_radius(8)
                .show(ui, |ui| {
                    let preview_w = (img_w - 16.0).max(1.0);
                    let default_h = preview_w * 0.75;
                    ui.set_min_size(egui::vec2(preview_w, default_h));
                    let display = if let Some((img, res, seq)) = &self.cam_snapshot {
                        Some((img, Some(res), *seq))
                    } else {
                        self.cam_latest.as_ref().map(|(img, seq)| (img, None, *seq))
                    };
                    if let Some((img, res, _)) = display {
                        if let Some(tex) = &self.cam_tex {
                            let aspect = if img.w > 0 {
                                img.h as f32 / img.w as f32
                            } else {
                                0.75
                            };
                            let preview_h = (preview_w * aspect).max(1.0);
                            ui.set_min_size(egui::vec2(preview_w, preview_h));
                            let resp = ui.add(
                                egui::Image::new(tex)
                                    .fit_to_exact_size(egui::vec2(preview_w, preview_h)),
                            );
                            let painter = ui.painter_at(resp.rect);
                            if let Some(res) = res {
                                draw_overlay(
                                    &painter,
                                    resp.rect,
                                    res,
                                    preview_w / img.w.max(1) as f32,
                                );
                            }
                        } else {
                            ui.centered_and_justified(|ui| {
                                ui.label(
                                    egui::RichText::new("尚未采集到帧：点击「启动相机」")
                                        .color(Color32::from_rgb(203, 213, 225)),
                                );
                            });
                        }
                    } else {
                        ui.centered_and_justified(|ui| {
                            ui.label(
                                egui::RichText::new("尚未采集到帧：点击「启动相机」")
                                    .color(Color32::from_rgb(203, 213, 225)),
                            );
                        });
                    }
                });
            ui.add_space(12.0);
            if let Some((_, res, seq)) = &self.cam_snapshot {
                egui::Frame::default()
                    .fill(Color32::WHITE)
                    .inner_margin(12)
                    .corner_radius(8)
                    .show(ui, |ui| {
                        ui.label(
                            egui::RichText::new(format!("判定 · 帧 #{seq}"))
                                .size(12.0)
                                .color(MUTED),
                        );
                        ui.label(
                            egui::RichText::new(res.decision.code.as_str())
                                .size(22.0)
                                .strong()
                                .color(verdict_color(res.decision.code)),
                        );
                        ui.label(&res.decision.message);
                        if let Some(w) = res.decision.width_mm {
                            ui.label(format!("宽度 {w:.2} mm"));
                        }
                        ui.label(format!(
                            "耗时 {:.1} ms（定位 {:.1}，量测 {:.1}）",
                            res.timings.total_ms, res.timings.locate_ms, res.timings.measure_ms
                        ));
                        if let Some(route) = &res.route {
                            ui.separator();
                            ui.label(
                                egui::RichText::new(format!("胶路边缘对：{}", route.status))
                                    .strong()
                                    .color(verdict_color_by_name(&route.verdict_code)),
                            );
                            ui.label(format!(
                                "卡尺 {}/{} ｜ 位姿内点 {:.0}%",
                                route.statistics.valid_count,
                                route.statistics.sample_count,
                                route.pose.inlier_ratio * 100.0
                            ));
                            ui.label(format!(
                                "宽度比 {:.2}–{:.2} ｜ 最大偏移 {:.1} px",
                                route.statistics.min_width_ratio,
                                route.statistics.max_width_ratio,
                                route.statistics.max_abs_position_offset_px
                            ));
                            ui.label(format!("路线耗时 {:.1} ms", res.timings.route_ms));
                            for defect in &route.defects {
                                ui.colored_label(
                                    ALARM,
                                    format!(
                                        "{} ×{}（s {:.3}–{:.3}）",
                                        defect.code,
                                        defect.sample_count,
                                        defect.s_start,
                                        defect.s_end
                                    ),
                                );
                            }
                        }
                        for n in &res.notes {
                            ui.label(egui::RichText::new(n).size(12.0).color(WARN));
                        }
                        ui.label(format!("RoI：{}", res.rois.len()));
                    });
            } else if self.cam.is_some() || self.cam_latest.is_some() {
                egui::Frame::default()
                    .fill(Color32::WHITE)
                    .inner_margin(12)
                    .corner_radius(8)
                    .show(ui, |ui| {
                        ui.label(
                            egui::RichText::new("尚未检测")
                                .size(14.0)
                                .strong()
                                .color(TEXT),
                        );
                        ui.label(
                            egui::RichText::new("点击「检测当前」或按空格识别一次")
                                .size(12.0)
                                .color(MUTED),
                        );
                    });
            }
        });
    }

    fn inspect_page(&mut self, ui: &mut egui::Ui) {
        self.dashboard_toolbar(ui);
        ui.add_space(8.0);

        let mut history_to_open = None;
        {
            let camera_active =
                self.cam.is_some() && (self.cam_snapshot.is_some() || self.cam_latest.is_some());
            let view = if camera_active {
                if let Some((img, result, seq)) = &self.cam_snapshot {
                    DashboardImageView {
                        texture_id: self.cam_tex.as_ref().map(|texture| texture.id()),
                        width: img.w,
                        height: img.h,
                        result: Some(result),
                        name: format!("相机检测帧 #{seq}"),
                    }
                } else {
                    let (img, seq) = self
                        .cam_latest
                        .as_ref()
                        .expect("camera_active 已确认存在预览帧");
                    DashboardImageView {
                        texture_id: self.cam_tex.as_ref().map(|texture| texture.id()),
                        width: img.w,
                        height: img.h,
                        result: None,
                        name: format!("相机实时预览 #{seq}"),
                    }
                }
            } else if let (Some(img), Some(texture)) =
                (self.st.image.as_ref(), self.texture.as_ref())
            {
                let name = self
                    .st
                    .files
                    .get(self.st.current)
                    .and_then(|path| path.file_name())
                    .and_then(|name| name.to_str())
                    .unwrap_or("当前图像")
                    .to_string();
                DashboardImageView {
                    texture_id: Some(texture.id()),
                    width: img.w,
                    height: img.h,
                    result: self.st.result.as_ref(),
                    name,
                }
            } else {
                DashboardImageView {
                    texture_id: None,
                    width: 0,
                    height: 0,
                    result: None,
                    name: "暂无图像".to_string(),
                }
            };

            draw_dashboard(
                ui,
                &view,
                &self.dashboard,
                &self.st.history,
                &mut history_to_open,
            );
        }

        if let Some(id) = history_to_open {
            self.selected = Some(id);
            self.page = Page::History;
        }
    }

    fn dashboard_toolbar(&mut self, ui: &mut egui::Ui) {
        egui::Frame::group(ui.style())
            .fill(Color32::WHITE)
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label(egui::RichText::new("图像目录").size(13.0).color(MUTED));
                    ui.add(egui::TextEdit::singleline(&mut self.st.dir).desired_width(320.0));
                    if ui.button("扫描").clicked() {
                        self.st.scan();
                    }
                    ui.separator();
                    let has_prev = self.st.current > 0;
                    let has_next = self.st.current + 1 < self.st.files.len();
                    let has_images = !self.st.files.is_empty();
                    if ui
                        .add_enabled(has_prev, egui::Button::new("◀ 上一张"))
                        .clicked()
                    {
                        self.st.current -= 1;
                        self.st.load_current();
                    }
                    if ui
                        .add_enabled(has_next, egui::Button::new("下一张 ▶"))
                        .clicked()
                    {
                        self.st.current += 1;
                        self.st.load_current();
                    }
                    if ui
                        .add_enabled(has_images, egui::Button::new("批量检测"))
                        .clicked()
                    {
                        self.detect_all_and_record();
                    }
                    ui.separator();
                    if ui
                        .add_enabled(
                            if self.cam.is_some() {
                                self.cam_latest.is_some() && !self.cam_detecting
                            } else {
                                self.st.image.is_some()
                            },
                            egui::Button::new(
                                egui::RichText::new(if self.cam_detecting {
                                    "检测中..."
                                } else {
                                    "检测当前（空格）"
                                })
                                .strong(),
                            )
                            .fill(Color32::from_rgb(37, 99, 235)),
                        )
                        .clicked()
                    {
                        self.detect_current_source();
                    }
                });
            });
    }

    fn recipe_page(&mut self, ui: &mut egui::Ui) {
        egui::Frame::group(ui.style())
            .fill(Color32::WHITE)
            .show(ui, |ui| {
                ui.label(egui::RichText::new("判定阈值").size(14.0).strong());
                ui.add_space(6.0);
                let w = &mut self.st.cfg.measure.width;
                egui::Grid::new("recipe")
                    .num_columns(2)
                    .spacing([16.0, 10.0])
                    .show(ui, |ui| {
                        ui.label("标准宽度 (mm)");
                        ui.add(
                            egui::DragValue::new(&mut w.standard_mm)
                                .speed(0.05)
                                .range(0.0..=50.0),
                        );
                        ui.end_row();
                        ui.label("预警线 (mm)");
                        ui.add(
                            egui::DragValue::new(&mut w.warn_delta_mm)
                                .speed(0.05)
                                .range(0.0..=10.0),
                        );
                        ui.end_row();
                        ui.label("报警线 (mm)");
                        ui.add(
                            egui::DragValue::new(&mut w.alarm_delta_mm)
                                .speed(0.05)
                                .range(0.0..=10.0),
                        );
                        ui.end_row();
                    });
                ui.add_space(4.0);
                ui.label(
                    egui::RichText::new("改动立即生效；保存后写入配方 JSON")
                        .size(12.0)
                        .color(MUTED),
                );
            });
        ui.add_space(8.0);
        egui::Frame::group(ui.style())
            .fill(Color32::WHITE)
            .show(ui, |ui| {
                ui.label(egui::RichText::new("标定").size(14.0).strong());
                ui.add_space(6.0);
                let mut mm = self.st.mm_per_px.unwrap_or(0.0);
                ui.horizontal(|ui| {
                    ui.label("mm / px");
                    if ui
                        .add(
                            egui::DragValue::new(&mut mm)
                                .speed(0.0001)
                                .range(0.0..=10.0),
                        )
                        .changed()
                    {
                        self.st.mm_per_px = if mm > 0.0 { Some(mm) } else { None };
                    }
                    ui.label(
                        egui::RichText::new("合成样本用 0.0833")
                            .size(12.0)
                            .color(MUTED),
                    );
                });
            });
        ui.add_space(8.0);
        ui.horizontal(|ui| {
            if ui.button("保存配方").clicked() {
                self.st.save_recipe();
            }
            if ui.button("加载配方").clicked() {
                self.st.load_recipe();
            }
            if ui.button("重新加载配置").clicked() {
                self.st.reload_config();
            }
        });
    }

    fn history_page(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            if ui.button("刷新（F5）").clicked() {
                self.st.refresh_history();
            }
            if ui.button("清空").clicked() {
                self.st.clear_history();
                self.selected = None;
            }
            ui.label(
                egui::RichText::new("点击行查看详情")
                    .size(12.0)
                    .color(MUTED),
            );
        });
        ui.add_space(6.0);
        let rows = self.st.history.clone();
        let mut clicked: Option<i64> = None;
        egui::Frame::group(ui.style())
            .fill(Color32::WHITE)
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .max_height(480.0)
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        egui::Grid::new("history")
                            .striped(true)
                            .num_columns(5)
                            .spacing([18.0, 6.0])
                            .show(ui, |ui| {
                                for h in ["时间", "文件", "判定", "宽度 mm", "耗时 ms"] {
                                    ui.label(egui::RichText::new(h).strong().color(MUTED));
                                }
                                ui.end_row();
                                for r in &rows {
                                    ui.label(egui::RichText::new(&r.ts).size(12.0));
                                    if ui
                                        .selectable_label(self.selected == Some(r.id), &r.file)
                                        .clicked()
                                    {
                                        clicked = Some(r.id);
                                    }
                                    ui.colored_label(
                                        verdict_color_by_name(&r.verdict),
                                        egui::RichText::new(&r.verdict).strong(),
                                    );
                                    ui.label(
                                        r.width_mm.map(|w| format!("{w:.2}")).unwrap_or_default(),
                                    );
                                    ui.label(format!("{:.1}", r.total_ms));
                                    ui.end_row();
                                }
                            });
                    });
            });
        if clicked.is_some() {
            self.selected = clicked;
        }
        if let Some(id) = self.selected {
            if let Some(r) = self.st.history.iter().find(|r| r.id == id) {
                ui.add_space(8.0);
                egui::Frame::group(ui.style())
                    .fill(Color32::WHITE)
                    .show(ui, |ui| {
                        ui.label(egui::RichText::new("记录详情").size(14.0).strong());
                        ui.label(format!("文件：{}", r.file));
                        ui.label(format!("时间：{} ｜ 判定：{}", r.ts, r.verdict));
                        ui.label(format!(
                            "宽度：{} mm ｜ 耗时：{:.1} ms",
                            r.width_mm
                                .map(|w| format!("{w:.2}"))
                                .unwrap_or_else(|| "-".into()),
                            r.total_ms
                        ));
                    });
            }
        }
    }

    fn stats_page(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            if ui.button("刷新（F5）").clicked() {
                self.st.refresh_stats();
            }
        });
        ui.add_space(4.0);
        let Some(s) = &self.st.stats else {
            ui.label(egui::RichText::new("暂无数据，先做几次检测").color(MUTED));
            return;
        };
        ui.horizontal(|ui| {
            stat_tile(ui, "总检测", &format!("{}", s.total), TEXT);
            stat_tile(ui, "合格率", &format!("{:.1}%", s.ok_rate * 100.0), OK);
            stat_tile(ui, "耗时 p50", &format!("{:.1} ms", s.lat_p50), TEXT);
            stat_tile(ui, "耗时 p95", &format!("{:.1} ms", s.lat_p95), TEXT);
        });
        ui.add_space(8.0);
        ui.horizontal_top(|ui| {
            egui::Frame::group(ui.style())
                .fill(Color32::WHITE)
                .show(ui, |ui| {
                    ui.set_min_width(360.0);
                    ui.label(egui::RichText::new("判定分布").size(14.0).strong());
                    ui.add_space(4.0);
                    let total = s.total.max(1) as f32;
                    for (k, n) in &s.by_verdict {
                        let ratio = *n as f32 / total;
                        ui.horizontal(|ui| {
                            ui.add_sized(
                                [90.0, 18.0],
                                egui::Label::new(
                                    egui::RichText::new(k)
                                        .color(verdict_color_by_name(k))
                                        .strong(),
                                ),
                            );
                            let (rect, _) = ui
                                .allocate_exact_size(egui::vec2(220.0, 14.0), egui::Sense::hover());
                            ui.painter()
                                .rect_filled(rect, 3.0, Color32::from_rgb(229, 231, 235));
                            let filled = egui::Rect::from_min_size(
                                rect.min,
                                egui::vec2((220.0 * ratio).max(2.0), rect.height()),
                            );
                            ui.painter()
                                .rect_filled(filled, 3.0, verdict_color_by_name(k));
                            ui.label(format!("{n}  ({:.0}%)", ratio * 100.0));
                        });
                    }
                });
            ui.add_space(8.0);
            egui::Frame::group(ui.style())
                .fill(Color32::WHITE)
                .show(ui, |ui| {
                    ui.set_min_width(360.0);
                    ui.label(egui::RichText::new("宽度分布").size(14.0).strong());
                    let widths: Vec<f64> = self
                        .st
                        .history
                        .iter()
                        .filter_map(|r| r.width_mm)
                        .filter(|w| *w > 0.0)
                        .collect();
                    draw_histogram(ui, &widths, 10);
                    if let (Some(mn), Some(mx), Some(mean)) =
                        (s.width_min, s.width_max, s.width_mean)
                    {
                        ui.label(
                            egui::RichText::new(format!(
                                "均值 {mean:.2} ｜ 最小 {mn:.2} ｜ 最大 {mx:.2} mm"
                            ))
                            .size(12.0)
                            .color(MUTED),
                        );
                    }
                });
        });
    }

    fn settings_page(&mut self, ui: &mut egui::Ui) {
        egui::Frame::group(ui.style())
            .fill(Color32::WHITE)
            .show(ui, |ui| {
                egui::Grid::new("settings")
                    .num_columns(2)
                    .spacing([16.0, 10.0])
                    .show(ui, |ui| {
                        ui.label("配置文件");
                        ui.add(
                            egui::TextEdit::singleline(&mut self.st.cfg_path).desired_width(420.0),
                        );
                        ui.end_row();
                        ui.label("数据库");
                        ui.add(
                            egui::TextEdit::singleline(&mut self.st.db_path).desired_width(420.0),
                        );
                        ui.end_row();
                        ui.label("配方文件");
                        ui.add(
                            egui::TextEdit::singleline(&mut self.st.recipe_path)
                                .desired_width(420.0),
                        );
                        ui.end_row();
                    });
            });
        ui.add_space(6.0);
        if ui.button("重新加载配置").clicked() {
            self.st.reload_config();
        }
        ui.add_space(6.0);
        ui.label(
            egui::RichText::new("文件回放模式：不接相机、不接 PLC；数据库路径修改后重启生效。")
                .size(12.0)
                .color(MUTED),
        );
    }
}

impl eframe::App for HostApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.handle_shortcuts(ctx);
        self.camera_poll();
        self.ensure_texture(ctx);
        self.ensure_camera_texture(ctx);
        self.nav(ctx);
        self.top_bar(ctx);
        self.bottom(ctx);
        egui::CentralPanel::default()
            .frame(egui::Frame::default().fill(BG).inner_margin(12.0))
            .show(ctx, |ui| match self.page {
                Page::Inspect => self.inspect_page(ui),
                Page::Camera => self.camera_page(ui),
                Page::Recipe => self.recipe_page(ui),
                Page::History => self.history_page(ui),
                Page::Stats => self.stats_page(ui),
                Page::Settings => self.settings_page(ui),
            });
    }
}

struct DashboardImageView<'a> {
    texture_id: Option<egui::TextureId>,
    width: usize,
    height: usize,
    result: Option<&'a FrameResult>,
    name: String,
}

fn draw_dashboard(
    ui: &mut egui::Ui,
    view: &DashboardImageView<'_>,
    dashboard: &DashboardState,
    history: &[glue_store::Record],
    history_to_open: &mut Option<i64>,
) {
    let available = ui.available_size();
    let gap = 10.0;
    let right_width = (available.x * 0.29)
        .clamp(320.0, 390.0)
        .min((available.x - 400.0 - gap).max(280.0));
    let left_width = (available.x - right_width - gap).max(380.0);
    let height = available.y.max(360.0);

    ui.horizontal_top(|ui| {
        ui.spacing_mut().item_spacing.x = gap;
        ui.allocate_ui_with_layout(
            egui::vec2(left_width, height),
            egui::Layout::top_down(egui::Align::Min),
            |ui| draw_image_grid(ui, left_width, height, view),
        );
        ui.allocate_ui_with_layout(
            egui::vec2(right_width, height),
            egui::Layout::top_down(egui::Align::Min),
            |ui| {
                ui.spacing_mut().item_spacing.y = gap;
                let wall_height = (height * 0.34).max(148.0);
                let stats_height = (height - wall_height - gap).max(200.0);
                draw_result_wall(ui, egui::vec2(right_width, wall_height), dashboard);
                draw_stats_panel(
                    ui,
                    egui::vec2(right_width, stats_height),
                    dashboard,
                    history,
                    history_to_open,
                );
            },
        );
    });
}

fn draw_image_grid(ui: &mut egui::Ui, width: f32, height: f32, view: &DashboardImageView<'_>) {
    let gap = 10.0;
    ui.spacing_mut().item_spacing = egui::vec2(gap, gap);
    let cell_width = ((width - gap) / 2.0).max(0.0);
    let cell_height = ((height - gap) / 2.0).max(0.0);
    let cell_size = egui::vec2(cell_width, cell_height);

    ui.horizontal(|ui| {
        draw_image_card(ui, cell_size, "原始图像", "当前输入原图", view, false);
        draw_image_card(
            ui,
            cell_size,
            "处理后的图像",
            "RoI、宽度与判定叠加",
            view,
            true,
        );
    });
    ui.horizontal(|ui| {
        dashboard_card(ui, cell_size, |_ui| {});
        draw_overall_path_card(ui, cell_size);
    });
}

fn dashboard_card<R>(
    ui: &mut egui::Ui,
    size: egui::Vec2,
    add_contents: impl FnOnce(&mut egui::Ui) -> R,
) -> R {
    let response =
        ui.allocate_ui_with_layout(size, egui::Layout::top_down(egui::Align::Min), |ui| {
            egui::Frame::default()
                .fill(Color32::WHITE)
                .stroke(egui::Stroke::new(1.0_f32, Color32::from_rgb(226, 232, 240)))
                .corner_radius(8)
                .inner_margin(10)
                .show(ui, |ui| {
                    ui.set_min_size(egui::vec2(
                        (size.x - 20.0).max(0.0),
                        (size.y - 20.0).max(0.0),
                    ));
                    ui.set_max_width((size.x - 20.0).max(0.0));
                    add_contents(ui)
                })
                .inner
        });
    response.inner
}

fn draw_image_card(
    ui: &mut egui::Ui,
    size: egui::Vec2,
    title: &str,
    subtitle: &str,
    view: &DashboardImageView<'_>,
    processed: bool,
) {
    dashboard_card(ui, size, |ui| {
        ui.label(egui::RichText::new(title).size(15.0).strong().color(TEXT));
        ui.label(egui::RichText::new(subtitle).size(11.0).color(MUTED));
        ui.add_space(4.0);

        let footer_height = 18.0;
        let image_height = (ui.available_height() - footer_height - 4.0).max(48.0);
        let canvas_size = egui::vec2(ui.available_width().max(0.0), image_height);
        let (rect, _) = ui.allocate_exact_size(canvas_size, egui::Sense::hover());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 6.0, Color32::from_rgb(8, 12, 17));

        let waiting_for_result = processed && view.result.is_none();
        if waiting_for_result {
            painter.text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                "等待检测结果",
                egui::FontId::proportional(13.0),
                Color32::from_rgb(148, 163, 184),
            );
        } else if let Some(texture_id) = view.texture_id {
            if view.width > 0 && view.height > 0 {
                let image_width = view.width as f32;
                let image_height = view.height as f32;
                let scale = (rect.width() / image_width)
                    .min(rect.height() / image_height)
                    .max(0.01);
                let image_rect = egui::Rect::from_center_size(
                    rect.center(),
                    egui::vec2(image_width * scale, image_height * scale),
                );
                painter.image(
                    texture_id,
                    image_rect,
                    egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                    Color32::WHITE,
                );
                if processed {
                    if let Some(result) = view.result {
                        draw_overlay(&painter, image_rect, result, scale);
                    }
                }
            }
        } else {
            painter.text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                "请先输入图像目录并扫描",
                egui::FontId::proportional(13.0),
                Color32::from_rgb(148, 163, 184),
            );
        }

        ui.add_space(2.0);
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new(subtitle).size(10.0).color(MUTED));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(
                    egui::RichText::new(truncate_chars(&view.name, 34))
                        .size(10.0)
                        .color(MUTED),
                );
            });
        });
    });
}

fn draw_overall_path_card(ui: &mut egui::Ui, size: egui::Vec2) {
    dashboard_card(ui, size, |ui| {
        ui.label(
            egui::RichText::new("总体胶路图")
                .size(15.0)
                .strong()
                .color(TEXT),
        );
        ui.label(
            egui::RichText::new("用于标示工件总体胶路与当前局部拍摄段")
                .size(11.0)
                .color(MUTED),
        );
        ui.add_space(4.0);
        let canvas_size = egui::vec2(
            ui.available_width().max(0.0),
            ui.available_height().max(48.0),
        );
        let (rect, _) = ui.allocate_exact_size(canvas_size, egui::Sense::hover());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 6.0, Color32::from_rgb(8, 12, 17));
        painter.text(
            rect.center() - egui::vec2(0.0, 9.0),
            egui::Align2::CENTER_CENTER,
            "等待总体胶路图数据源",
            egui::FontId::proportional(13.0),
            Color32::from_rgb(168, 179, 193),
        );
        painter.text(
            rect.center() + egui::vec2(0.0, 12.0),
            egui::Align2::CENTER_CENTER,
            "当前前端没有总体图或局部段映射数据",
            egui::FontId::proportional(10.0),
            Color32::from_rgb(100, 116, 139),
        );
    });
}

fn draw_result_wall(ui: &mut egui::Ui, size: egui::Vec2, dashboard: &DashboardState) {
    dashboard_card(ui, size, |ui| {
        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new("本轮检测结果")
                    .size(15.0)
                    .strong()
                    .color(TEXT),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(
                    egui::RichText::new(format!("累计 {} 次", dashboard.total_frames()))
                        .size(12.0)
                        .color(Color32::from_rgb(14, 116, 144)),
                );
            });
        });
        ui.label(
            egui::RichText::new("绿色 OK · 红色 NG · 黄色未知 · 按行从左到右排列")
                .size(11.0)
                .color(MUTED),
        );
        ui.add_space(4.0);

        if dashboard.markers().is_empty() {
            ui.centered_and_justified(|ui| {
                ui.label(
                    egui::RichText::new("尚未收到检测结果")
                        .size(13.0)
                        .color(Color32::from_rgb(119, 132, 147)),
                );
            });
        } else {
            egui::ScrollArea::vertical()
                .auto_shrink([false, false])
                .max_height(ui.available_height())
                .show(ui, |ui| {
                    ui.spacing_mut().item_spacing = egui::vec2(7.0, 7.0);
                    ui.horizontal_wrapped(|ui| {
                        for marker in dashboard.markers() {
                            draw_result_marker(ui, marker.verdict);
                        }
                    });
                });
        }
    });
}

fn draw_result_marker(ui: &mut egui::Ui, verdict: DashboardVerdict) {
    let color = match verdict {
        DashboardVerdict::Ok => Color32::from_rgb(39, 185, 130),
        DashboardVerdict::Ng => Color32::from_rgb(239, 68, 89),
        DashboardVerdict::Unknown => Color32::from_rgb(244, 183, 66),
    };
    let (rect, _) = ui.allocate_exact_size(egui::vec2(58.0, 30.0), egui::Sense::hover());
    ui.painter().rect_filled(rect, 5.0, color);
    ui.painter().text(
        rect.center(),
        egui::Align2::CENTER_CENTER,
        verdict.display_text(),
        egui::FontId::proportional(12.0),
        Color32::WHITE,
    );
}

fn draw_stats_panel(
    ui: &mut egui::Ui,
    size: egui::Vec2,
    dashboard: &DashboardState,
    history: &[glue_store::Record],
    history_to_open: &mut Option<i64>,
) {
    dashboard_card(ui, size, |ui| {
        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new("检测统计")
                    .size(15.0)
                    .strong()
                    .color(TEXT),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(
                    egui::RichText::new(format!("累计缺陷/异常 {}", dashboard.issue_total()))
                        .size(11.0)
                        .color(Color32::from_rgb(190, 44, 63)),
                );
            });
        });
        ui.label(
            egui::RichText::new("单帧成功率 · 自本次上位机启动起累计")
                .size(11.0)
                .color(MUTED),
        );
        ui.add_space(4.0);

        egui::Frame::default()
            .fill(Color32::from_rgb(14, 20, 28))
            .corner_radius(6)
            .inner_margin(10)
            .show(ui, |ui| {
                ui.columns(4, |columns| {
                    draw_stat_column(
                        &mut columns[0],
                        "成功率",
                        &dashboard.success_rate_text(),
                        Color32::from_rgb(117, 221, 247),
                    );
                    draw_stat_column(
                        &mut columns[1],
                        "OK",
                        &dashboard.ok_frames().to_string(),
                        Color32::from_rgb(85, 214, 165),
                    );
                    draw_stat_column(
                        &mut columns[2],
                        "NG",
                        &dashboard.ng_frames().to_string(),
                        Color32::from_rgb(255, 119, 134),
                    );
                    draw_stat_column(
                        &mut columns[3],
                        "未知",
                        &dashboard.unknown_frames().to_string(),
                        Color32::from_rgb(244, 183, 66),
                    );
                });
            });
        ui.add_space(6.0);

        egui::Frame::default()
            .fill(Color32::from_rgb(248, 250, 252))
            .stroke(egui::Stroke::new(1.0_f32, Color32::from_rgb(226, 232, 240)))
            .corner_radius(6)
            .inner_margin(8)
            .show(ui, |ui| {
                ui.label(
                    egui::RichText::new("缺陷/异常类型统计")
                        .size(12.0)
                        .strong()
                        .color(Color32::from_rgb(51, 65, 85)),
                );
                let issues = dashboard.issue_counts();
                if issues.is_empty() {
                    ui.label(egui::RichText::new("暂无缺陷记录").size(11.0).color(MUTED));
                } else {
                    ui.horizontal_wrapped(|ui| {
                        for issue in issues {
                            egui::Frame::default()
                                .fill(Color32::from_rgb(65, 27, 34))
                                .corner_radius(10)
                                .inner_margin(egui::Margin::symmetric(8, 3))
                                .show(ui, |ui| {
                                    ui.label(
                                        egui::RichText::new(format!(
                                            "{} ×{}",
                                            issue.label, issue.count
                                        ))
                                        .size(11.0)
                                        .color(Color32::from_rgb(255, 205, 214)),
                                    );
                                });
                        }
                    });
                }
            });
        ui.add_space(6.0);

        egui::Frame::default()
            .fill(Color32::from_rgb(241, 245, 249))
            .corner_radius(6)
            .inner_margin(8)
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new("当前缺陷").size(11.0).color(MUTED));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            egui::RichText::new(truncate_chars(dashboard.current_issue(), 38))
                                .size(11.0)
                                .strong()
                                .color(Color32::from_rgb(190, 44, 63)),
                        );
                    });
                });
            });
        ui.add_space(6.0);
        ui.label(
            egui::RichText::new("历史缺陷列表")
                .size(13.0)
                .strong()
                .color(TEXT),
        );
        ui.label(
            egui::RichText::new("点击记录转到历史页查看")
                .size(10.0)
                .color(MUTED),
        );

        let defect_records: Vec<&glue_store::Record> = history
            .iter()
            .filter(|record| record.verdict != "OK")
            .collect();
        if defect_records.is_empty() {
            ui.label(egui::RichText::new("暂无历史缺陷").size(11.0).color(MUTED));
            return;
        }

        egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            .max_height(ui.available_height().max(60.0))
            .show(ui, |ui| {
                for record in defect_records.into_iter().take(100) {
                    let time = record.ts.get(11..).unwrap_or(&record.ts);
                    let label = format!(
                        "{}  {}  {}",
                        time,
                        record.verdict,
                        truncate_chars(&record.file, 20)
                    );
                    if ui.selectable_label(false, label).clicked() {
                        *history_to_open = Some(record.id);
                    }
                }
            });
    });
}

fn draw_stat_column(ui: &mut egui::Ui, title: &str, value: &str, color: Color32) {
    ui.label(
        egui::RichText::new(title)
            .size(10.0)
            .color(Color32::from_rgb(148, 163, 184)),
    );
    ui.label(egui::RichText::new(value).size(18.0).strong().color(color));
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_string();
    }
    let mut shortened: String = text.chars().take(max_chars.saturating_sub(1)).collect();
    shortened.push('…');
    shortened
}

fn chip(ui: &mut egui::Ui, text: &str, color: Color32) {
    egui::Frame::default()
        .fill(CHIP_BG)
        .inner_margin(egui::Margin::symmetric(8, 3))
        .show(ui, |ui| {
            ui.label(egui::RichText::new(text).size(12.0).color(color).strong());
        });
}

fn stat_tile(ui: &mut egui::Ui, title: &str, value: &str, color: Color32) {
    egui::Frame::group(ui.style())
        .fill(Color32::WHITE)
        .show(ui, |ui| {
            ui.set_min_width(150.0);
            ui.label(egui::RichText::new(title).size(12.0).color(MUTED));
            ui.label(egui::RichText::new(value).size(26.0).strong().color(color));
        });
}

fn draw_histogram(ui: &mut egui::Ui, widths: &[f64], bins: usize) {
    if widths.len() < 2 {
        ui.label(
            egui::RichText::new("样本不足（至少 2 条记录）")
                .size(12.0)
                .color(MUTED),
        );
        return;
    }
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for w in widths {
        lo = lo.min(*w);
        hi = hi.max(*w);
    }
    if (hi - lo).abs() < 1e-9 {
        ui.label(format!("全部为 {lo:.2} mm"));
        return;
    }
    let mut counts = vec![0usize; bins];
    for w in widths {
        let idx = (((w - lo) / (hi - lo)) * bins as f64) as usize;
        counts[idx.min(bins - 1)] += 1;
    }
    let max_c = *counts.iter().max().unwrap() as f32;
    ui.add_space(6.0);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        for (i, c) in counts.iter().enumerate() {
            let h = if max_c > 0.0 {
                70.0 * (*c as f32) / max_c
            } else {
                0.0
            };
            let (rect, _) = ui.allocate_exact_size(egui::vec2(26.0, 80.0), egui::Sense::hover());
            let bar = egui::Rect::from_min_max(
                egui::pos2(rect.left(), rect.bottom() - h.max(1.0)),
                rect.right_bottom(),
            );
            ui.painter()
                .rect_filled(bar, 2.0, Color32::from_rgb(37, 99, 235));
            let label = format!("{:.1}", lo + (i as f64 + 0.5) * (hi - lo) / bins as f64);
            if i % 2 == 0 {
                ui.painter().text(
                    egui::pos2(rect.center().x, rect.bottom() + 4.0),
                    egui::Align2::CENTER_TOP,
                    label,
                    egui::FontId::proportional(9.0),
                    MUTED,
                );
            }
        }
    });
    ui.add_space(14.0);
}

fn install_fonts(ctx: &egui::Context) {
    let mut fonts = egui::FontDefinitions::default();
    let mut candidates: Vec<String> = Vec::new();
    if let Ok(custom) = std::env::var("GLUE_FONT") {
        candidates.push(custom);
    }
    candidates.extend(
        [
            // Windows
            "C:/Windows/Fonts/Deng.ttf",
            "C:/Windows/Fonts/simhei.ttf",
            "C:/Windows/Fonts/msyh.ttc",
            // Linux（RK3588 / Debian / Ubuntu）
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
            "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
            "/usr/share/fonts/truetype/arphic/uming.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
        .iter()
        .map(|s| s.to_string()),
    );
    for path in candidates {
        if let Ok(bytes) = std::fs::read(&path) {
            fonts
                .font_data
                .insert("cjk".to_owned(), egui::FontData::from_owned(bytes).into());
            for family in [egui::FontFamily::Proportional, egui::FontFamily::Monospace] {
                fonts
                    .families
                    .entry(family)
                    .or_default()
                    .insert(0, "cjk".to_owned());
            }
            eprintln!("[ui] 字体：{path}");
            break;
        }
    }
    ctx.set_fonts(fonts);
}

fn install_style(ctx: &egui::Context) {
    let mut style = (*ctx.style()).clone();
    style.spacing.item_spacing = egui::vec2(8.0, 8.0);
    style.spacing.button_padding = egui::vec2(10.0, 6.0);
    let mut v = egui::Visuals::light();
    v.panel_fill = BG;
    v.window_fill = Color32::WHITE;
    v.extreme_bg_color = Color32::from_rgb(249, 250, 251);
    v.selection.bg_fill = Color32::from_rgb(37, 99, 235);
    v.widgets.noninteractive.fg_stroke.color = TEXT;
    v.widgets.inactive.fg_stroke.color = TEXT;
    style.visuals = v;
    ctx.set_style(style);
}

fn verdict_color(code: VerdictCode) -> Color32 {
    match code {
        VerdictCode::Ok => OK,
        VerdictCode::NoQuality => Color32::from_rgb(202, 138, 4),
        VerdictCode::NoRoi => NEUTRAL,
        VerdictCode::Broken => ALARM,
        VerdictCode::TooNarrow | VerdictCode::TooWide | VerdictCode::Bent | VerdictCode::Step => {
            WARN
        }
        VerdictCode::WarnNarrow | VerdictCode::WarnWide => Color32::from_rgb(202, 138, 4),
        VerdictCode::InvalidLocation | VerdictCode::InvalidMeasurement => {
            Color32::from_rgb(202, 138, 4)
        }
        VerdictCode::ReflectionSuspect => Color32::from_rgb(124, 58, 237),
    }
}

fn verdict_color_by_name(name: &str) -> Color32 {
    match name {
        "OK" => OK,
        "NO_ROI" => NEUTRAL,
        "BROKEN" => ALARM,
        "TOO_NARROW" | "TOO_WIDE" => WARN,
        "BENT" | "STEP" => ALARM,
        "INVALID_LOCATION" | "INVALID_MEASUREMENT" => Color32::from_rgb(202, 138, 4),
        _ => Color32::from_rgb(202, 138, 4),
    }
}

fn draw_overlay(painter: &egui::Painter, rect: egui::Rect, result: &FrameResult, scale: f32) {
    for b in &result.rois {
        let r = egui::Rect::from_min_max(
            egui::pos2(
                rect.left() + b.x1 as f32 * scale,
                rect.top() + b.y1 as f32 * scale,
            ),
            egui::pos2(
                rect.left() + b.x2 as f32 * scale,
                rect.top() + b.y2 as f32 * scale,
            ),
        );
        painter.rect_stroke(
            r,
            0.0,
            egui::Stroke::new(2.0_f32, Color32::from_rgb(52, 211, 153)),
            egui::StrokeKind::Inside,
        );
    }
    if let Some(m) = &result.measure {
        let width_text = m
            .width_mm
            .map(|width| format!("宽 {width:.2} mm"))
            .unwrap_or_else(|| format!("宽 {:.1} px", m.width_px));
        painter.text(
            egui::pos2(rect.left() + 10.0, rect.top() + 10.0),
            egui::Align2::LEFT_TOP,
            width_text,
            egui::FontId::proportional(18.0),
            Color32::from_rgb(253, 224, 71),
        );
    }
    if let Some(route) = &result.route {
        let abnormal = |index: usize| {
            route
                .defects
                .iter()
                .any(|defect| index >= defect.start_index && index <= defect.end_index)
        };
        let point = |value: [f64; 2]| {
            egui::pos2(
                rect.left() + value[0] as f32 * scale,
                rect.top() + value[1] as f32 * scale,
            )
        };
        for sample in &route.samples {
            let Some(caliper) = route
                .calipers
                .iter()
                .find(|caliper| caliper.index == sample.index)
            else {
                continue;
            };
            let half = caliper.length_px / 2.0;
            let start = [
                sample.center[0] - sample.normal[0] * half,
                sample.center[1] - sample.normal[1] * half,
            ];
            let end = [
                sample.center[0] + sample.normal[0] * half,
                sample.center[1] + sample.normal[1] * half,
            ];
            let color = if !sample.valid() {
                ALARM
            } else if abnormal(sample.index) {
                Color32::from_rgb(217, 70, 239)
            } else {
                Color32::from_rgb(251, 191, 36)
            };
            painter.line_segment(
                [point(start), point(end)],
                egui::Stroke::new(1.5_f32, color),
            );
            for edge in [sample.left, sample.right].into_iter().flatten() {
                painter.circle_filled(point(edge), 1.8_f32, Color32::from_rgb(34, 211, 238));
            }
            if let Some(midpoint) = sample.midpoint {
                painter.circle_filled(point(midpoint), 1.6_f32, color);
            }
        }
        painter.text(
            egui::pos2(rect.left() + 10.0, rect.top() + 38.0),
            egui::Align2::LEFT_TOP,
            format!(
                "胶路 {} ｜ 边缘对 {}/{}",
                route.verdict_code, route.statistics.valid_count, route.statistics.sample_count
            ),
            egui::FontId::proportional(14.0),
            verdict_color_by_name(&route.verdict_code),
        );
    }
}
