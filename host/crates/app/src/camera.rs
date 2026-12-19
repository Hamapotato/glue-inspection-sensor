//! GUI 相机采集工作线程：后台 grab → 预览 mpsc；按需触发单帧 inspect，UI 线程不做阻塞采集（AGENTS H4）。

use eframe::egui;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, TryRecvError, TrySendError};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Instant;

use glue_core::{Config, FrameResult};
use glue_pipeline::Inspector;
use glue_vision::GrayImage;

use crate::state::build_inspector;

pub enum CamMsg {
    Frame { img: GrayImage, seq: u64 },
    Error(String),
    Stopped,
}

pub struct CameraDetection {
    pub img: GrayImage,
    pub result: FrameResult,
    pub seq: u64,
}

pub struct CameraWorker {
    stop: Arc<AtomicBool>,
    detect: Arc<AtomicBool>,
    rx: Receiver<CamMsg>,
    result_rx: Receiver<CameraDetection>,
    join: Option<JoinHandle<()>>,
    pub started: Instant,
}

impl CameraWorker {
    pub fn start(cfg: Config, mm_per_px: Option<f64>, ctx: egui::Context) -> Result<Self, String> {
        let mut run_cfg = cfg;
        if let Some(mm) = mm_per_px {
            run_cfg.calib.enabled = true;
            run_cfg.calib.mm_per_px = Some(mm);
        }
        let stop = Arc::new(AtomicBool::new(false));
        let stop_thread = stop.clone();
        let detect = Arc::new(AtomicBool::new(false));
        let detect_thread = detect.clone();
        // 有界队列：UI 卡顿或切页时丢弃旧帧，避免内存无界增长。
        let (tx, rx) = std::sync::mpsc::sync_channel(2);
        let (result_tx, result_rx) = std::sync::mpsc::sync_channel(1);
        let join = std::thread::Builder::new()
            .name("glue-camera".into())
            .spawn(move || {
                let inspector: Inspector = build_inspector(&run_cfg, None);
                let mut src = match glue_camera::open(&run_cfg.camera) {
                    Ok(s) => s,
                    Err(e) => {
                        let _ = tx.try_send(CamMsg::Error(format!("打开相机失败：{e}")));
                        return;
                    }
                };
                let mut seq = 0u64;
                while !stop_thread.load(Ordering::Relaxed) {
                    match src.grab() {
                        Ok(f) => {
                            let img = GrayImage {
                                w: f.width,
                                h: f.height,
                                data: f.data,
                            };
                            let current_seq = seq;
                            seq = seq.wrapping_add(1);
                            let detect_now = detect_thread.swap(false, Ordering::AcqRel);
                            let detect_img = detect_now.then(|| img.clone());
                            match tx.try_send(CamMsg::Frame {
                                img,
                                seq: current_seq,
                            }) {
                                Ok(()) => {
                                    ctx.request_repaint();
                                }
                                Err(TrySendError::Full(_)) => {
                                    // UI 正在处理其他页面/任务：保留最新状态在下一帧再送。
                                    ctx.request_repaint();
                                }
                                Err(TrySendError::Disconnected(_)) => break,
                            }
                            if let Some(img) = detect_img {
                                let result = inspector.inspect(&img);
                                let _ = result_tx.try_send(CameraDetection {
                                    img,
                                    result,
                                    seq: current_seq,
                                });
                                ctx.request_repaint();
                            }
                        }
                        Err(e) => {
                            let _ = tx.try_send(CamMsg::Error(format!("采集失败：{e}")));
                            break;
                        }
                    }
                }
                let _ = tx.try_send(CamMsg::Stopped);
            })
            .map_err(|e| format!("启动采集线程失败：{e}"))?;
        Ok(Self {
            stop,
            detect,
            rx,
            result_rx,
            join: Some(join),
            started: Instant::now(),
        })
    }

    pub fn request_detect(&self) {
        self.detect.store(true, Ordering::Release);
    }

    pub fn try_recv(&self) -> Option<CamMsg> {
        match self.rx.try_recv() {
            Ok(m) => Some(m),
            Err(TryRecvError::Empty) => None,
            Err(TryRecvError::Disconnected) => Some(CamMsg::Stopped),
        }
    }

    pub fn try_recv_detection(&self) -> Option<CameraDetection> {
        match self.result_rx.try_recv() {
            Ok(detection) => Some(detection),
            Err(TryRecvError::Empty | TryRecvError::Disconnected) => None,
        }
    }
}

impl Drop for CameraWorker {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}
