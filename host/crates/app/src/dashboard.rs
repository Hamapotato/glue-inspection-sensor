//! 生产工作台的结果墙与单帧累计统计。
//! 行为口径对齐 main 分支的 VM 结果查看器，数据来源改为自研上位机检测结果。

use std::collections::BTreeMap;

use glue_core::{FrameResult, VerdictCode};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DashboardVerdict {
    Ok,
    Ng,
    Unknown,
}

impl DashboardVerdict {
    fn from_code(code: VerdictCode) -> Self {
        match code {
            VerdictCode::Ok => Self::Ok,
            VerdictCode::TooNarrow
            | VerdictCode::TooWide
            | VerdictCode::WarnNarrow
            | VerdictCode::WarnWide
            | VerdictCode::Broken
            | VerdictCode::Bent
            | VerdictCode::Step => Self::Ng,
            VerdictCode::NoQuality
            | VerdictCode::NoRoi
            | VerdictCode::ReflectionSuspect
            | VerdictCode::InvalidLocation
            | VerdictCode::InvalidMeasurement => Self::Unknown,
        }
    }

    pub fn display_text(self) -> &'static str {
        match self {
            Self::Ok => "OK",
            Self::Ng => "NG",
            Self::Unknown => "未知",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResultMarker {
    pub verdict: DashboardVerdict,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IssueCount {
    pub label: &'static str,
    pub count: usize,
}

#[derive(Debug, Clone, Default)]
pub struct DashboardState {
    markers: Vec<ResultMarker>,
    issue_counts: BTreeMap<&'static str, usize>,
    total_frames: u64,
    ok_frames: u64,
    ng_frames: u64,
    unknown_frames: u64,
    current_issue: String,
}

impl DashboardState {
    pub fn record(&mut self, result: &FrameResult) {
        let verdict = DashboardVerdict::from_code(result.decision.code);
        self.markers.push(ResultMarker { verdict });
        self.total_frames += 1;
        match verdict {
            DashboardVerdict::Ok => self.ok_frames += 1,
            DashboardVerdict::Ng => self.ng_frames += 1,
            DashboardVerdict::Unknown => self.unknown_frames += 1,
        }

        if let Some(label) = issue_label(result.decision.code) {
            *self.issue_counts.entry(label).or_default() += 1;
            self.current_issue = if result.decision.message.trim().is_empty() {
                label.to_string()
            } else {
                result.decision.message.clone()
            };
        } else {
            self.current_issue = "无缺陷".to_string();
        }
    }

    pub fn markers(&self) -> &[ResultMarker] {
        &self.markers
    }

    pub fn total_frames(&self) -> u64 {
        self.total_frames
    }

    pub fn ok_frames(&self) -> u64 {
        self.ok_frames
    }

    pub fn ng_frames(&self) -> u64 {
        self.ng_frames
    }

    pub fn unknown_frames(&self) -> u64 {
        self.unknown_frames
    }

    pub fn success_rate(&self) -> Option<f64> {
        (self.total_frames > 0).then(|| self.ok_frames as f64 / self.total_frames as f64)
    }

    pub fn success_rate_text(&self) -> String {
        self.success_rate()
            .map(|rate| format!("{:.1}%", rate * 100.0))
            .unwrap_or_else(|| "—".to_string())
    }

    pub fn issue_total(&self) -> usize {
        self.issue_counts.values().sum()
    }

    pub fn issue_counts(&self) -> Vec<IssueCount> {
        let mut counts: Vec<IssueCount> = self
            .issue_counts
            .iter()
            .map(|(label, count)| IssueCount {
                label,
                count: *count,
            })
            .collect();
        counts.sort_by(|a, b| b.count.cmp(&a.count).then_with(|| a.label.cmp(b.label)));
        counts
    }

    pub fn current_issue(&self) -> &str {
        if self.current_issue.is_empty() {
            "暂无检测结果"
        } else {
            &self.current_issue
        }
    }
}

fn issue_label(code: VerdictCode) -> Option<&'static str> {
    match code {
        VerdictCode::Ok => None,
        VerdictCode::NoQuality => Some("图像质量不足"),
        VerdictCode::NoRoi => Some("未检测到胶条"),
        VerdictCode::Broken => Some("断胶"),
        VerdictCode::TooNarrow => Some("过窄"),
        VerdictCode::TooWide => Some("过宽"),
        VerdictCode::WarnNarrow => Some("预警过窄"),
        VerdictCode::WarnWide => Some("预警过宽"),
        VerdictCode::ReflectionSuspect => Some("反光可疑"),
        VerdictCode::Bent => Some("局部弯曲"),
        VerdictCode::Step => Some("阶梯跳变"),
        VerdictCode::InvalidLocation => Some("定位/位姿无效"),
        VerdictCode::InvalidMeasurement => Some("边缘对量测无效"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glue_core::{Decision, Timings};

    fn result(code: VerdictCode, message: &str) -> FrameResult {
        FrameResult {
            rois: Vec::new(),
            measure: None,
            decision: Decision {
                code,
                width_mm: None,
                message: message.to_string(),
            },
            timings: Timings::default(),
            notes: Vec::new(),
            route: None,
        }
    }

    #[test]
    fn records_ok_ng_and_unknown_in_single_frame_rate() {
        let mut state = DashboardState::default();
        state.record(&result(VerdictCode::Ok, "合格"));
        state.record(&result(VerdictCode::Broken, "断胶：2 个 RoI"));
        state.record(&result(VerdictCode::NoQuality, "图像过暗"));

        assert_eq!(state.total_frames(), 3);
        assert_eq!(state.ok_frames(), 1);
        assert_eq!(state.ng_frames(), 1);
        assert_eq!(state.unknown_frames(), 1);
        assert!((state.success_rate().unwrap() - 1.0 / 3.0).abs() < 1e-9);
        assert_eq!(
            state
                .markers()
                .iter()
                .map(|item| item.verdict)
                .collect::<Vec<_>>(),
            vec![
                DashboardVerdict::Ok,
                DashboardVerdict::Ng,
                DashboardVerdict::Unknown
            ]
        );
    }

    #[test]
    fn counts_issue_types_and_keeps_current_message() {
        let mut state = DashboardState::default();
        state.record(&result(VerdictCode::TooNarrow, "过窄：3.1 mm"));
        state.record(&result(VerdictCode::Broken, "断胶：2 个 RoI"));
        state.record(&result(VerdictCode::TooNarrow, "过窄：3.0 mm"));

        assert_eq!(state.issue_total(), 3);
        assert_eq!(
            state.issue_counts()[0],
            IssueCount {
                label: "过窄",
                count: 2
            }
        );
        assert_eq!(state.current_issue(), "过窄：3.0 mm");
    }
}
