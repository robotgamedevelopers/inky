//! Detect an exact periodic suffix of one generated thinking message. No hashes,
//! decoded text, prompt tokens, or tokens from earlier messages participate.
const MAX_PERIOD: usize = 512;
const MIN_CYCLES: usize = 4;
const MIN_SPAN: usize = 256;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum ReasoningLoopMode {
    #[default]
    Off,
    Observe,
    Close,
}

impl std::str::FromStr for ReasoningLoopMode {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "off" => Ok(Self::Off),
            "observe" => Ok(Self::Observe),
            "close" => Ok(Self::Close),
            _ => Err("--reasoning-loop requires off, observe, or close".into()),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Alarm {
    /// One-based position in generated output, after committing the matching token.
    pub(super) at: usize,
    pub(super) period: usize,
    /// One-based position of the first server-inserted close token, if any.
    pub(super) close_at: Option<usize>,
}

#[derive(Clone, Debug)]
pub(super) struct Tracker {
    pub(super) mode: ReasoningLoopMode,
    pub(super) max_output: usize,
    pub(super) alarm: Option<Alarm>,
    pub(super) new_alarm: bool,
    pub(super) new_close: bool,
    history: [u32; MAX_PERIOD],
    matching: [u16; MAX_PERIOD],
    count: usize,
}

impl Tracker {
    pub(super) fn new(mode: ReasoningLoopMode, max_output: usize) -> Self {
        Self { mode, max_output, alarm: None, new_alarm: false, new_close: false,
            history: [0; MAX_PERIOD], matching: [0; MAX_PERIOD], count: 0 }
    }

    pub(super) fn begin_segment(&mut self) {
        self.count = 0;
        self.matching.fill(0);
    }

    /// matching[p-1] is the number of consecutive equal pairs p tokens apart.
    /// A span of length n needs n-p pairs. The first qualifying period wins ties.
    pub(super) fn body_token(&mut self, token: u32, generated: usize) {
        if self.alarm.is_some() {
            return;
        }
        let index = self.count;
        for period in 1..=index.min(MAX_PERIOD) {
            let run = &mut self.matching[period - 1];
            if self.history[(index - period) % MAX_PERIOD] == token {
                *run += 1;
                if usize::from(*run) + period >= MIN_SPAN.max(MIN_CYCLES * period) {
                    self.alarm = Some(Alarm { at: generated, period, close_at: None });
                    self.new_alarm = true;
                    return;
                }
            } else {
                *run = 0;
            }
        }
        self.history[index % MAX_PERIOD] = token;
        self.count += 1;
    }

    pub(super) fn close_pending(&self, generated: usize) -> bool {
        self.mode == ReasoningLoopMode::Close && self.alarm.is_some_and(|a| a.at == generated)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_suffix_thresholds_and_window_edges() {
        for period in [1, 2, 64, 65, 186, 511, 512, 513] {
            let mut t = Tracker::new(ReasoningLoopMode::Observe, usize::MAX);
            let required = MIN_SPAN.max(MIN_CYCLES * period);
            for i in 0..required - 1 {
                t.body_token((i % period) as u32, i + 1);
            }
            assert!(t.alarm.is_none(), "period {period} triggered early");
            t.body_token(((required - 1) % period) as u32, required);
            assert_eq!(t.alarm.map(|a| (a.at, a.period)), (period <= MAX_PERIOD).then_some((required, period)));
        }
    }

    #[test]
    fn interrupted_repeats_and_separate_spans_do_not_combine() {
        let mut t = Tracker::new(ReasoningLoopMode::Observe, usize::MAX);
        for i in 0..255 { t.body_token(9, i + 1); }
        t.begin_segment();
        for i in 0..255 { t.body_token(9, i + 256); }
        t.body_token(2, 511);
        for i in 0..255 { t.body_token(9, 512 + i); }
        assert!(t.alarm.is_none());
        t.body_token(9, 767);
        assert_eq!(t.alarm.unwrap().at, 767);
    }
}
