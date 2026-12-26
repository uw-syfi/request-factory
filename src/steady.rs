//! What the server did while the declared concurrency was actually in place.
//!
//! A closed-loop run at concurrency N holds N only in its middle. It opens with
//! N simultaneous cold prompts and it ends with a tail in which finished
//! sessions have no successor, so the last ones run on an emptying server.
//! Averages over the whole run mix those three regimes: throughput reads low by
//! the length of the tail, and TTFT reads high by the opening burst. Neither
//! error cancels when two servers are compared, because a faster server spends
//! a different share of its run in each regime.
//!
//! This fold finds the middle from the records alone. It needs a saturated run
//! with a concurrency cap: only then is "a unit is active" the same thing as "a
//! slot is loaded". Under a trace-timed run the offered load is the arrival
//! timeline's business and there is no concurrency to hold steady.

use std::collections::{BTreeMap, HashMap};

use serde::Serialize;

use crate::cli::Args;
use crate::record::StepLog;
use crate::release::ArrivalMode;
use crate::timeline::TimelineEvent;

/// When one unit's stream delivered tokens: milliseconds after the send, and how
/// many tokens that arrival carried.
pub(crate) type TokenArrival = (f32, u16);

/// The token-carrying arrivals of one stream, for a run that reports a steady
/// state; empty for one that does not, so nothing is copied for no reader.
pub(crate) fn token_arrivals(wanted: bool, events: &[TimelineEvent]) -> Vec<TokenArrival> {
    if !wanted {
        return Vec::new();
    }
    events
        .iter()
        .filter(|event| event.tokens > 0)
        .map(|event| (event.elapsed_ms, event.tokens))
        .collect()
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct SteadyStateConfig {
    /// Slots the run was asked to keep loaded.
    pub(crate) concurrency: usize,
    /// Rounds each opening session runs before the window may start.
    pub(crate) warmup_rounds: usize,
}

impl SteadyStateConfig {
    /// `None` when the run has no concurrency to be steady at.
    pub(crate) fn from_args(args: &Args) -> Option<Self> {
        match (args.arrival_mode, args.max_concurrency) {
            (ArrivalMode::Saturated, Some(concurrency)) => Some(Self {
                concurrency,
                warmup_rounds: args.steady_state_warmup_rounds,
            }),
            _ => None,
        }
    }
}

/// One step, reduced to what the window needs.
#[derive(Debug)]
struct Step {
    submit: f64,
    complete: f64,
    success: bool,
    ttft_ms: Option<f64>,
    /// Time from the first token event to the last, and the tokens delivered in
    /// it. The pair, not their quotient, so rounds weigh by length.
    delivery: Option<(f64, usize)>,
    tpot_ms: Option<f64>,
}

#[derive(Debug)]
pub(crate) struct SteadyStateFold {
    config: SteadyStateConfig,
    units: HashMap<String, Vec<Step>>,
    /// Tokens delivered per wall-clock millisecond. Binned rather than kept per
    /// event: the window's edges are not known until the last record, and one
    /// counter per millisecond bounds memory by run length instead of by tokens.
    tokens_per_ms: BTreeMap<i64, usize>,
}

/// The run's middle: every slot loaded, warm-up over, nothing draining yet.
#[derive(Debug, PartialEq, Serialize)]
pub(crate) struct SteadyStateSummary {
    pub(crate) concurrency: usize,
    pub(crate) warmup_rounds: usize,
    /// Offset of the window from the first submission.
    pub(crate) start_ms: f64,
    pub(crate) duration_ms: f64,
    /// Fraction of the run's wall clock the window covers. A small value means
    /// the trace is too short for this concurrency, not that the server is slow.
    pub(crate) run_fraction: f64,
    /// Successful steps sent and completed inside the window. The latency
    /// figures below are over exactly these.
    pub(crate) steps: usize,
    /// Tokens that arrived inside the window, whichever step they belong to.
    /// `None` when the run recorded no timeline, because only per-event arrival
    /// times can split a step that straddles an edge.
    pub(crate) output_tokens: Option<usize>,
    pub(crate) output_token_throughput_per_s: Option<f64>,
    pub(crate) ttft_ms_avg: Option<f64>,
    pub(crate) ttft_ms_p50: Option<f64>,
    pub(crate) ttft_ms_p90: Option<f64>,
    pub(crate) ttft_ms_p99: Option<f64>,
    pub(crate) tpot_ms_p50: Option<f64>,
    pub(crate) tpot_ms_p90: Option<f64>,
    pub(crate) tpot_ms_p99: Option<f64>,
    /// Total delivery time over total tokens delivered in it.
    pub(crate) tpot_ms_token_weighted: Option<f64>,
}

impl SteadyStateFold {
    pub(crate) fn new(config: SteadyStateConfig) -> Self {
        Self {
            config,
            units: HashMap::new(),
            tokens_per_ms: BTreeMap::new(),
        }
    }

    pub(crate) fn add(&mut self, record: &StepLog) {
        let outcome = &record.outcome;
        let sent = outcome.post_timestamp.unwrap_or(outcome.submit_timestamp);
        for (elapsed_ms, tokens) in &record.token_arrivals {
            let at_ms = (sent * 1_000.0 + f64::from(*elapsed_ms)).floor() as i64;
            *self.tokens_per_ms.entry(at_ms).or_default() += usize::from(*tokens);
        }
        let step = Step {
            submit: outcome.submit_timestamp,
            complete: outcome.complete_timestamp,
            success: outcome.is_success(),
            ttft_ms: outcome.first_token_id_ms.or(outcome.first_token_ms),
            delivery: outcome.token_delivery(),
            tpot_ms: outcome.token_delivery_tpot_ms,
        };
        // A session's records arrive in round order, because each round waits
        // for its predecessor; other units interleave freely.
        self.units
            .entry(record.unit_id().to_string())
            .or_default()
            .push(step);
    }

    /// Reduce to a summary, or say why there is no steady window.
    pub(crate) fn finalize(self) -> Result<SteadyStateSummary, String> {
        let SteadyStateConfig {
            concurrency,
            warmup_rounds,
        } = self.config;
        let mut units: Vec<&Vec<Step>> = self.units.values().collect();
        if units.len() < concurrency {
            return Err(format!(
                "the workload has {} units, fewer than the concurrency of {concurrency}",
                units.len()
            ));
        }
        units.sort_by(|a, b| a[0].submit.total_cmp(&b[0].submit));

        let end_of = |unit: &Vec<Step>| {
            unit.iter()
                .map(|step| step.complete)
                .fold(f64::NEG_INFINITY, f64::max)
        };
        let run_start = units[0][0].submit;
        let run_end = units
            .iter()
            .map(|unit| end_of(unit))
            .fold(run_start, f64::max);
        // The opening units are the ones that filled the slots. One shorter than
        // the warm-up has handed its slot on, so its end is as warm as it gets.
        let start = units[..concurrency]
            .iter()
            .map(|unit| {
                unit.get(warmup_rounds)
                    .map_or_else(|| end_of(unit), |step| step.submit)
            })
            .fold(run_start, f64::max);
        // Admission refills a slot while the queue lasts, so concurrency first
        // drops at the first completion after the last unit was admitted.
        let last_admission = units[units.len() - 1][0].submit;
        let end = units
            .iter()
            .map(|unit| end_of(unit))
            .filter(|end| *end > last_admission)
            .fold(f64::INFINITY, f64::min);
        if !end.is_finite() || end <= start {
            return Err(format!(
                "sessions started draining {:.1} s into the run, before every slot was past \
                 warm-up at {:.1} s; use a longer trace or a lower concurrency",
                end - run_start,
                start - run_start,
            ));
        }

        let measured: Vec<&Step> = units
            .iter()
            .flat_map(|unit| unit.iter())
            .filter(|step| step.success && step.submit >= start && step.complete <= end)
            .collect();
        let duration_s = end - start;
        let output_tokens = (!self.tokens_per_ms.is_empty()).then(|| {
            let first = (start * 1_000.0).floor() as i64;
            let last = (end * 1_000.0).floor() as i64;
            self.tokens_per_ms
                .range(first..last)
                .map(|(_, tokens)| tokens)
                .sum::<usize>()
        });
        let ttfts = sorted(measured.iter().filter_map(|step| step.ttft_ms));
        let tpots = sorted(measured.iter().filter_map(|step| step.tpot_ms));
        let quantile = |values: &[f64], q| {
            (!values.is_empty()).then(|| crate::summary::percentile_sorted(values, q))
        };
        Ok(SteadyStateSummary {
            concurrency,
            warmup_rounds,
            start_ms: (start - run_start) * 1_000.0,
            duration_ms: duration_s * 1_000.0,
            run_fraction: duration_s / (run_end - run_start),
            steps: measured.len(),
            output_tokens,
            output_token_throughput_per_s: output_tokens.map(|tokens| tokens as f64 / duration_s),
            ttft_ms_avg: (!ttfts.is_empty())
                .then(|| ttfts.iter().sum::<f64>() / ttfts.len() as f64),
            ttft_ms_p50: quantile(&ttfts, 0.50),
            ttft_ms_p90: quantile(&ttfts, 0.90),
            ttft_ms_p99: quantile(&ttfts, 0.99),
            tpot_ms_p50: quantile(&tpots, 0.50),
            tpot_ms_p90: quantile(&tpots, 0.90),
            tpot_ms_p99: quantile(&tpots, 0.99),
            tpot_ms_token_weighted: token_weighted_tpot_ms(
                measured.iter().filter_map(|step| step.delivery),
            ),
        })
    }
}

/// Total delivery time divided by the tokens delivered in it.
///
/// A mean of per-request TPOTs gives a 5-token answer the weight of a 500-token
/// one, and a short answer's TPOT is the noisier of the two. This is the time a
/// token took, over all tokens.
pub(crate) fn token_weighted_tpot_ms(
    deliveries: impl Iterator<Item = (f64, usize)>,
) -> Option<f64> {
    let (time_ms, tokens) = deliveries.fold((0.0, 0), |(time_ms, tokens), (ms, count)| {
        (time_ms + ms, tokens + count)
    });
    (tokens > 0).then_some(time_ms / tokens as f64)
}

fn sorted(values: impl Iterator<Item = f64>) -> Vec<f64> {
    let mut values: Vec<f64> = values.collect();
    values.sort_by(f64::total_cmp);
    values
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fold fed directly, so the window arithmetic is tested without building
    /// whole records. `(unit, submit, complete)`; each step streams one token
    /// per 100 ms from 100 ms after its submission.
    fn fold(
        concurrency: usize,
        warmup_rounds: usize,
        steps: &[(&str, f64, f64)],
    ) -> SteadyStateFold {
        let mut fold = SteadyStateFold::new(SteadyStateConfig {
            concurrency,
            warmup_rounds,
        });
        for (unit, submit, complete) in steps {
            let count = ((complete - submit) * 10.0).round() as usize;
            for token in 1..=count {
                let at_ms = (submit * 1_000.0).round() as i64 + 100 * token as i64;
                *fold.tokens_per_ms.entry(at_ms).or_default() += 1;
            }
            fold.units.entry(unit.to_string()).or_default().push(Step {
                submit: *submit,
                complete: *complete,
                success: true,
                ttft_ms: Some(100.0),
                delivery: Some((100.0 * (count - 1) as f64, count - 1)),
                tpot_ms: Some(100.0),
            });
        }
        fold
    }

    #[test]
    fn the_window_ends_when_the_first_slot_finds_no_successor() {
        // Two slots, three units: c takes a's slot at 2 s, and b ends at 5 s with
        // nothing left to admit. From there c runs alone until 9 s.
        let steady = fold(2, 0, &[("a", 0.0, 2.0), ("b", 0.0, 5.0), ("c", 2.0, 9.0)])
            .finalize()
            .unwrap();

        assert_eq!((steady.start_ms, steady.duration_ms), (0.0, 5_000.0));
        assert_eq!(steady.steps, 2, "c straddles the end and is not measured");
        // Two slots at ten tokens a second each; the whole run would report
        // (20 + 50 + 70) / 9 s = 15.6 and blame the server for the tail.
        let throughput = steady.output_token_throughput_per_s.unwrap();
        assert!((throughput - 20.0).abs() < 0.5, "{throughput}");
    }

    #[test]
    fn warm_up_drops_the_opening_burst_of_every_slot() {
        let steps = [
            ("a", 0.0, 1.0),
            ("a", 1.0, 6.0),
            ("b", 0.0, 3.0),
            ("b", 3.0, 7.0),
        ];
        let steady = fold(2, 1, &steps).finalize().unwrap();

        // b is the last slot to leave its first round, at 3 s; a drains at 6 s.
        assert_eq!((steady.start_ms, steady.duration_ms), (3_000.0, 3_000.0));
        assert_eq!(steady.steps, 0, "both second rounds straddle an edge");
    }

    #[test]
    fn a_session_shorter_than_the_warm_up_is_warm_when_it_ends() {
        let steps = [
            ("a", 0.0, 1.0),
            ("b", 0.0, 2.0),
            ("b", 2.0, 9.0),
            ("c", 1.0, 8.0),
        ];
        let steady = fold(2, 1, &steps).finalize().unwrap();

        assert_eq!(steady.start_ms, 2_000.0);
    }

    #[test]
    fn a_run_that_never_holds_its_concurrency_reports_no_window() {
        let too_few = fold(3, 0, &[("a", 0.0, 1.0), ("b", 0.0, 1.0)]).finalize();
        assert!(too_few.unwrap_err().contains("fewer than the concurrency"));

        // a drains at 1 s while b is still in its warm-up round until 5 s.
        let steps = [("a", 0.0, 1.0), ("b", 0.0, 5.0), ("b", 5.0, 6.0)];
        let short = fold(2, 1, &steps).finalize();
        assert!(short.unwrap_err().contains("longer trace"));
    }

    #[test]
    fn without_a_timeline_throughput_is_absent_rather_than_estimated() {
        let mut fold = fold(1, 0, &[("a", 0.0, 1.0)]);
        fold.tokens_per_ms.clear();
        let steady = fold.finalize().unwrap();

        assert_eq!(steady.output_token_throughput_per_s, None);
        assert_eq!(steady.ttft_ms_p50, Some(100.0));
    }

    #[test]
    fn token_weighting_follows_tokens_not_requests() {
        // 10 tokens at 50 ms and 90 at 10 ms: the request mean would say 30 ms.
        let weighted = token_weighted_tpot_ms([(500.0, 10), (900.0, 90)].into_iter());
        assert_eq!(weighted, Some(14.0));
        assert_eq!(token_weighted_tpot_ms(std::iter::empty()), None);
    }
}
