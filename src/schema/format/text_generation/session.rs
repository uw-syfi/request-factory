//! The canonical text-generation session format: the one artifact a measured
//! replay and a simulated run are allowed to disagree about nothing in.
//!
//! A v2 file is *already materialized*. Its `prefix_len` is guaranteed to exist
//! in the replayed conversation by the time the round runs, so a consumer needs
//! no context policy and no reinterpretation — it reads two integers and builds
//! `previous_context[..prefix_len] + fresh(input_len)`. Everything that used to
//! be a runtime knob now happened upstream and is recorded in the manifest.
//!
//! The previous context of a first round is empty, unless the file carries the
//! `shared_prefix` tag: then it is the stream that the round names, the same
//! tokens for every session that names it.
//!
//! The layout is strict on purpose. Row order carries meaning (it is the
//! release order, and the tie-break under equal arrivals), so it is validated
//! rather than re-derived, and a consumer must never re-sort by identifier.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};

use crate::schema::tag::{
    RequestPriority, RequestSharedPrefix, RequestSlo, RequestSpeculative, SharedPrefix,
};
use crate::schema::{InputFileSchema, TraceTag};

/// Schema name recorded in the manifest and named on the command line. Consumers
/// select it explicitly; no consumer sniffs headers to discover it.
pub const SCHEMA_NAME: &str = "session-execution-v2";

/// Decimal places used for every millisecond field in a canonical file.
///
/// Fixed formatting is part of the canonical form, not a printing preference.
/// Rate scaling multiplies arrivals, and a session's rows must still be
/// byte-identical afterwards; and VibeSim converts milliseconds to its internal
/// clock by truncation, so two spellings of one instant can land on different
/// ticks.
/// The canonical column order, which is also the file's header.
///
/// Declared rather than derived from [`ExecutionRow`]'s field order: the order
/// is part of the format, and a consumer checking a header must be able to state
/// what it expects without constructing a row.
pub const COLUMNS: &[&str] = &[
    "request_id",
    "session_id",
    "round_idx",
    "arrival_time_ms",
    "prefix_len",
    "input_len",
    "output_len",
    "tool_wait_after_ms",
];

pub const MILLISECOND_DECIMALS: usize = 6;

pub fn format_milliseconds(value: f64) -> String {
    let mut formatted = String::new();
    let _ = write!(formatted, "{:.*}", MILLISECOND_DECIMALS, value);
    formatted
}

/// One round of one session, fully materialized.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExecutionRow {
    /// Globally unique, opaque. Carried by the file rather than derived, so a
    /// consumer's identifiers survive any later change to how they are minted.
    pub request_id: String,
    pub session_id: String,
    pub round_idx: usize,
    /// Session start offset from the beginning of *this* trace. Identical on
    /// every row of one session; only round 0 consumes it, later rounds release
    /// from their predecessor's completion.
    pub arrival_time_ms: f64,
    /// Cache-eligible leading prefix copied from the previous realized context.
    /// Eligible, never a guaranteed hit.
    pub prefix_len: usize,
    /// Fresh tokens appended after that prefix. Zero is valid when `prefix_len`
    /// is positive.
    pub input_len: usize,
    pub output_len: usize,
    pub tool_wait_after_ms: f64,
}

impl ExecutionRow {
    pub fn total_prompt_len(&self) -> usize {
        self.prefix_len + self.input_len
    }
}

/// Mint the canonical request id for a round.
///
/// `session_` namespaces the id by the frontend that produced it, matching what
/// the independent frontend already does with `independent_{id}`. The corpus's
/// own name for the session is left alone in the `session_id` column — this
/// prefix is this client's, not the dataset's, which matters because published
/// sessions are often bare integers that say nothing about what they identify.
pub fn request_id(session_id: &str, round_idx: usize) -> String {
    format!("session_{session_id}_round_{round_idx:06}")
}

/// Read a canonical file, rejecting anything that is not canonical.
///
/// Structural corruption fails here rather than surfacing later as a puzzling
/// replay: the whole value of this format is that two independent consumers can
/// trust it without re-deriving anything.
pub fn load(path: &str, declaration: &InputFileSchema) -> Result<SessionPlans> {
    let mut reader = csv::Reader::from_path(path)
        .with_context(|| format!("failed to open {SCHEMA_NAME} trace: {path}"))?;
    let headers = reader
        .headers()
        .with_context(|| format!("failed to read the header of {path}"))?
        .clone();
    // Before a single row: a header that does not match the declaration means
    // the file is not the thing the run was told to replay, and every row after
    // it would be parsed under the wrong assumption.
    declaration
        .verify_header(headers.iter())
        .map_err(|mismatch| anyhow!("{path}: {mismatch}"))?;

    let reads_slo = declaration.carries(TraceTag::Slo);
    let reads_priority = declaration.carries(TraceTag::Priority);
    let reads_speculative = declaration.carries(TraceTag::Speculative);
    let reads_shared_prefix = declaration.carries(TraceTag::SharedPrefix);
    let mut rows: Vec<ExecutionRow> = Vec::new();
    let mut slos: Vec<RequestSlo> = Vec::new();
    let mut priority: Vec<RequestPriority> = Vec::new();
    let mut speculative: Vec<RequestSpeculative> = Vec::new();
    let mut shared_prefixes: Vec<Option<SharedPrefix>> = Vec::new();
    let mut shared_prefix_ordinals: HashMap<String, usize> = HashMap::new();
    for (index, record) in reader.records().enumerate() {
        let line = index + 2; // the header occupies line 1
        let record = record.with_context(|| format!("{path}: failed to read line {line}"))?;
        let row: ExecutionRow = record
            .deserialize(Some(&headers))
            .context("failed to parse a session-execution-v2 row")?;
        let slo = if reads_slo {
            let declared: RequestSlo = record
                .deserialize(Some(&headers))
                .context("failed to parse a session-execution-v2 row")?;
            declared.validate(&format!("{path} line {line}"))?;
            declared
        } else {
            RequestSlo::default()
        };
        slos.push(slo);
        let declared = if reads_priority {
            let declared: RequestPriority = record
                .deserialize(Some(&headers))
                .context("failed to parse a session-execution-v2 row")?;
            declared.validate(&format!("{path} line {line}"))?;
            declared
        } else {
            RequestPriority::default()
        };
        priority.push(declared);
        let declared = if reads_speculative {
            let declared: RequestSpeculative = record
                .deserialize(Some(&headers))
                .context("failed to parse a session-execution-v2 row")?;
            declared.validate(&format!("{path} line {line}"))?;
            declared
        } else {
            RequestSpeculative::default()
        };
        speculative.push(declared);
        let declared = if reads_shared_prefix {
            let declared: RequestSharedPrefix = record
                .deserialize(Some(&headers))
                .context("failed to parse a session-execution-v2 row")?;
            declared.validate(
                row.round_idx,
                row.prefix_len,
                &format!("{path} line {line}"),
            )?;
            declared
        } else {
            RequestSharedPrefix::default()
        };
        shared_prefixes.push(declared.shared_prefix.map(|name| {
            let next = shared_prefix_ordinals.len();
            let ordinal = *shared_prefix_ordinals.entry(name.clone()).or_insert(next);
            SharedPrefix { name, ordinal }
        }));
        rows.push(row);
    }
    validate_from_line(&rows, &shared_prefixes, 2)
        .with_context(|| format!("{path} is not a canonical {SCHEMA_NAME} trace"))?;
    Ok(group(
        rows.into_iter()
            .zip(slos)
            .zip(priority)
            .zip(speculative)
            .zip(shared_prefixes)
            .map(
                |((((row, slo), priority), speculative), shared_prefix)| SessionRound {
                    request_id: row.request_id,
                    session_id: row.session_id,
                    arrival_time: row.arrival_time_ms,
                    round_idx: row.round_idx,
                    prefix_len: row.prefix_len,
                    input_len: row.input_len,
                    input_ids: None,
                    output_len: row.output_len,
                    tool_wait_after_ms: row.tool_wait_after_ms,
                    slo,
                    priority,
                    speculative,
                    shared_prefix,
                },
            ),
    ))
}

/// Collect validated rounds, contiguous by session, into plans in file order.
pub(super) fn group(rounds: impl Iterator<Item = SessionRound>) -> SessionPlans {
    let mut sessions: SessionPlans = Vec::new();
    for round in rounds {
        match sessions.last_mut() {
            Some((session_id, rounds)) if *session_id == round.session_id => rounds.push(round),
            _ => sessions.push((round.session_id.clone(), vec![round])),
        }
    }
    sessions
}

/// One validated round in the session topology encoded by this format.
#[derive(Debug, Clone, PartialEq)]
pub struct SessionRound {
    pub request_id: String,
    pub session_id: String,
    pub arrival_time: f64,
    pub round_idx: usize,
    pub prefix_len: usize,
    pub input_len: usize,
    /// The fresh tokens themselves, when the file carries them. `None` leaves
    /// their content to the consumer, which only has to honour `input_len`.
    ///
    /// It also decides what `prefix_len` counts from: with recorded tokens the
    /// previous round's *prompt*, without them the previous realized context.
    pub input_ids: Option<Vec<u32>>,
    pub output_len: usize,
    pub tool_wait_after_ms: f64,
    pub slo: RequestSlo,
    pub priority: RequestPriority,
    pub speculative: RequestSpeculative,
    /// The stream a first round's `prefix_len` counts from, when the file names
    /// one. Always `None` on later rounds.
    pub shared_prefix: Option<SharedPrefix>,
}

/// Sessions in file/replay order, each containing rounds in round order.
pub type SessionPlans = Vec<(String, Vec<SessionRound>)>;

/// Validate the canonical layout and the per-row invariants of a CSV file, whose
/// header occupies line 1.
pub fn validate(rows: &[ExecutionRow]) -> Result<()> {
    validate_from_line(rows, &[], 2)
}

/// [`validate`], for a file whose first row stands on `first_line`, so that an
/// error names the right line with and without a header. `shared_prefixes` is
/// parallel to `rows`, or empty for a file that cannot name any.
pub(super) fn validate_from_line(
    rows: &[ExecutionRow],
    shared_prefixes: &[Option<SharedPrefix>],
    first_line: usize,
) -> Result<()> {
    if rows.is_empty() {
        bail!("trace has no rows");
    }

    // A canonical trace is self-contained: its clock starts when it does. A file
    // carved out of a larger source keeps that source's absolute offsets unless
    // it is rebased, and a consumer then idles through a lead-in that belongs to
    // sessions the file does not contain.
    if rows[0].arrival_time_ms != 0.0 {
        bail!(
            "line {first_line}: the earliest arrival_time_ms is {}, expected 0 — a canonical trace \
             is rebased so its own first session arrives at the origin",
            rows[0].arrival_time_ms
        );
    }

    let mut seen_request_ids: HashSet<&str> = HashSet::new();
    let mut finished_sessions: HashSet<&str> = HashSet::new();
    let mut current_session: Option<&str> = None;
    let mut current_arrival = f64::NEG_INFINITY;
    let mut previous_block_arrival = f64::NEG_INFINITY;
    let mut expected_round_idx = 0usize;

    for (index, row) in rows.iter().enumerate() {
        let line = index + first_line;
        if row.request_id.is_empty() {
            bail!("line {line}: request_id is empty");
        }
        if row.session_id.is_empty() {
            bail!("line {line}: session_id is empty");
        }
        if !seen_request_ids.insert(row.request_id.as_str()) {
            bail!("line {line}: duplicate request_id {:?}", row.request_id);
        }
        if !row.arrival_time_ms.is_finite() || row.arrival_time_ms < 0.0 {
            bail!(
                "line {line}: arrival_time_ms must be finite and non-negative, got {}",
                row.arrival_time_ms
            );
        }
        if !row.tool_wait_after_ms.is_finite() || row.tool_wait_after_ms < 0.0 {
            bail!(
                "line {line}: tool_wait_after_ms must be finite and non-negative, got {}",
                row.tool_wait_after_ms
            );
        }
        if row.output_len == 0 {
            bail!("line {line}: output_len must be positive");
        }
        if row.prefix_len == 0 && row.input_len == 0 {
            bail!("line {line}: a round with no prefix and no fresh input is an empty prompt");
        }

        let starts_new_session = current_session != Some(row.session_id.as_str());
        if starts_new_session {
            if let Some(previous) = current_session {
                finished_sessions.insert(previous);
                previous_block_arrival = current_arrival;
            }
            if finished_sessions.contains(row.session_id.as_str()) {
                bail!(
                    "line {line}: session {:?} resumes after another session; \
                     all rows of one session must be contiguous",
                    row.session_id
                );
            }
            if row.arrival_time_ms < previous_block_arrival {
                bail!(
                    "line {line}: session blocks must be ordered by nondecreasing \
                     arrival_time_ms ({} follows {})",
                    row.arrival_time_ms,
                    previous_block_arrival
                );
            }
            if row.round_idx != 0 {
                bail!(
                    "line {line}: session {:?} starts at round_idx {}, expected 0",
                    row.session_id,
                    row.round_idx
                );
            }
            let names_a_stream = shared_prefixes.get(index).is_some_and(Option::is_some);
            if row.prefix_len != 0 && !names_a_stream {
                bail!(
                    "line {line}: round 0 of session {:?} declares prefix_len {}, but a \
                     session's first round has no previous context to copy from and this one \
                     names no shared_prefix",
                    row.session_id,
                    row.prefix_len
                );
            }
            current_session = Some(row.session_id.as_str());
            current_arrival = row.arrival_time_ms;
            expected_round_idx = 0;
        } else {
            expected_round_idx += 1;
            if row.round_idx != expected_round_idx {
                bail!(
                    "line {line}: session {:?} jumps to round_idx {}, expected {}",
                    row.session_id,
                    row.round_idx,
                    expected_round_idx
                );
            }
            if row.arrival_time_ms != current_arrival {
                bail!(
                    "line {line}: session {:?} declares arrival_time_ms {} but its first row \
                     declared {}; the value must be identical on every row of a session",
                    row.session_id,
                    row.arrival_time_ms,
                    current_arrival
                );
            }
        }

        if row.request_id != request_id(&row.session_id, row.round_idx) {
            bail!(
                "line {line}: request_id {:?} does not match the canonical form {:?}",
                row.request_id,
                request_id(&row.session_id, row.round_idx)
            );
        }
    }

    Ok(())
}

/// One row of the normalized plan both consumers export for differential
/// comparison. Deliberately not the CSV row: it adds the resolved causal link,
/// which is what a scheduler acts on and where the two systems could silently
/// disagree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlanRow {
    pub request_id: String,
    pub session_id: String,
    pub round_idx: usize,
    pub session_arrival_time_ms: String,
    pub predecessor_request_id: Option<String>,
    pub prefix_len: usize,
    pub input_len: usize,
    pub output_len: usize,
    pub tool_wait_after_ms: String,
}

/// Project a canonical trace into its normalized plan, preserving row order.
pub fn plan(rows: &[ExecutionRow]) -> Vec<PlanRow> {
    rows.iter()
        .map(|row| PlanRow {
            request_id: row.request_id.clone(),
            session_id: row.session_id.clone(),
            round_idx: row.round_idx,
            session_arrival_time_ms: format_milliseconds(row.arrival_time_ms),
            predecessor_request_id: row
                .round_idx
                .checked_sub(1)
                .map(|previous| request_id(&row.session_id, previous)),
            prefix_len: row.prefix_len,
            input_len: row.input_len,
            output_len: row.output_len,
            tool_wait_after_ms: format_milliseconds(row.tool_wait_after_ms),
        })
        .collect()
}

/// Write a canonical trace, header and all.
///
/// Here rather than in the generator that happens to run today: the byte
/// formatting *is* the format. Two consumers must read the same milliseconds, so
/// there is one place that writes them, and a second generator cannot introduce
/// a second spelling of an instant.
///
/// Deliberately takes rows that have already been validated rather than
/// validating here — a caller that writes an invalid trace should learn it from
/// [`validate`], by name, not from a writer refusing halfway through a file.
pub fn write_csv(path: &Path, rows: &[ExecutionRow]) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("failed to create {}", parent.display()))?;
        }
    }
    let mut writer = csv::Writer::from_path(path)
        .with_context(|| format!("failed to write {}", path.display()))?;
    writer.write_record(COLUMNS)?;
    for row in rows {
        writer.write_record([
            row.request_id.as_str(),
            row.session_id.as_str(),
            &row.round_idx.to_string(),
            &format_milliseconds(row.arrival_time_ms),
            &row.prefix_len.to_string(),
            &row.input_len.to_string(),
            &row.output_len.to_string(),
            &format_milliseconds(row.tool_wait_after_ms),
        ])?;
    }
    writer.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(
        session: &str,
        round_idx: usize,
        arrival: f64,
        prefix: usize,
        input: usize,
    ) -> ExecutionRow {
        ExecutionRow {
            request_id: request_id(session, round_idx),
            session_id: session.to_string(),
            round_idx,
            arrival_time_ms: arrival,
            prefix_len: prefix,
            input_len: input,
            output_len: 4,
            tool_wait_after_ms: 0.0,
        }
    }

    #[test]
    fn accepts_a_canonical_two_session_trace() {
        let rows = vec![
            row("a", 0, 0.0, 0, 512),
            row("a", 1, 0.0, 516, 128),
            row("b", 0, 250.0, 0, 400),
        ];
        validate(&rows).unwrap();
    }

    #[test]
    fn loader_preserves_a_declared_speculative_tag() {
        let path = std::env::temp_dir().join(format!(
            "req_frontend_session_speculative_{}.csv",
            std::process::id()
        ));
        std::fs::write(
            &path,
            "request_id,session_id,round_idx,arrival_time_ms,prefix_len,input_len,output_len,tool_wait_after_ms,accept_rate\n\
             session_a_round_000000,a,0,0.000000,0,16,4,0.000000,0.75\n",
        )
        .unwrap();
        let input_file_schema = InputFileSchema::new(
            crate::schema::InputFileFormat::TextGenerationSessionExecutionV2,
            vec![TraceTag::Speculative],
        )
        .unwrap();

        let sessions = load(path.to_str().unwrap(), &input_file_schema).unwrap();
        std::fs::remove_file(path).ok();

        assert_eq!(sessions[0].1[0].speculative.accept_rate, Some(0.75));
    }

    fn load_shared(name: &str, rows: &str) -> Result<SessionPlans> {
        let path = std::env::temp_dir().join(format!(
            "req_frontend_session_shared_prefix_{name}_{}.csv",
            std::process::id()
        ));
        std::fs::write(
            &path,
            format!("{},shared_prefix\n{rows}", COLUMNS.join(",")),
        )
        .unwrap();
        let input_file_schema = InputFileSchema::new(
            crate::schema::InputFileFormat::TextGenerationSessionExecutionV2,
            vec![TraceTag::SharedPrefix],
        )
        .unwrap();
        let loaded = load(path.to_str().unwrap(), &input_file_schema);
        std::fs::remove_file(path).ok();
        loaded
    }

    #[test]
    fn a_first_round_may_copy_its_prefix_from_a_named_stream() {
        let sessions = load_shared(
            "named",
            "session_a_round_000000,a,0,0,12,4,4,0,x\n\
             session_a_round_000001,a,1,0,20,4,4,0,\n\
             session_b_round_000000,b,0,0,0,16,4,0,\n\
             session_c_round_000000,c,0,0,8,4,4,0,y\n\
             session_d_round_000000,d,0,0,6,4,4,0,x\n",
        )
        .unwrap();

        let first_rounds: Vec<_> = sessions
            .iter()
            .map(|(_, rounds)| {
                let shared = rounds[0].shared_prefix.as_ref();
                shared.map(|shared| (shared.name.as_str(), shared.ordinal))
            })
            .collect();
        assert_eq!(
            first_rounds,
            [Some(("x", 0)), None, Some(("y", 1)), Some(("x", 0))]
        );
        assert_eq!(sessions[0].1[1].shared_prefix, None);
    }

    #[test]
    fn a_shared_prefix_that_its_row_cannot_use_is_rejected() {
        for (case, rows, expected) in [
            (
                "unnamed",
                "session_a_round_000000,a,0,0,12,4,4,0,\n",
                "no previous context",
            ),
            (
                "empty",
                "session_a_round_000000,a,0,0,0,4,4,0,x\n",
                "shares nothing",
            ),
            (
                "later",
                "session_a_round_000000,a,0,0,0,4,4,0,\n\
                 session_a_round_000001,a,1,0,8,4,4,0,x\n",
                "only a session's first round",
            ),
        ] {
            let error = format!("{:#}", load_shared(case, rows).unwrap_err());
            assert!(error.contains(expected), "{case}: {error}");
        }
    }

    #[test]
    fn rejects_a_trace_that_does_not_start_at_the_origin() {
        let rows = vec![row("a", 0, 1_173_758.075312, 0, 512)];
        let error = validate(&rows).unwrap_err().to_string();
        assert!(error.contains("rebased"), "{error}");
    }

    #[test]
    fn rejects_a_nonzero_prefix_on_a_first_round() {
        let rows = vec![row("a", 0, 0.0, 128, 512)];
        let error = validate(&rows).unwrap_err().to_string();
        assert!(error.contains("no previous context"), "{error}");
    }

    #[test]
    fn rejects_interleaved_sessions() {
        let rows = vec![
            row("a", 0, 0.0, 0, 512),
            row("b", 0, 10.0, 0, 400),
            row("a", 1, 0.0, 516, 128),
        ];
        let error = validate(&rows).unwrap_err().to_string();
        assert!(error.contains("contiguous"), "{error}");
    }

    #[test]
    fn rejects_a_gap_in_round_indices() {
        let rows = vec![row("a", 0, 0.0, 0, 512), row("a", 2, 0.0, 516, 128)];
        let error = validate(&rows).unwrap_err().to_string();
        assert!(error.contains("expected 1"), "{error}");
    }

    #[test]
    fn rejects_disagreeing_arrivals_inside_one_session() {
        let rows = vec![row("a", 0, 0.0, 0, 512), row("a", 1, 5.0, 516, 128)];
        let error = validate(&rows).unwrap_err().to_string();
        assert!(error.contains("identical on every row"), "{error}");
    }

    #[test]
    fn rejects_session_blocks_out_of_arrival_order() {
        let rows = vec![
            row("a", 0, 0.0, 0, 512),
            row("b", 0, -0.0, 0, 400),
            row("c", 0, 100.0, 0, 1),
            row("d", 0, 10.0, 0, 1),
        ];
        let error = validate(&rows).unwrap_err().to_string();
        assert!(error.contains("nondecreasing"), "{error}");
    }

    #[test]
    fn accepts_zero_fresh_input_when_a_prefix_exists() {
        let rows = vec![
            row("a", 0, 0.0, 0, 512),
            ExecutionRow {
                request_id: request_id("a", 1),
                session_id: "a".to_string(),
                round_idx: 1,
                arrival_time_ms: 0.0,
                prefix_len: 516,
                input_len: 0,
                output_len: 4,
                tool_wait_after_ms: 0.0,
            },
        ];
        validate(&rows).unwrap();
    }

    #[test]
    fn plan_links_each_round_to_its_predecessor() {
        let rows = vec![
            row("a", 0, 0.0, 0, 512),
            row("a", 1, 0.0, 516, 128),
            row("b", 0, 250.0, 0, 400),
        ];

        let plan = plan(&rows);

        assert_eq!(plan[0].predecessor_request_id, None);
        assert_eq!(
            plan[1].predecessor_request_id.as_deref(),
            Some("session_a_round_000000")
        );
        assert_eq!(plan[2].predecessor_request_id, None);
        assert_eq!(plan[2].session_arrival_time_ms, "250.000000");
    }
}
