//! A text-generation session whose prompts are recorded token for token.
//!
//! [`super::session`] declares lengths and leaves the words to the consumer.
//! That is enough to measure scheduling and caching, and not enough whenever the
//! words decide the result: how many drafted tokens a speculative decoder keeps,
//! how long an answer runs before the model ends it. This format has the same
//! session topology and adds the words.
//!
//! One JSON object a line, one line a round. A round's prompt is the first
//! `prefix_len` tokens of the previous round's *prompt*, then `input_ids`. The
//! prefix never reaches into what the server answered: a recorded history already
//! holds the answer that was given at the time, and a round built on it does not
//! drift when the model under test says something else. It also makes every
//! prompt a function of the file alone, so two servers are asked the same thing.

use std::io::BufRead;

use anyhow::{bail, Context, Result};
use serde::Deserialize;

use super::session::{self, ExecutionRow, SessionPlans, SessionRound};

/// One line of the file. The scalar fields mean what they mean in
/// [`ExecutionRow`]; `input_len` is not declared because `input_ids` has it.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct TokenRow {
    request_id: String,
    session_id: String,
    round_idx: usize,
    arrival_time_ms: f64,
    prefix_len: usize,
    input_ids: Vec<u32>,
    output_len: usize,
    tool_wait_after_ms: f64,
}

/// Read and validate the whole file.
///
/// Topology is judged by the length-only format's own rules, so the two cannot
/// disagree about what a session is.
pub fn load(path: &str) -> Result<SessionPlans> {
    let file = std::fs::File::open(path).with_context(|| format!("failed to open {path}"))?;
    let mut rows = Vec::new();
    let mut contents = Vec::new();
    for (index, line) in std::io::BufReader::new(file).lines().enumerate() {
        let line_number = index + 1;
        let line = line.with_context(|| format!("{path}: failed to read line {line_number}"))?;
        let row: TokenRow = serde_json::from_str(&line)
            .with_context(|| format!("{path}: failed to parse line {line_number}"))?;
        rows.push(ExecutionRow {
            request_id: row.request_id,
            session_id: row.session_id,
            round_idx: row.round_idx,
            arrival_time_ms: row.arrival_time_ms,
            prefix_len: row.prefix_len,
            input_len: row.input_ids.len(),
            output_len: row.output_len,
            tool_wait_after_ms: row.tool_wait_after_ms,
        });
        contents.push(row.input_ids);
    }
    session::validate_from_line(&rows, &[], 1)
        .and_then(|()| validate_prefixes(&rows))
        .with_context(|| format!("{path} is not a canonical session-tokens-v1 trace"))?;
    Ok(session::group(rows.into_iter().zip(contents).map(
        |(row, input_ids)| SessionRound {
            request_id: row.request_id,
            session_id: row.session_id,
            arrival_time: row.arrival_time_ms,
            round_idx: row.round_idx,
            prefix_len: row.prefix_len,
            input_len: row.input_len,
            input_ids: Some(input_ids),
            output_len: row.output_len,
            tool_wait_after_ms: row.tool_wait_after_ms,
            slo: Default::default(),
            priority: Default::default(),
            speculative: Default::default(),
            shared_prefix: None,
        },
    )))
}

/// A prefix longer than the prompt it is copied from is a broken file here, not
/// a shortfall to repair at run time: every prompt length is known up front.
fn validate_prefixes(rows: &[ExecutionRow]) -> Result<()> {
    for (index, pair) in rows.windows(2).enumerate() {
        let (previous, row) = (&pair[0], &pair[1]);
        if row.round_idx > 0 && row.prefix_len > previous.total_prompt_len() {
            bail!(
                "line {}: prefix_len {} is longer than the previous round's prompt of {} tokens",
                index + 2,
                row.prefix_len,
                previous.total_prompt_len()
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn load_text(name: &str, text: &str) -> Result<SessionPlans> {
        let path = std::env::temp_dir().join(format!(
            "req_frontend_session_tokens_{name}_{}.jsonl",
            std::process::id()
        ));
        std::fs::write(&path, text).unwrap();
        let loaded = load(path.to_str().unwrap());
        std::fs::remove_file(path).ok();
        loaded
    }

    fn row(session: &str, round: usize, prefix_len: usize, input_ids: &str) -> String {
        format!(
            "{{\"request_id\":\"session_{session}_round_{round:06}\",\"session_id\":\"{session}\",\
             \"round_idx\":{round},\"arrival_time_ms\":0,\"prefix_len\":{prefix_len},\
             \"input_ids\":{input_ids},\"output_len\":4,\"tool_wait_after_ms\":1.5}}\n"
        )
    }

    #[test]
    fn rounds_carry_their_own_tokens_and_group_by_session() {
        let text = row("a", 0, 0, "[7,8,9]") + &row("a", 1, 2, "[5]") + &row("b", 0, 0, "[1]");
        let sessions = load_text("groups", &text).unwrap();

        assert_eq!(sessions.len(), 2);
        assert_eq!(sessions[0].1[1].input_ids.as_deref(), Some(&[5][..]));
        assert_eq!(sessions[0].1[1].input_len, 1);
        assert_eq!(sessions[0].1[1].prefix_len, 2);
        assert_eq!(sessions[0].1[1].tool_wait_after_ms, 1.5);
    }

    #[test]
    fn a_prefix_longer_than_the_previous_prompt_is_rejected() {
        let text = row("a", 0, 0, "[7,8,9]") + &row("a", 1, 4, "[5]");
        let error = format!("{:#}", load_text("prefix", &text).unwrap_err());
        assert!(
            error.contains("line 2") && error.contains("prompt of 3 tokens"),
            "{error}"
        );
    }

    #[test]
    fn topology_errors_name_the_json_line() {
        let text = row("a", 0, 0, "[7]") + &row("a", 2, 1, "[5]");
        let error = format!("{:#}", load_text("topology", &text).unwrap_err());
        assert!(
            error.contains("line 2") && error.contains("round_idx 2"),
            "{error}"
        );
    }

    #[test]
    fn an_unknown_field_is_rejected() {
        let text =
            row("a", 0, 0, "[7]").replace("\"prefix_len\"", "\"input_len\":1,\"prefix_len\"");
        assert!(load_text("unknown", &text).is_err());
    }
}
