//! The columns the `dependency` trace tag adds to a session-execution-v2 row.
//!
//! A plain session trace chains each session's rounds and nothing else. Agentic
//! traces also have causal edges *between* sessions: an agent spawns subagent
//! sessions when one of its rounds completes, later waits for them before a
//! round of its own (a join), and parallel streams of one agent order their
//! requests by what had completed when each was recorded. This tag declares
//! those edges row by row, in the trace's own request ids:
//!
//! - `spawned_by` (first round of a session only): the request whose completion
//!   starts this session. The session is a *child*; it belongs to the spawning
//!   request's session tree and does not start on its own arrival.
//! - `spawn_wait_ms` (with `spawned_by` only): how long after that completion the
//!   child's first round is released. Blank means 0.
//! - `depends_on` (any round): `;`-separated request ids that must all complete
//!   before this round is released, in addition to whatever releases it
//!   otherwise (its arrival, its predecessor plus tool wait, or its spawn).
//!
//! Cross-row checks (that every id exists, that the edges form no cycle) need
//! the whole file and the consumer's id map, so they belong to the consumer.

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

/// What the `dependency` tag declares about one round.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RequestDependency {
    #[serde(default)]
    pub spawned_by: Option<String>,
    #[serde(default)]
    pub spawn_wait_ms: Option<f64>,
    #[serde(default)]
    pub depends_on: Option<String>,
}

impl RequestDependency {
    pub fn is_empty(&self) -> bool {
        self.spawned_by.as_deref().is_none_or(str::is_empty)
            && self.spawn_wait_ms.is_none()
            && self.depends_on.as_deref().is_none_or(str::is_empty)
    }

    /// The spawning request id, when this round starts a child session.
    pub fn spawn_parent(&self) -> Option<&str> {
        self.spawned_by.as_deref().filter(|id| !id.is_empty())
    }

    pub fn spawn_wait_ms_or_zero(&self) -> f64 {
        self.spawn_wait_ms.unwrap_or(0.0)
    }

    /// The request ids this round waits for, in declared order.
    pub fn depends_on_ids(&self) -> impl Iterator<Item = &str> {
        self.depends_on
            .as_deref()
            .unwrap_or("")
            .split(';')
            .map(str::trim)
            .filter(|id| !id.is_empty())
    }

    /// Per-row checks: `round_idx` is the row's round in its session.
    pub fn validate(&self, at: &str, round_idx: usize, request_id: &str) -> Result<()> {
        if let Some(wait) = self.spawn_wait_ms {
            if !wait.is_finite() || wait < 0.0 {
                bail!("{at}: spawn_wait_ms must be finite and non-negative");
            }
            if self.spawn_parent().is_none() {
                bail!("{at}: spawn_wait_ms requires spawned_by");
            }
        }
        if self.spawn_parent().is_some() && round_idx != 0 {
            bail!(
                "{at}: spawned_by is declared on round {round_idx}; only a session's first round \
                 is spawned, later rounds follow their predecessor"
            );
        }
        if self.spawn_parent() == Some(request_id)
            || self.depends_on_ids().any(|id| id == request_id)
        {
            bail!("{at}: a round cannot depend on itself");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dep(
        spawned_by: Option<&str>,
        wait: Option<f64>,
        depends_on: Option<&str>,
    ) -> RequestDependency {
        RequestDependency {
            spawned_by: spawned_by.map(str::to_string),
            spawn_wait_ms: wait,
            depends_on: depends_on.map(str::to_string),
        }
    }

    #[test]
    fn depends_on_splits_on_semicolons_and_skips_blanks() {
        let d = dep(None, None, Some("a; b;;c "));
        assert_eq!(d.depends_on_ids().collect::<Vec<_>>(), ["a", "b", "c"]);
        assert!(dep(None, None, Some("")).is_empty());
    }

    #[test]
    fn spawn_is_a_first_round_fact() {
        dep(Some("p"), Some(5.0), None)
            .validate("x", 0, "r")
            .unwrap();
        let error = dep(Some("p"), None, None)
            .validate("x", 1, "r")
            .unwrap_err();
        assert!(error.to_string().contains("first round"), "{error}");
    }

    #[test]
    fn rejects_a_wait_without_a_spawn_and_a_negative_wait() {
        assert!(dep(None, Some(1.0), None).validate("x", 0, "r").is_err());
        assert!(dep(Some("p"), Some(-1.0), None)
            .validate("x", 0, "r")
            .is_err());
    }

    #[test]
    fn rejects_a_self_edge() {
        assert!(dep(None, None, Some("r")).validate("x", 0, "r").is_err());
        assert!(dep(Some("r"), None, None).validate("x", 0, "r").is_err());
    }
}
