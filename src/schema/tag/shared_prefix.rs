//! The column the `shared_prefix` trace tag adds to a session row.
//!
//! Sessions of one application open alike: the same instructions and tool
//! definitions stand in front of every first prompt. A session format can only
//! copy a prefix from the session's own past, so without this tag that opening
//! is fresh text in each session, and the cache reuse it had is lost.
//!
//! The tag names the opening; how much of it a session uses stays in the
//! format's own `prefix_len`. Two sessions of one name therefore share the
//! shorter of their two lengths, and the file needs no table of openings.

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

/// What the `shared_prefix` tag declares about one row.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RequestSharedPrefix {
    /// Opaque name of the token stream this session's first prompt begins with.
    /// Blank on every later round, and on a session that shares nothing.
    #[serde(default)]
    pub shared_prefix: Option<String>,
}

impl RequestSharedPrefix {
    /// The name and `prefix_len` say one thing in two columns, so neither may
    /// stand without the other. A first round with a prefix and no name is the
    /// format's own rule and is refused there.
    pub fn validate(&self, round_idx: usize, prefix_len: usize, at: &str) -> Result<()> {
        let Some(name) = &self.shared_prefix else {
            return Ok(());
        };
        if round_idx != 0 {
            bail!(
                "{at}: shared_prefix {name:?} on round {round_idx}, but only a session's first \
                 round can begin with a shared stream; later rounds copy from their own context"
            );
        }
        if prefix_len == 0 {
            bail!("{at}: shared_prefix {name:?} with prefix_len 0 shares nothing; leave it blank");
        }
        Ok(())
    }
}

/// A named stream, resolved over the whole file.
#[derive(Clone, Debug, PartialEq)]
pub struct SharedPrefix {
    pub name: String,
    /// Position of the name among the file's names, in order of first use.
    ///
    /// Resolved by the loader, before an item limit or a shard drops sessions,
    /// so that every process of a run gives a name the same tokens.
    pub ordinal: usize,
}
