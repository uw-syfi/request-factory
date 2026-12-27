mod priority;
mod session;
mod shared_prefix;
mod slo;
mod speculative;

use anyhow::{bail, Result};

use super::RequestFamily;

/// An orthogonal column bundle added to a complete input-file format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TraceTag {
    Session,
    Slo,
    Priority,
    Speculative,
    SharedPrefix,
}

impl TraceTag {
    pub const CHOICES: &'static [&'static str] =
        &["session", "slo", "priority", "speculative", "shared_prefix"];

    pub fn parse(name: &str) -> Result<Self> {
        Ok(match name {
            "session" => Self::Session,
            "slo" => Self::Slo,
            "priority" => Self::Priority,
            "speculative" => Self::Speculative,
            "shared_prefix" => Self::SharedPrefix,
            other => bail!(
                "unknown trace tag {other:?} (expected one of {:?})",
                Self::CHOICES
            ),
        })
    }

    pub fn name(self) -> &'static str {
        Self::CHOICES[self as usize]
    }

    pub fn columns(self) -> &'static [&'static str] {
        match self {
            Self::Session => &["session_id", "prefix_kv", "tool_wait_after_ms"],
            Self::Slo => &["ttft_slo_ms", "tpot_slo_ms", "e2e_slo_ms"],
            Self::Priority => &["priority"],
            Self::Speculative => &["accept_rate"],
            Self::SharedPrefix => &["shared_prefix"],
        }
    }

    pub fn applies_to(self, request_family: RequestFamily) -> bool {
        match self {
            Self::Session | Self::Slo | Self::Priority => true,
            Self::SharedPrefix => matches!(request_family, RequestFamily::TextGeneration),
            Self::Speculative => matches!(
                request_family,
                RequestFamily::TextGeneration
                    | RequestFamily::ImageToText
                    | RequestFamily::VideoToText
                    | RequestFamily::AudioToText
                    | RequestFamily::OmniGeneration
            ),
        }
    }
}

pub use priority::{RequestPriority, DEFAULT_PRIORITY};
pub use session::RequestSession;
pub use shared_prefix::{RequestSharedPrefix, SharedPrefix};
pub use slo::RequestSlo;
pub use speculative::{DecodingStrategy, RequestSpeculative};

#[cfg(test)]
mod tests {
    use super::*;

    /// `name()` indexes `CHOICES` by discriminant, which the compiler cannot check.
    #[test]
    fn every_tag_name_round_trips() {
        for name in TraceTag::CHOICES {
            assert_eq!(TraceTag::parse(name).unwrap().name(), *name);
        }
    }
}
