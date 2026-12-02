//! Encodes provider rules that limit cache breakpoint placement.

use strum::VariantArray;

use super::layout::Layout;

const BREAKPOINT_LIMIT: usize = 4;

/// What a provider refuses a prompt over. This module's `AGENTS.md` lists the docs each quotes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::VariantArray)]
#[cfg_attr(test, derive(serde::Deserialize), serde(rename_all = "snake_case"))]
pub(super) enum Rule {
    /// "Maximum 4 breakpoints", automatic caching's included.
    AtMostFourBreakpoints,
    /// "a 1-hour cache entry must appear before any 5-minute cache entries".
    LongerTtlFirst,
    /// Automatic caching lands on the last block that takes a breakpoint, and a breakpoint of
    /// another ttl already there is refused.
    AutomaticMatchesItsBlock,
}

impl Rule {
    fn holds(self, layout: &Layout<'_>) -> bool {
        match self {
            Self::AtMostFourBreakpoints => layout.breakpoints().count() <= BREAKPOINT_LIMIT,
            Self::LongerTtlFirst => layout
                .breakpoints()
                .is_sorted_by(|before, after| before >= after),
            Self::AutomaticMatchesItsBlock => {
                match (
                    layout.automatic,
                    layout.automatic_block().and_then(|block| block.mark),
                ) {
                    (Some(automatic), Some(mark)) => automatic == mark,
                    _ => true,
                }
            }
        }
    }
}

pub(super) fn broken<'a>(layout: &'a Layout<'_>) -> impl Iterator<Item = Rule> + 'a {
    Rule::VARIANTS
        .iter()
        .copied()
        .filter(move |rule| !rule.holds(layout))
}

pub(super) fn remaining_breakpoints(layout: &Layout<'_>) -> usize {
    BREAKPOINT_LIMIT.saturating_sub(layout.breakpoints().count())
}

#[cfg(test)]
mod tests {
    use litellm_llms_types::formats::messages::MessagesRequest;
    use rstest::rstest;
    use serde::Deserialize;
    use serde_json::{Value, json};

    use super::{Rule, broken};
    use crate::prompt_cache::messages::layout;

    #[derive(Deserialize)]
    struct RuleCase {
        name: String,
        request: Value,
        breaks: Vec<Rule>,
    }

    #[derive(Deserialize)]
    struct RuleCases {
        cases: Vec<RuleCase>,
    }

    /// Each case is a prompt the provider docs accept or refuse, with the rules it breaks.
    #[rstest]
    fn a_prompt_breaks_the_rules_the_docs_refuse_it_over() {
        let RuleCases { cases } = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/prompt_cache_rules.json"
        )))
        .unwrap();
        assert!(!cases.is_empty());

        let mismatched: Vec<(String, Vec<Rule>, Vec<Rule>)> = cases
            .into_iter()
            .filter_map(|case| {
                let fields = case.request.as_object().unwrap().clone();
                let request: MessagesRequest = serde_json::from_value(Value::Object(
                    [
                        ("model".to_owned(), json!("m")),
                        ("max_tokens".to_owned(), json!(1)),
                    ]
                    .into_iter()
                    .chain(fields)
                    .collect(),
                ))
                .unwrap();
                let found: Vec<Rule> = broken(&layout(&request).unwrap()).collect();
                (found != case.breaks).then_some((case.name, found, case.breaks))
            })
            .collect();

        assert_eq!(mismatched, []);
    }
}
