//! Selects cache breakpoints that keep the provider's prompt rules valid.

use litellm_llms_types::formats::messages::CacheControl;

use super::{
    layout::{Layout, Section},
    points::{Breakpoint, Points, Target},
    rules::broken,
};

/// A breakpoint the plan keeps: the block of a section it goes on and the control it writes.
#[derive(Debug, PartialEq)]
pub(super) struct Placement<'p> {
    pub(super) section: Section,
    pub(super) block: usize,
    pub(super) control: &'p CacheControl,
}

/// The message at `index`, counted from the end when negative.
fn resolved(index: i64, count: usize) -> Option<usize> {
    let count = i64::try_from(count).ok()?;
    let at = if index < 0 {
        index.checked_add(count)?
    } else {
        index
    };
    (0..count)
        .contains(&at)
        .then(|| usize::try_from(at).ok())
        .flatten()
}

impl Target {
    /// A role's messages come newest first, so the turns a next request reads back from are the
    /// ones it covers when slots run out.
    fn messages<'a>(&'a self, layout: &'a Layout<'_>) -> Box<dyn Iterator<Item = usize> + 'a> {
        match self {
            Self::Index(index) => Box::new(resolved(*index, layout.message_count()).into_iter()),
            Self::Role(role) => Box::new(layout.newest_of_role(role)),
        }
    }
}

/// The system point first, then each message point in the order the config lists them.
fn candidates<'p, 'a>(
    points: &'p Points,
    layout: &'a Layout<'_>,
) -> impl Iterator<Item = (Section, &'p Breakpoint)> + 'a
where
    'p: 'a,
{
    let system = points
        .system
        .iter()
        .map(|breakpoint| (Section::System, breakpoint));
    let messages = points.messages.iter().flat_map(move |point| {
        point
            .target
            .messages(layout)
            .map(move |index| (Section::Message(index), &point.breakpoint))
    });
    system.chain(messages)
}

/// Each candidate is kept when the prompt with it still holds every rule, so a prompt that
/// already breaks one is sent as written.
pub(super) fn plan<'p>(points: &'p Points, mut layout: Layout<'_>) -> Vec<Placement<'p>> {
    let mut remaining = super::rules::remaining_breakpoints(&layout);
    if remaining == 0 {
        return Vec::new();
    }
    let candidate_layout = layout.clone();
    let mut candidates = candidates(points, &candidate_layout);
    let mut placements = Vec::new();
    while remaining > 0 {
        let Some((section, breakpoint)) = candidates.next() else {
            break;
        };
        if let Some((next, block)) = layout.with_breakpoint(section, breakpoint.ttl)
            && broken(&next).next().is_none()
        {
            placements.push(Placement {
                section,
                block,
                control: &breakpoint.control,
            });
            layout = next;
            remaining -= 1;
        }
    }
    placements
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::resolved;

    #[rstest]
    #[case::first(0, 3, Some(0))]
    #[case::last(-1, 3, Some(2))]
    #[case::first_from_the_end(-3, 3, Some(0))]
    #[case::past_the_end(3, 3, None)]
    #[case::before_the_start(-4, 3, None)]
    #[case::the_most_negative(i64::MIN, 3, None)]
    fn an_index_resolves_as_python_indexes_a_list(
        #[case] index: i64,
        #[case] count: usize,
        #[case] at: Option<usize>,
    ) {
        assert_eq!(resolved(index, count), at);
    }
}
