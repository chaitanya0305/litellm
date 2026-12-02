//! Describes the provider-rendered prompt layout and its breakpoint constraints.

use litellm_llms_types::{
    formats::messages::{CacheControl, CacheTtl},
    recognized::Recognized,
};

/// A cache control's lifetime: its `ttl`, five minutes when it names none, and `None` for one
/// the provider refuses.
pub(super) fn lifetime(control: &CacheControl) -> Option<CacheTtl> {
    match &control.ttl {
        None => Some(CacheTtl::FiveMinutes),
        Some(Recognized::Known(ttl)) => Some(*ttl),
        Some(Recognized::Unrecognized(_)) => None,
    }
}

/// The breakpoint a `cache_control` field asks for: none for an absent or `null` one, and
/// `None` for one the provider refuses.
pub(super) fn breakpoint(control: Option<&Recognized<CacheControl>>) -> Option<Option<CacheTtl>> {
    match control {
        None | Some(Recognized::Unrecognized(serde_json::Value::Null)) => Some(None),
        Some(Recognized::Known(control)) => lifetime(control).map(Some),
        Some(Recognized::Unrecognized(_)) => None,
    }
}

/// One block the provider renders.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Block {
    pub(super) takes_breakpoint: bool,
    pub(super) mark: Option<CacheTtl>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Section {
    Tools,
    System,
    Message(usize),
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct Part<'a> {
    pub(super) section: Section,
    pub(super) role: Option<&'a str>,
    pub(super) blocks: Vec<Block>,
}

/// A prompt as its cache reads it: every block in the order the provider renders them, tools,
/// then the system prompt, then the messages, with the breakpoint each carries, and the one
/// top-level automatic caching adds.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Layout<'a> {
    pub(super) parts: Vec<Part<'a>>,
    pub(super) automatic: Option<CacheTtl>,
}

impl Layout<'_> {
    /// Every breakpoint's lifetime in render order, automatic caching's last, where it lands.
    pub(super) fn breakpoints(&self) -> impl Iterator<Item = CacheTtl> + '_ {
        self.parts
            .iter()
            .flat_map(|part| &part.blocks)
            .filter_map(|block| block.mark)
            .chain(self.automatic)
    }

    /// The block automatic caching lands on: the last one that takes a breakpoint.
    pub(super) fn automatic_block(&self) -> Option<&Block> {
        self.parts
            .iter()
            .rev()
            .flat_map(|part| part.blocks.iter().rev())
            .find(|block| block.takes_breakpoint)
    }

    pub(super) fn message_count(&self) -> usize {
        self.parts
            .iter()
            .filter(|part| matches!(part.section, Section::Message(_)))
            .count()
    }

    /// The messages of `role`, newest first.
    pub(super) fn newest_of_role<'a>(&'a self, role: &'a str) -> impl Iterator<Item = usize> + 'a {
        self.parts
            .iter()
            .rev()
            .filter_map(move |part| match part.section {
                Section::Message(index) if part.role == Some(role) => Some(index),
                _ => None,
            })
    }

    /// This layout with a breakpoint on `section`, and the block it goes on: the last block that
    /// takes one, in a part that carries none yet.
    pub(super) fn with_breakpoint(&self, section: Section, ttl: CacheTtl) -> Option<(Self, usize)> {
        let at = self.parts.iter().position(|part| part.section == section)?;
        let part = &self.parts[at];
        if part.blocks.iter().any(|block| block.mark.is_some()) {
            return None;
        }
        let block = part
            .blocks
            .iter()
            .rposition(|block| block.takes_breakpoint)?;
        let mut next = self.clone();
        next.parts[at].blocks[block].mark = Some(ttl);
        Some((next, block))
    }
}
