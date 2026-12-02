//! Reads and places cache breakpoints on Messages request blocks.

use litellm_llms_types::{
    formats::messages::{
        CacheControl, ContentBlock, ContentBlockType, Message, MessageContent,
        MessagesOptionalParams, MessagesRequest, MessagesTool, SystemPrompt,
    },
    recognized::Recognized,
};
use serde::Deserialize;

use super::{
    layout::{Block, Layout, Part, Section, breakpoint},
    plan::{Placement, plan},
    points::Points,
};

/// "Thinking blocks cannot be directly cached with cache_control", nor can "Empty text blocks".
fn takes_breakpoint(block: &ContentBlock) -> bool {
    match block.known_type() {
        Some(ContentBlockType::Thinking | ContentBlockType::RedactedThinking) => false,
        Some(ContentBlockType::Text) => block.text.as_deref().is_some_and(|text| !text.is_empty()),
        _ => true,
    }
}

fn text_block(text: &str) -> Block {
    Block {
        takes_breakpoint: !text.is_empty(),
        mark: None,
    }
}

fn content_block(block: &ContentBlock) -> Option<Block> {
    Some(Block {
        takes_breakpoint: takes_breakpoint(block),
        mark: breakpoint(block.cache_control.as_ref())?,
    })
}

fn blocks(blocks: &[ContentBlock]) -> Option<Vec<Block>> {
    blocks.iter().map(content_block).collect()
}

/// The one field of a tool the layout reads.
#[derive(Deserialize)]
struct ToolBreakpoint {
    #[serde(default, deserialize_with = "litellm_llms_types::recognized::present")]
    cache_control: Option<Recognized<CacheControl>>,
}

fn tool_block(tool: &Recognized<MessagesTool>) -> Option<Block> {
    let read = match tool {
        Recognized::Known(
            MessagesTool::Advisor { extra }
            | MessagesTool::ToolSearchRegex { extra }
            | MessagesTool::ToolSearchBm25 { extra },
        ) => ToolBreakpoint::deserialize(extra),
        Recognized::Unrecognized(tool) => ToolBreakpoint::deserialize(tool),
    };
    Some(Block {
        takes_breakpoint: true,
        mark: breakpoint(read.ok()?.cache_control.as_ref())?,
    })
}

fn system_blocks(system: &Recognized<SystemPrompt>) -> Option<Vec<Block>> {
    match system.as_known()? {
        SystemPrompt::Text(text) => Some(vec![text_block(text)]),
        SystemPrompt::Blocks(system) => blocks(system),
    }
}

fn message_part((index, message): (usize, &Recognized<Message>)) -> Option<Part<'_>> {
    let message = message.as_known()?;
    Some(Part {
        section: Section::Message(index),
        role: Some(&message.role),
        blocks: match &message.content {
            MessageContent::Text(text) => vec![text_block(text)],
            MessageContent::Blocks(content) => blocks(content)?,
        },
    })
}

/// A field that is absent, or `read` of the one that is present.
fn present<T, U>(field: Option<T>, read: impl FnOnce(T) -> Option<U>) -> Option<Option<U>> {
    match field {
        None => Some(None),
        Some(field) => read(field).map(Some),
    }
}

/// `request` as its cache reads it, or `None` when a part of it does not parse, since the
/// breakpoints it carries there are unknown.
pub(super) fn layout(request: &MessagesRequest) -> Option<Layout<'_>> {
    let params = &request.params;
    let tools = present(params.tools.as_deref(), |tools| {
        tools.iter().map(tool_block).collect()
    })?;
    let system = present(params.system.as_ref(), system_blocks)?;
    let messages = request
        .messages
        .iter()
        .enumerate()
        .map(message_part)
        .collect::<Option<Vec<_>>>()?;
    let sections = [(Section::Tools, tools), (Section::System, system)];
    Some(Layout {
        parts: sections
            .into_iter()
            .filter_map(|(section, blocks)| {
                Some(Part {
                    section,
                    role: None,
                    blocks: blocks?,
                })
            })
            .chain(messages)
            .collect(),
        automatic: breakpoint(params.cache_control.as_ref())?,
    })
}

fn marked(blocks: Vec<ContentBlock>, placed: Option<&Placement<'_>>) -> Vec<ContentBlock> {
    let Some(placed) = placed else {
        return blocks;
    };
    blocks
        .into_iter()
        .enumerate()
        .map(|(index, block)| match index == placed.block {
            true => ContentBlock {
                cache_control: Some(Recognized::Known(placed.control.clone())),
                ..block
            },
            false => block,
        })
        .collect()
}

fn as_blocks(content: MessageContent) -> Vec<ContentBlock> {
    match content {
        MessageContent::Text(text) => vec![ContentBlock::text(text)],
        MessageContent::Blocks(blocks) => blocks,
    }
}

/// Every message's text becomes one text block, marked or not, as Python's hook sends it.
fn message_with(
    message: Recognized<Message>,
    placed: Option<&Placement<'_>>,
) -> Recognized<Message> {
    let Recognized::Known(message) = message else {
        return message;
    };
    Recognized::Known(Message {
        content: MessageContent::Blocks(marked(as_blocks(message.content), placed)),
        ..message
    })
}

/// A system prompt becomes blocks only when it is marked.
fn system_with(
    system: Recognized<SystemPrompt>,
    placed: Option<&Placement<'_>>,
) -> Recognized<SystemPrompt> {
    match (system, placed) {
        (Recognized::Known(system), Some(placed)) => {
            let blocks = match system {
                SystemPrompt::Text(text) => vec![ContentBlock::text(text)],
                SystemPrompt::Blocks(blocks) => blocks,
            };
            Recognized::Known(SystemPrompt::Blocks(marked(blocks, Some(placed))))
        }
        (system, _) => system,
    }
}

/// `request` with the breakpoints of `points` the provider's rules leave room for.
pub fn place_messages(request: MessagesRequest, points: &Points) -> MessagesRequest {
    if points.is_empty() {
        return request;
    }
    let Some(layout) = layout(&request) else {
        return request;
    };
    let placements = plan(points, layout);
    let placed = |section: Section| placements.iter().find(|placed| placed.section == section);
    MessagesRequest {
        messages: request
            .messages
            .into_iter()
            .enumerate()
            .map(|(index, message)| message_with(message, placed(Section::Message(index))))
            .collect(),
        params: MessagesOptionalParams {
            system: request
                .params
                .system
                .map(|system| system_with(system, placed(Section::System))),
            ..request.params
        },
        ..request
    }
}

#[cfg(test)]
mod tests {
    use litellm_llms_types::formats::messages::MessagesRequest;
    use proptest::prelude::*;
    use rstest::rstest;
    use serde::Deserialize;
    use serde_json::{Map, Value, json};

    use super::{layout, place_messages};
    use crate::prompt_cache::{Points, rules::broken};

    fn points(written: Value) -> Points {
        Points::read(Some(&serde_json::from_value(written).unwrap()))
    }

    fn with_model(fields: Value) -> Value {
        let Value::Object(fields) = fields else {
            panic!("case fields are an object")
        };
        Value::Object(
            [
                ("model".to_owned(), json!("test-model")),
                ("max_tokens".to_owned(), json!(64)),
            ]
            .into_iter()
            .chain(fields)
            .collect(),
        )
    }

    fn placed(request: &Value, written: &Value) -> Value {
        let request: MessagesRequest = serde_json::from_value(request.clone()).unwrap();
        serde_json::to_value(place_messages(request, &points(written.clone()))).unwrap()
    }

    #[derive(Deserialize)]
    struct SharedCase {
        name: String,
        points: Value,
        request: Value,
        sent: Value,
    }

    #[derive(Deserialize)]
    struct SharedCases {
        cases: Vec<SharedCase>,
    }

    /// `test_messages_points_match_the_rust_route` in
    /// `tests/unit/integrations/test_anthropic_cache_control_hook.py` reads the same cases, with
    /// what Python's hook sends where it differs.
    #[rstest]
    fn a_request_is_sent_with_the_breakpoints_the_rules_leave_room_for() {
        let SharedCases { cases } = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/prompt_cache_messages.json"
        )))
        .unwrap();
        assert!(!cases.is_empty());

        let mismatched: Vec<(String, Value, Value)> = cases
            .into_iter()
            .filter_map(|case| {
                let sent = placed(&with_model(case.request), &case.points);
                let expected = with_model(case.sent);
                (sent != expected).then_some((case.name, sent, expected))
            })
            .collect();

        assert_eq!(mismatched, []);
    }

    #[rstest]
    fn a_system_only_point_marks_a_text_prompt() {
        let request = json!({
            "system": "s",
            "messages": [{"role": "user", "content": "q"}]
        });
        let point = json!([{
            "location": "message",
            "role": "system",
            "control": {"type": "ephemeral", "ttl": "1h"}
        }]);
        let sent = json!({
            "system": [{
                "type": "text",
                "text": "s",
                "cache_control": {"type": "ephemeral", "ttl": "1h"}
            }],
            "messages": [{
                "role": "user",
                "content": [{"type": "text", "text": "q"}]
            }]
        });

        assert_eq!(placed(&with_model(request), &point), with_model(sent));
    }

    const SYSTEM_AND_LAST: &str = r#"[{"location": "message", "role": "system", "control": {"type": "ephemeral", "ttl": "1h"}}, {"location": "message", "index": -1, "control": {"type": "ephemeral", "ttl": "5m"}}]"#;

    /// Anthropic refuses each of these requests (checked 2026-12-02). A part that does not parse
    /// may carry breakpoints the planner cannot count, so such a request is sent as written.
    #[rstest]
    #[case::unparsed_message(json!({"system": "s", "messages": [{"role": "user", "content": "1"}, {"role": "user", "content": [{"type": "text", "text": 5}, {"type": "text", "text": "last"}]}]}))]
    #[case::unparsed_system(json!({"system": [{"type": "text", "text": 5}, {"type": "text", "text": "b"}], "messages": [{"role": "user", "content": "1"}]}))]
    #[case::unread_mark_on_a_tool(json!({"tools": [{"name": "a", "input_schema": {}, "cache_control": "x"}], "messages": [{"role": "user", "content": "1"}]}))]
    #[case::unread_automatic_caching(json!({"cache_control": "x", "messages": [{"role": "user", "content": "1"}]}))]
    #[case::unread_ttl(json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "1", "cache_control": {"type": "ephemeral", "ttl": "2h"}}]}, {"role": "user", "content": "2"}]}))]
    fn a_request_with_a_part_that_does_not_parse_is_sent_as_written(#[case] request: Value) {
        let request = with_model(request);

        assert_eq!(
            placed(&request, &serde_json::from_str(SYSTEM_AND_LAST).unwrap()),
            request
        );
    }

    /// Anthropic refuses these marks (checked 2026-12-02), so they hold no slot.
    #[rstest]
    #[case::message_level_mark(
        json!({"system": "s", "messages": [{"role": "user", "content": "hi", "cache_control": {"type": "ephemeral"}}]}),
        json!({"system": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral", "ttl": "1h"}}], "messages": [{"role": "user", "content": [{"type": "text", "text": "hi", "cache_control": {"type": "ephemeral", "ttl": "5m"}}], "cache_control": {"type": "ephemeral"}}]}),
    )]
    #[case::chat_shaped_tool_marks(
        json!({"system": "s", "tools": [{"type": "function", "function": {"name": "a", "parameters": {}, "cache_control": {"type": "ephemeral"}}}, {"type": "function", "function": {"name": "b", "parameters": {}, "cache_control": {"type": "ephemeral"}}}, {"type": "function", "function": {"name": "c", "parameters": {}, "cache_control": {"type": "ephemeral"}}}], "messages": [{"role": "user", "content": "q"}]}),
        json!({"system": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral", "ttl": "1h"}}], "tools": [{"type": "function", "function": {"name": "a", "parameters": {}, "cache_control": {"type": "ephemeral"}}}, {"type": "function", "function": {"name": "b", "parameters": {}, "cache_control": {"type": "ephemeral"}}}, {"type": "function", "function": {"name": "c", "parameters": {}, "cache_control": {"type": "ephemeral"}}}], "messages": [{"role": "user", "content": [{"type": "text", "text": "q", "cache_control": {"type": "ephemeral", "ttl": "5m"}}]}]}),
    )]
    #[case::prompt_cache_breakpoint_marks(
        json!({"system": "s", "messages": [{"role": "user", "content": [{"type": "text", "text": "a", "prompt_cache_breakpoint": {"mode": "explicit"}}, {"type": "text", "text": "q"}]}]}),
        json!({"system": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral", "ttl": "1h"}}], "messages": [{"role": "user", "content": [{"type": "text", "text": "a", "prompt_cache_breakpoint": {"mode": "explicit"}}, {"type": "text", "text": "q", "cache_control": {"type": "ephemeral", "ttl": "5m"}}]}]}),
    )]
    fn marks_the_provider_refuses_hold_no_slot(#[case] request: Value, #[case] sent: Value) {
        assert_eq!(
            placed(
                &with_model(request),
                &serde_json::from_str(SYSTEM_AND_LAST).unwrap()
            ),
            with_model(sent)
        );
    }

    fn control() -> impl Strategy<Value = Value> {
        prop_oneof![
            Just(json!({"type": "ephemeral"})),
            Just(json!({"type": "ephemeral", "ttl": "5m"})),
            Just(json!({"type": "ephemeral", "ttl": "1h"})),
        ]
    }

    fn with_mark(fields: Value, mark: Option<Value>) -> Value {
        match (fields, mark) {
            (Value::Object(fields), Some(mark)) => Value::Object(
                fields
                    .into_iter()
                    .chain([("cache_control".to_owned(), mark)])
                    .collect(),
            ),
            (fields, _) => fields,
        }
    }

    fn block() -> impl Strategy<Value = Value> {
        let kind = prop_oneof![
            Just(json!({"type": "text", "text": "t"})),
            Just(json!({"type": "text", "text": ""})),
            Just(json!({"type": "thinking", "thinking": "x", "signature": "s"})),
            Just(json!({"type": "tool_result", "tool_use_id": "t", "content": "r"})),
        ];
        (kind, prop::option::weighted(0.3, control()))
            .prop_map(|(block, mark)| with_mark(block, mark))
    }

    fn content() -> impl Strategy<Value = Value> {
        prop_oneof![
            Just(json!("m")),
            Just(json!("")),
            prop::collection::vec(block(), 0..4).prop_map(Value::from),
        ]
    }

    fn message() -> impl Strategy<Value = Value> {
        (prop_oneof![Just("user"), Just("assistant")], content())
            .prop_map(|(role, content)| json!({"role": role, "content": content}))
    }

    fn tool() -> impl Strategy<Value = Value> {
        prop::option::weighted(0.3, control())
            .prop_map(|mark| with_mark(json!({"name": "t", "input_schema": {}}), mark))
    }

    fn request() -> impl Strategy<Value = Value> {
        (
            prop::collection::vec(tool(), 0..3),
            prop::option::of(content()),
            prop::collection::vec(message(), 1..7),
            prop::option::weighted(0.2, control()),
        )
            .prop_map(|(tools, system, messages, automatic)| {
                let fields: Map<String, Value> = [
                    (!tools.is_empty()).then(|| ("tools".to_owned(), Value::from(tools))),
                    system.map(|system| ("system".to_owned(), system)),
                    Some(("messages".to_owned(), Value::from(messages))),
                    automatic.map(|automatic| ("cache_control".to_owned(), automatic)),
                ]
                .into_iter()
                .flatten()
                .collect();
                with_model(Value::Object(fields))
            })
    }

    fn point() -> impl Strategy<Value = Value> {
        let target = prop_oneof![
            Just(json!({"role": "system"})),
            Just(json!({"role": "user"})),
            Just(json!({"role": "assistant"})),
            (-3i64..3).prop_map(|index| json!({"index": index})),
        ];
        (target, prop::option::of(control())).prop_map(|(target, control)| {
            let Value::Object(fields) = target else {
                unreachable!("a target is an object")
            };
            Value::Object(
                fields
                    .into_iter()
                    .chain([("location".to_owned(), json!("message"))])
                    .chain(control.map(|control| ("control".to_owned(), control)))
                    .collect(),
            )
        })
    }

    fn holds_every_rule(request: &Value) -> bool {
        let request: MessagesRequest = serde_json::from_value(request.clone()).unwrap();
        layout(&request).is_some_and(|layout| broken(&layout).next().is_none())
    }

    fn blocks_of(content: &Value) -> Value {
        match content {
            Value::String(text) => json!([{"type": "text", "text": text}]),
            other => other.clone(),
        }
    }

    /// `sent`'s blocks without the marks `given`'s blocks lack.
    fn without_added_marks(sent: &Value, given: &Value) -> Value {
        match (sent, given) {
            (Value::Array(sent), Value::Array(given)) => Value::Array(
                sent.iter()
                    .zip(given)
                    .map(|(sent, given)| match (sent, given.get("cache_control")) {
                        (Value::Object(block), None) => Value::Object(
                            block
                                .iter()
                                .filter(|(key, _)| *key != "cache_control")
                                .map(|(key, value)| (key.clone(), value.clone()))
                                .collect(),
                        ),
                        (sent, _) => sent.clone(),
                    })
                    .collect(),
            ),
            (sent, _) => sent.clone(),
        }
    }

    /// The request's blocks as the hook sends them, with every mark it added taken back off.
    fn as_given(sent: &Value, given: &Value) -> (Value, Value) {
        let messages = |request: &Value| -> Vec<Value> {
            request["messages"]
                .as_array()
                .unwrap()
                .iter()
                .map(|message| blocks_of(&message["content"]))
                .collect()
        };
        let system = |request: &Value| request.get("system").map(blocks_of);
        let given_messages = messages(given);
        let sent_messages: Vec<Value> = messages(sent)
            .iter()
            .zip(&given_messages)
            .map(|(sent, given)| without_added_marks(sent, given))
            .collect();
        let sent_system = system(sent)
            .zip(system(given))
            .map(|(sent, given)| without_added_marks(&sent, &given));
        (
            json!({"messages": sent_messages, "system": sent_system, "rest": without_prompt(sent)}),
            json!({"messages": given_messages, "system": system(given), "rest": without_prompt(given)}),
        )
    }

    fn without_prompt(request: &Value) -> Value {
        Value::Object(
            request
                .as_object()
                .unwrap()
                .iter()
                .filter(|(key, _)| !matches!(key.as_str(), "messages" | "system"))
                .map(|(key, value)| (key.clone(), value.clone()))
                .collect(),
        )
    }

    proptest! {
        #[test]
        fn a_request_that_holds_every_rule_still_does_with_the_breakpoints_placed(
            request in request(),
            written in prop::collection::vec(point(), 0..4),
        ) {
            prop_assume!(holds_every_rule(&request));

            prop_assert!(holds_every_rule(&placed(&request, &Value::from(written))));
        }

        #[test]
        fn placing_only_adds_breakpoints_where_the_caller_put_none(
            request in request(),
            written in prop::collection::vec(point(), 0..4),
        ) {
            let (sent, given) = as_given(&placed(&request, &Value::from(written)), &request);

            prop_assert_eq!(sent, given);
        }

        #[test]
        fn placing_twice_places_nothing_more(
            request in request(),
            written in prop::collection::vec(point(), 0..4),
        ) {
            let written = Value::from(written);
            let once = placed(&request, &written);

            prop_assert_eq!(placed(&once, &written), once);
        }
    }
}
