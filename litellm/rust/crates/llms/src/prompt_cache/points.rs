//! Reads cache injection settings into provider-accepted breakpoints.

use litellm_llms_types::{
    formats::messages::{CacheControl, CacheTtl},
    recognized::Recognized,
};
use litellm_router_types::{CacheControlInjectionPoint, CacheControlInjectionPoints, Spelled};

use super::layout::lifetime;

const SYSTEM: &str = "system";
const EPHEMERAL: &str = "ephemeral";

/// A breakpoint a deployment asks for: the `cache_control` it writes and the lifetime it gives.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Breakpoint {
    pub(super) control: CacheControl,
    pub(super) ttl: CacheTtl,
}

impl Breakpoint {
    /// `point.get("control") or {"type": "ephemeral"}`, when that is a control the provider takes.
    fn configured(control: Option<&CacheControl>) -> Option<Self> {
        match control.filter(|control| **control != CacheControl::default()) {
            None => Some(Self {
                control: CacheControl {
                    cache_type: Some(Recognized::Known(EPHEMERAL.to_owned())),
                    ..CacheControl::default()
                },
                ttl: CacheTtl::FiveMinutes,
            }),
            Some(control)
                if control
                    .cache_type
                    .as_ref()
                    .and_then(Recognized::as_known)
                    .map(String::as_str)
                    == Some(EPHEMERAL) =>
            {
                Some(Self {
                    ttl: lifetime(control)?,
                    control: control.clone(),
                })
            }
            Some(_) => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(super) enum Target {
    /// One message, counted from the end when negative.
    Index(i64),
    /// Every message of a role.
    Role(String),
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct MessagePoint {
    pub(super) target: Target,
    pub(super) breakpoint: Breakpoint,
}

/// A deployment's `cache_control_injection_points`, read as Python's hook reads them. An entry
/// the hook could only send as a control the provider refuses is left out.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Points {
    pub(super) system: Option<Breakpoint>,
    pub(super) messages: Vec<MessagePoint>,
    tool_config: bool,
}

enum Point {
    System(Breakpoint),
    Message(MessagePoint),
    ToolConfig,
}

impl Point {
    /// A `role: system` point is the system prompt's whatever its index. Otherwise an index
    /// Python's `int` reads wins over the role.
    fn read(point: &CacheControlInjectionPoint) -> Option<Self> {
        let CacheControlInjectionPoint::Message {
            role,
            index,
            control,
        } = point
        else {
            return Some(Self::ToolConfig);
        };
        let breakpoint = Breakpoint::configured(control.as_ref())?;
        if role.as_deref() == Some(SYSTEM) {
            return Some(Self::System(breakpoint));
        }
        let target = index
            .as_ref()
            .and_then(Spelled::lax)
            .map(Target::Index)
            .or_else(|| role.clone().map(Target::Role))?;
        Some(Self::Message(MessagePoint { target, breakpoint }))
    }
}

impl Points {
    pub fn read(setting: Option<&CacheControlInjectionPoints>) -> Self {
        let points: Vec<Point> = setting
            .and_then(Recognized::as_known)
            .into_iter()
            .flatten()
            .filter_map(Recognized::as_known)
            .filter_map(Point::read)
            .collect();
        Self {
            system: points.iter().find_map(|point| match point {
                Point::System(breakpoint) => Some(breakpoint.clone()),
                _ => None,
            }),
            messages: points
                .iter()
                .filter_map(|point| match point {
                    Point::Message(point) => Some(point.clone()),
                    _ => None,
                })
                .collect(),
            tool_config: points
                .iter()
                .any(|point| matches!(point, Point::ToolConfig)),
        }
    }

    /// Whether a point goes on the tools, which only Python places so far.
    pub fn places_on_tools(&self) -> bool {
        self.tool_config
    }

    pub(super) fn is_empty(&self) -> bool {
        self.system.is_none() && self.messages.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use serde_json::{Value, json};

    use super::Points;

    fn read(written: Value) -> Points {
        Points::read(Some(&serde_json::from_value(written).unwrap()))
    }

    #[rstest]
    #[case::an_index_as_text(json!([{"location": "message", "index": "-1"}]), json!([{"location": "message", "index": -1}]))]
    #[case::an_index_python_cannot_read_falls_back_to_the_role(
        json!([{"location": "message", "index": "last", "role": "user"}]),
        json!([{"location": "message", "role": "user"}]),
    )]
    #[case::an_empty_control_is_the_default(
        json!([{"location": "message", "role": "system", "control": {}}]),
        json!([{"location": "message", "role": "system"}]),
    )]
    #[case::the_first_system_point_wins(
        json!([{"location": "message", "role": "system", "control": {"type": "ephemeral", "ttl": "1h"}}, {"location": "message", "role": "system"}]),
        json!([{"location": "message", "role": "system", "control": {"type": "ephemeral", "ttl": "1h"}}]),
    )]
    fn points_read_as_python_reads_them(#[case] written: Value, #[case] same_as: Value) {
        assert_eq!(read(written), read(same_as));
    }

    #[rstest]
    #[case::no_target(json!([{"location": "message"}]))]
    #[case::a_ttl_the_provider_refuses(json!([{"location": "message", "role": "system", "control": {"type": "ephemeral", "ttl": "2h"}}]))]
    #[case::a_type_the_provider_refuses(json!([{"location": "message", "role": "system", "control": {"type": "persistent"}}]))]
    #[case::an_entry_that_is_no_point(json!(["message"]))]
    #[case::a_value_that_is_no_list(json!({"location": "message", "role": "system"}))]
    fn points_the_provider_would_refuse_are_left_out(#[case] written: Value) {
        assert_eq!(read(written), Points::default());
    }

    #[rstest]
    #[case::a_tool_config_point(json!([{"location": "tool_config"}]), true)]
    #[case::message_points(json!([{"location": "message", "role": "system"}]), false)]
    fn a_tool_config_point_is_told_apart(#[case] written: Value, #[case] on_tools: bool) {
        assert_eq!(read(written).places_on_tools(), on_tools);
    }
}
