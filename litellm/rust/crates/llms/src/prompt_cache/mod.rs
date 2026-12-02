//! The prompt cache breakpoints LiteLLM adds to a call. A deployment's points are candidates in
//! the order the planner prefers them, the provider's rules are data, and a candidate is placed
//! only when the prompt with it still holds every rule.

mod layout;
mod messages;
mod plan;
mod points;
mod rules;

pub use messages::place_messages;
pub use points::Points;
