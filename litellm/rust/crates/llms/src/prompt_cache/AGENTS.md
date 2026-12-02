# rules

- This module places the breakpoints LiteLLM adds for a deployment's `cache_control_injection_points`. Each provider rule a placement could break is a `Rule` value, quoted from the docs below, and the planner keeps a candidate only when the prompt with it still holds every rule
- The crate's `tests/fixtures/prompt_cache_rules.json` pins each rule to the prompts the docs accept or refuse. `tests/fixtures/prompt_cache_messages.json` pins placement, and Python's hook reads it too, so a case Python places differently carries `python_sent`
- A caller's breakpoint is never moved or removed, and a prompt with a part that does not parse is sent as written, since its breakpoints there are unknown

# references

- https://developers.openai.com/api/docs/guides/prompt-caching
- https://docs.aws.amazon.com/bedrock/latest/userguide/prompt-caching.html
- https://platform.claude.com/docs/en/build-with-claude/prompt-caching
