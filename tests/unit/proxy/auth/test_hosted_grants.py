import asyncio
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from typing import Final

import pytest

from litellm.proxy.auth.hosted_grants import (
    HOSTED_ACCESS_PREFIX,
    HostedAccess,
    HostedBinding,
    HostedGrantAuthorizer,
    HostedGrantContext,
    HostedGrantState,
    HostedRefusal,
    HostedRefusalReason,
    HostedScope,
    HostedStateResult,
    hosted_token_hash,
)

NOW: Final = datetime(2026, 1, 1, tzinfo=timezone.utc)
ISSUER: Final = "https://gateway.example.test"
RESOURCE: Final = ISSUER + "/v1"
TOKEN: Final = HOSTED_ACCESS_PREFIX + "a" * 43
MODEL: Final = "opaque-gateway-model"
BINDING: Final = HostedBinding(
    issuer=ISSUER,
    resource=RESOURCE,
    client_id="client-1",
    subject="irreassignable-subject-1",
    user_id="database-user-1",
    grant_id="grant-1",
    grant_version=1,
    team_id="team-1",
    payer_id="team-1",
)
SCOPES: Final[frozenset[HostedScope]] = frozenset({"models:read", "responses:write"})


def _state() -> HostedGrantState:
    token_hash: Final = hosted_token_hash(TOKEN)
    assert token_hash is not None
    return HostedGrantState(
        access=HostedAccess(
            token_id="access-record-1",
            binding=BINDING,
            expires_at=NOW + timedelta(seconds=120),
            scopes=SCOPES,
        ),
        token_hash=token_hash,
        binding=BINDING,
        grant_expires_at=NOW + timedelta(hours=8),
        client_enabled=True,
        subject_enabled=True,
        team_enabled=True,
        is_member=True,
        revoked=False,
        client_scopes=SCOPES,
        consented_scopes=SCOPES,
        current_scopes=SCOPES,
        model_ids=frozenset({MODEL}),
    )


class CurrentPolicy:
    def __init__(self, state: HostedStateResult, *, read_duration: timedelta = timedelta(0)) -> None:
        self.state = state
        self.now = NOW
        self.read_duration = read_duration

    async def by_hash(self, token_hash: str) -> HostedStateResult:
        self.now = self.now + self.read_duration
        if isinstance(self.state, HostedGrantState) and self.state.token_hash != token_hash:
            return HostedRefusal("invalid_token")
        return self.state

    async def by_id(self, token_id: str) -> HostedStateResult:
        self.now = self.now + self.read_duration
        if isinstance(self.state, HostedGrantState) and self.state.access.token_id != token_id:
            return HostedRefusal("invalid_token")
        return self.state

    def clock(self) -> datetime:
        return self.now

    def authorizer(self) -> HostedGrantAuthorizer:
        return HostedGrantAuthorizer(ISSUER, RESOURCE, self, self.clock)


@pytest.mark.asyncio
async def test_admission_and_release_preserve_identity_team_and_payer_without_bearer() -> None:
    state: Final = _state()
    authorizer: Final = CurrentPolicy(state).authorizer()
    context: Final = await authorizer.authorize(TOKEN, "POST", "/v1/responses", MODEL)
    assert context == HostedGrantContext(state.access, "responses", MODEL)
    assert isinstance(context, HostedGrantContext)
    assert await authorizer.release(context, MODEL) == context
    assert TOKEN not in repr(context)
    assert state.token_hash not in repr(context)


@pytest.mark.parametrize(
    ("method", "path"),
    (
        ("POST", "/key/generate"),
        ("GET", "/user/info"),
        ("GET", "/v1/responses/other-users-response"),
        ("POST", "/mcp"),
        ("POST", "/v1/chat/completions"),
        ("POST", "/responses"),
        ("GET", "/models"),
        ("POST", "/v1/responses/"),
        ("DELETE", "/v1/models"),
    ),
)
@pytest.mark.asyncio
async def test_hosted_credentials_do_not_authorize_other_routes(method: str, path: str) -> None:
    authorizer: Final = CurrentPolicy(_state()).authorizer()
    assert await authorizer.authorize(TOKEN, method, path, MODEL) == HostedRefusal("route_not_allowed")


@pytest.mark.parametrize(
    "token",
    ("sk-personal-key", "litellm_login_native", HOSTED_ACCESS_PREFIX, TOKEN + "x", TOKEN[:-1] + "\n"),
)
@pytest.mark.asyncio
async def test_other_credential_formats_cannot_enter_hosted_authorization(token: str) -> None:
    authorizer: Final = CurrentPolicy(_state()).authorizer()
    assert await authorizer.authorize(token, "GET", "/v1/models") == HostedRefusal("invalid_token")


@pytest.mark.parametrize("field", ("client_scopes", "consented_scopes", "current_scopes"))
@pytest.mark.asyncio
async def test_empty_scope_intersection_denies_identity_and_inference(field: str) -> None:
    state: Final = replace(_state(), **{field: frozenset()})
    authorizer: Final = CurrentPolicy(state).authorizer()
    assert await authorizer.authorize(TOKEN, "GET", "/hosted/oauth/identity") == HostedRefusal("insufficient_scope")
    assert await authorizer.authorize(TOKEN, "POST", "/v1/responses", MODEL) == HostedRefusal("insufficient_scope")


@pytest.mark.parametrize(
    ("state", "reason"),
    (
        (replace(_state(), revoked=True), "revoked"),
        (replace(_state(), client_enabled=False), "client_disabled"),
        (replace(_state(), subject_enabled=False), "subject_disabled"),
        (replace(_state(), team_enabled=False), "team_unavailable"),
        (replace(_state(), is_member=False), "not_a_member"),
        (replace(_state(), model_ids=frozenset()), "model_not_allowed"),
        (replace(_state(), current_scopes=frozenset({"models:read"})), "insufficient_scope"),
        (HostedRefusal("policy_unavailable"), "policy_unavailable"),
    ),
)
@pytest.mark.asyncio
async def test_policy_changes_between_admission_and_release_deny(
    state: HostedStateResult, reason: HostedRefusalReason
) -> None:
    policy: Final = CurrentPolicy(_state())
    authorizer: Final = policy.authorizer()
    context: Final = await authorizer.authorize(TOKEN, "POST", "/v1/responses", MODEL)
    assert isinstance(context, HostedGrantContext)
    policy.state = state
    assert await authorizer.release(context, MODEL) == HostedRefusal(reason)


@pytest.mark.parametrize(
    "binding",
    (
        replace(BINDING, issuer="https://different.example.test"),
        replace(BINDING, resource=RESOURCE + "/mcp"),
        replace(BINDING, grant_id="different-grant"),
        replace(BINDING, grant_version=2),
        replace(BINDING, client_id="different-client"),
        replace(BINDING, subject="different-subject"),
        replace(BINDING, user_id="different-user"),
        replace(BINDING, team_id="different-team"),
        replace(BINDING, payer_id="different-payer"),
        replace(BINDING, team_id=""),
    ),
)
@pytest.mark.asyncio
async def test_changed_binding_cannot_retarget_admitted_work(binding: HostedBinding) -> None:
    policy: Final = CurrentPolicy(_state())
    authorizer: Final = policy.authorizer()
    context: Final = await authorizer.authorize(TOKEN, "POST", "/v1/responses", MODEL)
    assert isinstance(context, HostedGrantContext)
    policy.state = replace(_state(), binding=binding)
    assert await authorizer.release(context, MODEL) == HostedRefusal("invalid_binding")


@pytest.mark.asyncio
async def test_newly_authorized_model_is_usable_without_recreating_authorizer() -> None:
    policy: Final = CurrentPolicy(replace(_state(), model_ids=frozenset()))
    authorizer: Final = policy.authorizer()
    assert await authorizer.authorize(TOKEN, "POST", "/v1/responses", MODEL) == HostedRefusal("model_not_allowed")
    policy.state = _state()
    context: Final = await authorizer.authorize(TOKEN, "POST", "/v1/responses", MODEL)
    assert isinstance(context, HostedGrantContext)
    assert await authorizer.release(context, MODEL) == context


@pytest.mark.asyncio
async def test_release_checks_expiry_after_policy_lookup() -> None:
    policy: Final = CurrentPolicy(_state())
    authorizer: Final = policy.authorizer()
    context: Final = await authorizer.authorize(TOKEN, "POST", "/v1/responses", MODEL)
    assert isinstance(context, HostedGrantContext)
    policy.now = NOW + timedelta(seconds=120)
    assert await authorizer.release(context, MODEL) == HostedRefusal("expired")


@pytest.mark.asyncio
async def test_release_rejects_missing_context_and_model_substitution() -> None:
    state: Final = replace(_state(), model_ids=frozenset({MODEL, "another-allowed-model"}))
    authorizer: Final = CurrentPolicy(state).authorizer()
    context: Final = await authorizer.authorize(TOKEN, "POST", "/v1/responses", MODEL)
    assert isinstance(context, HostedGrantContext)
    assert await authorizer.release(None, MODEL) == HostedRefusal("invalid_binding")
    assert await authorizer.release(context, "unadmitted-model") == HostedRefusal("model_not_allowed")
    assert await authorizer.release(context, "another-allowed-model") == HostedRefusal("model_not_allowed")


@pytest.mark.asyncio
async def test_discovery_authorization_cannot_release_inference() -> None:
    authorizer: Final = CurrentPolicy(_state()).authorizer()
    context: Final = await authorizer.authorize(TOKEN, "GET", "/v1/models")
    assert isinstance(context, HostedGrantContext)
    assert await authorizer.release(context, MODEL) == HostedRefusal("route_not_allowed")


@pytest.mark.asyncio
async def test_warmed_authorizers_cannot_keep_a_revoked_grant() -> None:
    policy: Final = CurrentPolicy(_state())
    first: Final = policy.authorizer()
    second: Final = policy.authorizer()
    contexts: Final = await asyncio.gather(
        first.authorize(TOKEN, "POST", "/v1/responses", MODEL),
        second.authorize(TOKEN, "POST", "/v1/responses", MODEL),
    )
    left, right = contexts
    assert isinstance(left, HostedGrantContext)
    assert isinstance(right, HostedGrantContext)
    policy.state = replace(_state(), revoked=True)
    assert await asyncio.gather(first.release(left, MODEL), second.release(right, MODEL)) == [
        HostedRefusal("revoked"),
        HostedRefusal("revoked"),
    ]


@pytest.mark.parametrize(
    "state",
    (
        replace(_state(), grant_expires_at=NOW),
        replace(_state(), access=replace(_state().access, expires_at=NOW)),
    ),
)
@pytest.mark.asyncio
async def test_access_cannot_outlive_either_credential_or_grant(state: HostedGrantState) -> None:
    authorizer: Final = CurrentPolicy(state).authorizer()
    assert await authorizer.authorize(TOKEN, "GET", "/hosted/oauth/identity") == HostedRefusal("expired")


@pytest.mark.asyncio
async def test_empty_credential_scope_cannot_inherit_broader_current_scopes() -> None:
    state: Final = replace(_state(), access=replace(_state().access, scopes=frozenset()))
    authorizer: Final = CurrentPolicy(state).authorizer()
    assert await authorizer.authorize(TOKEN, "GET", "/v1/models") == HostedRefusal("insufficient_scope")


@pytest.mark.asyncio
async def test_expiry_is_read_after_a_slow_policy_lookup() -> None:
    policy: Final = CurrentPolicy(_state(), read_duration=timedelta(seconds=121))
    authorizer: Final = policy.authorizer()
    assert await authorizer.authorize(TOKEN, "POST", "/v1/responses", MODEL) == HostedRefusal("expired")


@pytest.mark.asyncio
async def test_reissued_token_record_cannot_replace_an_admitted_binding() -> None:
    policy: Final = CurrentPolicy(_state())
    authorizer: Final = policy.authorizer()
    context: Final = await authorizer.authorize(TOKEN, "POST", "/v1/responses", MODEL)
    assert isinstance(context, HostedGrantContext)
    other_binding: Final = replace(BINDING, grant_id="other-grant")
    policy.state = replace(_state(), binding=other_binding, access=replace(_state().access, binding=other_binding))
    assert await authorizer.release(context, MODEL) == HostedRefusal("invalid_binding")
