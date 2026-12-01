from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Final, Literal, Protocol, TypeAlias

HOSTED_ACCESS_PREFIX: Final = "litellm_hosted_"
_ACCESS_TOKEN: Final = re.compile(r"litellm_hosted_[A-Za-z0-9_-]{43}\Z")

HostedScope: TypeAlias = Literal["models:read", "responses:write"]
HostedOperation: TypeAlias = Literal["identity", "models", "responses"]
HostedRefusalReason: TypeAlias = Literal[
    "invalid_token",
    "invalid_binding",
    "expired",
    "revoked",
    "client_disabled",
    "subject_disabled",
    "team_unavailable",
    "not_a_member",
    "insufficient_scope",
    "route_not_allowed",
    "model_not_allowed",
    "policy_unavailable",
]


@dataclass(frozen=True, slots=True)
class HostedBinding:
    issuer: str
    resource: str
    client_id: str
    subject: str
    user_id: str
    grant_id: str
    grant_version: int
    team_id: str
    payer_id: str


@dataclass(frozen=True, slots=True)
class HostedAccess:
    token_id: str
    binding: HostedBinding
    expires_at: datetime
    scopes: frozenset[HostedScope]


@dataclass(frozen=True, slots=True)
class HostedGrantState:
    """A writer-database read, with model IDs expanded by the existing policy evaluator."""

    access: HostedAccess
    token_hash: str
    binding: HostedBinding
    grant_expires_at: datetime
    client_enabled: bool
    subject_enabled: bool
    team_enabled: bool
    is_member: bool
    revoked: bool
    client_scopes: frozenset[HostedScope]
    consented_scopes: frozenset[HostedScope]
    current_scopes: frozenset[HostedScope]
    model_ids: frozenset[str]


@dataclass(frozen=True, slots=True)
class HostedRefusal:
    reason: HostedRefusalReason


@dataclass(frozen=True, slots=True)
class HostedGrantContext:
    """An admitted reference, never a bearer token or an authorization cache."""

    access: HostedAccess
    operation: HostedOperation
    model_id: str | None


HostedStateResult: TypeAlias = HostedGrantState | HostedRefusal
HostedResult: TypeAlias = HostedGrantContext | HostedRefusal
HostedClock: TypeAlias = Callable[[], datetime]


class HostedStateReader(Protocol):
    async def by_hash(self, token_hash: str) -> HostedStateResult: ...

    async def by_id(self, token_id: str) -> HostedStateResult: ...


def hosted_operation(method: str, path: str) -> HostedOperation | None:
    match method, path:
        case "GET", "/hosted/oauth/identity":
            return "identity"
        case "GET", "/v1/models":
            return "models"
        case "POST", "/v1/responses":
            return "responses"
        case _:
            return None


def hosted_token_hash(token: str) -> str | None:
    if _ACCESS_TOKEN.fullmatch(token) is None:
        return None
    return hashlib.sha256(token.encode("ascii")).hexdigest()


def _aware(value: datetime) -> bool:
    return value.tzinfo is not None and value.utcoffset() is not None


def _valid_binding(binding: HostedBinding, issuer: str, resource: str) -> bool:
    return (
        binding.issuer == issuer
        and binding.resource == resource
        and binding.payer_id == binding.team_id
        and binding.grant_version > 0
        and all(
            (
                binding.issuer,
                binding.resource,
                binding.client_id,
                binding.subject,
                binding.user_id,
                binding.grant_id,
                binding.team_id,
                binding.payer_id,
            )
        )
    )


def _binding_refusal(
    state: HostedGrantState, expected: HostedAccess | None, issuer: str, resource: str
) -> HostedRefusal | None:
    if not state.access.token_id:
        return HostedRefusal("invalid_token")
    if not _valid_binding(state.binding, issuer, resource):
        return HostedRefusal("invalid_binding")
    if state.revoked:
        return HostedRefusal("revoked")
    if state.access.binding != state.binding:
        return HostedRefusal("invalid_binding")
    if expected is not None and state.access != expected:
        return HostedRefusal("invalid_binding")
    if not state.client_enabled:
        return HostedRefusal("client_disabled")
    if not state.subject_enabled:
        return HostedRefusal("subject_disabled")
    if not state.team_enabled:
        return HostedRefusal("team_unavailable")
    if not state.is_member:
        return HostedRefusal("not_a_member")
    return None


def _scope_refusal(state: HostedGrantState, operation: HostedOperation) -> HostedRefusal | None:
    effective: Final = (
        state.access.scopes & state.client_scopes & state.consented_scopes & state.current_scopes
    )
    if not effective:
        return HostedRefusal("insufficient_scope")
    if operation == "models" and "models:read" not in effective:
        return HostedRefusal("insufficient_scope")
    if operation == "responses" and "responses:write" not in effective:
        return HostedRefusal("insufficient_scope")
    return None


def _evaluate(
    state: HostedGrantState,
    *,
    expected: HostedAccess | None,
    issuer: str,
    resource: str,
    operation: HostedOperation,
    model_id: str | None,
    now: datetime,
) -> HostedResult:
    binding_refusal: Final = _binding_refusal(state, expected, issuer, resource)
    if binding_refusal is not None:
        return binding_refusal
    if not all(_aware(value) for value in (now, state.access.expires_at, state.grant_expires_at)):
        return HostedRefusal("policy_unavailable")
    if now >= state.access.expires_at or now >= state.grant_expires_at:
        return HostedRefusal("expired")
    scope_refusal: Final = _scope_refusal(state, operation)
    if scope_refusal is not None:
        return scope_refusal
    if operation == "responses" and (not model_id or model_id not in state.model_ids):
        return HostedRefusal("model_not_allowed")
    return HostedGrantContext(access=state.access, operation=operation, model_id=model_id)


@dataclass(frozen=True, slots=True)
class HostedGrantAuthorizer:
    """Both gates read current state. The reader must never return positive cached policy."""

    issuer: str
    resource: str
    reader: HostedStateReader
    clock: HostedClock

    async def authorize(self, token: str, method: str, path: str, model_id: str | None = None) -> HostedResult:
        token_hash: Final = hosted_token_hash(token)
        if token_hash is None:
            return HostedRefusal("invalid_token")
        operation: Final = hosted_operation(method, path)
        if operation is None:
            return HostedRefusal("route_not_allowed")
        state: Final = await self.reader.by_hash(token_hash)
        if isinstance(state, HostedRefusal):
            return state
        if state.token_hash != token_hash:
            return HostedRefusal("invalid_token")
        return _evaluate(
            state,
            expected=None,
            issuer=self.issuer,
            resource=self.resource,
            operation=operation,
            model_id=model_id,
            now=self.clock(),
        )

    async def release(self, context: HostedGrantContext | None, model_id: str) -> HostedResult:
        if context is None:
            return HostedRefusal("invalid_binding")
        if context.operation != "responses":
            return HostedRefusal("route_not_allowed")
        if model_id != context.model_id:
            return HostedRefusal("model_not_allowed")
        state: Final = await self.reader.by_id(context.access.token_id)
        if isinstance(state, HostedRefusal):
            return state
        return _evaluate(
            state,
            expected=context.access,
            issuer=self.issuer,
            resource=self.resource,
            operation=context.operation,
            model_id=model_id,
            now=self.clock(),
        )
