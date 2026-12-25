"""Identity & Signed Token Authentication Layer for ASTRAEA API Gateway."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
from typing import Any

from astraea.interfaces import AccessClassification
from governance.security.rbac import Principal, Role

_DEFAULT_SECRET = os.getenv("ASTRAEA_AUTH_SECRET", "astraea-local-hmac-secret-change-in-prod")


def issue_signed_token(principal: Principal, secret: str = _DEFAULT_SECRET) -> str:
    """Issue a compact HMAC-SHA256 signed token carrying user_id, role, tenant, and clearance."""
    payload = json.dumps(principal.model_dump(mode="json"), sort_keys=True, separators=(",", ":")).encode("utf-8")
    b64 = base64.urlsafe_b64encode(payload).decode("ascii")
    sig = hmac.new(secret.encode("utf-8"), b64.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{b64}.{sig}"


def verify_signed_token(token: str, secret: str = _DEFAULT_SECRET) -> Principal:
    """Verify HMAC signature and decode Principal; raises ValueError on forgery or corruption."""
    if "." not in token:
        raise ValueError("Malformed authorization token.")
    b64, sig = token.rsplit(".", 1)
    expected = hmac.new(secret.encode("utf-8"), b64.encode("ascii"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig, expected):
        raise ValueError("Invalid token signature.")
    raw = base64.urlsafe_b64decode(b64.encode("ascii")).decode("utf-8")
    data: dict[str, Any] = json.loads(raw)
    return Principal.model_validate(data)


def default_local_principal(role_header: str | None = None) -> Principal:
    """Resolve local research workbench principal when running in development mode."""
    role = Role(role_header) if role_header in {r.value for r in Role} else Role.RISK_OFFICER
    return Principal(
        user_id="local_researcher",
        role=role,
        tenant_id="default_institution",
        clearance=AccessClassification.CONFIDENTIAL,
    )
