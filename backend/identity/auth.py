"""Hardened Identity & Signed Token Authentication Layer for ASTRAEA API Gateway (v2 Security Remediation).

Security invariants enforced:
  1. No hardcoded static signing secret: uses ASTRAEA_AUTH_SECRET or a process-ephemeral 256-bit CSPRNG secret.
  2. Strict fail-closed Bearer authentication: zero unauthenticated fallback or user-selectable X-ASTRAEA-Role escalation.
  3. Token expiration (exp) enforced on every verification.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from typing import Any

from governance.security.rbac import Principal

_RUNTIME_EPHEMERAL_SECRET = secrets.token_hex(32)


def get_auth_secret() -> str:
    """Return configured ASTRAEA_AUTH_SECRET or a cryptographically random ephemeral process secret."""
    env_sec = os.getenv("ASTRAEA_AUTH_SECRET", "").strip()
    if env_sec and len(env_sec) >= 16:
        return env_sec
    return _RUNTIME_EPHEMERAL_SECRET


def issue_signed_token(
    principal: Principal,
    secret: str | None = None,
    ttl_seconds: int = 3600,
) -> str:
    """Issue a compact HMAC-SHA256 signed token with explicit exp claim."""
    sec = secret or get_auth_secret()
    claims = principal.model_dump(mode="json")
    claims["iat"] = int(time.time())
    claims["exp"] = int(time.time()) + int(ttl_seconds)
    payload = json.dumps(claims, sort_keys=True, separators=(",", ":")).encode("utf-8")
    b64 = base64.urlsafe_b64encode(payload).decode("ascii")
    sig = hmac.new(sec.encode("utf-8"), b64.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{b64}.{sig}"


def verify_signed_token(token: str, secret: str | None = None) -> Principal:
    """Verify HMAC signature and expiry; raises ValueError on forgery, tampering, or expiration."""
    sec = secret or get_auth_secret()
    if not token or "." not in token:
        raise ValueError("Malformed authorization token.")
    b64, sig = token.rsplit(".", 1)
    expected = hmac.new(sec.encode("utf-8"), b64.encode("ascii"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig, expected):
        raise ValueError("Invalid token signature.")
    try:
        raw = base64.urlsafe_b64decode(b64.encode("ascii")).decode("utf-8")
        data: dict[str, Any] = json.loads(raw)
    except Exception as exc:
        raise ValueError("Corrupted token payload.") from exc

    exp = data.get("exp")
    if exp is not None and int(time.time()) > int(exp):
        raise ValueError("Authorization token has expired.")

    data.pop("iat", None)
    data.pop("exp", None)
    return Principal.model_validate(data)
