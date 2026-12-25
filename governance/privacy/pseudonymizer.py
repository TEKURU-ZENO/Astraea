"""Privacy-by-Design Pseudonymization and Data Minimization (DPDP / GDPR / RBI alignment)."""

from __future__ import annotations

import hashlib
import hmac
from typing import Any

PII_FIELDS = {"full_name", "legal_name", "email", "phone", "address", "tax_id", "ssn", "pan", "aadhaar"}


class PrivacyProtector:
    """Deterministic salted HMAC-SHA256 pseudonymizer and field minimizer."""

    def __init__(self, secret_salt: str = "astraea-local-dev-salt-rotate-in-prod") -> None:
        self._key = secret_salt.encode("utf-8")

    def pseudonymize_value(self, raw_value: str) -> str:
        digest = hmac.new(self._key, raw_value.strip().lower().encode("utf-8"), hashlib.sha256).hexdigest()
        return f"psn_{digest[:20]}"

    def minimize_record(self, record: dict[str, Any], allow_pii: bool = False) -> dict[str, Any]:
        """Redact or pseudonymize PII fields unless caller holds explicit RESTRICTED_PII authorization."""
        if allow_pii:
            return dict(record)
        out: dict[str, Any] = {}
        for k, v in record.items():
            if k.lower() in PII_FIELDS and isinstance(v, str):
                out[k] = self.pseudonymize_value(v)
            else:
                out[k] = v
        return out
