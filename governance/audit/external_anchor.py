"""External Cryptographic Anchoring for ASTRAEA Audit Ledger (prevents silent full-chain rewrite)."""

from __future__ import annotations

import hashlib
import hmac
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from governance.audit.ledger import GENESIS_HASH, AuditLedger


def _fetch_head_and_seq(audit_ledger: AuditLedger, target_seq: int | None = None) -> tuple[int, str]:
    with sqlite3.connect(audit_ledger.db_path) as conn:
        if target_seq is None:
            row = conn.execute(
                "SELECT seq, entry_hash FROM audit_events ORDER BY seq DESC LIMIT 1"
            ).fetchone()
        else:
            row = conn.execute(
                "SELECT seq, entry_hash FROM audit_events WHERE seq = ?",
                (int(target_seq),),
            ).fetchone()
    if row is None:
        return 0, GENESIS_HASH
    return int(row[0]), str(row[1])


def create_external_anchor(
    audit_ledger: AuditLedger,
    anchor_path: Path,
    witness_key: str,
) -> dict[str, Any]:
    """Sign and persist an external cryptographic witness checkpoint of the current audit ledger head."""
    ok, errors = audit_ledger.verify_chain()
    if not ok:
        raise RuntimeError(f"Cannot anchor corrupted audit ledger: {errors}")

    count = audit_ledger.count()
    head_seq, head_hash = _fetch_head_and_seq(audit_ledger)

    payload = {
        "anchored_at_utc": datetime.now(timezone.utc).isoformat(),
        "event_count": count,
        "head_seq": head_seq,
        "head_hash": head_hash,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    witness_mac = hmac.new(witness_key.encode("utf-8"), canonical, hashlib.sha256).hexdigest()
    anchor = {**payload, "witness_mac": witness_mac}
    anchor_path.parent.mkdir(parents=True, exist_ok=True)
    anchor_path.write_text(json.dumps(anchor, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return anchor


def verify_external_anchor(
    audit_ledger: AuditLedger,
    anchor_path: Path,
    witness_key: str,
) -> tuple[bool, list[str]]:
    """Verify internal audit chain AND match against externally signed witness anchor."""
    errors: list[str] = []
    ok, chain_errs = audit_ledger.verify_chain()
    if not ok:
        errors.extend(chain_errs)

    if not anchor_path.exists():
        return False, errors + [f"Missing external anchor file: {anchor_path}"]

    anchor = json.loads(anchor_path.read_text(encoding="utf-8"))
    sig = anchor.get("witness_mac", "")
    body = {k: anchor[k] for k in ("anchored_at_utc", "event_count", "head_seq", "head_hash")}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    expected_mac = hmac.new(witness_key.encode("utf-8"), canonical, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig, expected_mac):
        errors.append("External witness MAC mismatch (anchor file tampered).")

    current_count = audit_ledger.count()
    if current_count < int(anchor["event_count"]):
        errors.append(f"Audit ledger truncated: current count {current_count} < anchored {anchor['event_count']}.")
    elif int(anchor["head_seq"]) > 0:
        found_seq, actual_hash = _fetch_head_and_seq(audit_ledger, target_seq=int(anchor["head_seq"]))
        if found_seq != int(anchor["head_seq"]) or actual_hash != anchor["head_hash"]:
            errors.append(
                f"History rewrite detected at seq={anchor['head_seq']}: expected {anchor['head_hash']}, found {actual_hash}."
            )

    return len(errors) == 0, errors
