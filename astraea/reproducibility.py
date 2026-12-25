"""Deterministic seeding, canonical config hashing, and environment snapshots."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class ReproducibilityManifest(BaseModel):
    """Complete reproducibility fingerprint attached to every ASTRAEA run."""

    seed: int
    config_hash: str
    git_commit: str | None = None
    git_dirty: bool | None = None
    python_version: str
    platform_info: str
    captured_at_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    package_versions: dict[str, str] = Field(default_factory=dict)


def seed_everything(
    seed: int = 42,
    deterministic_torch: bool = False,
    include_torch: bool | None = None,
) -> int:
    """Seed Python, NumPy, and PyTorch (when loaded or explicitly requested)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)

    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass

    should_seed_torch = (
        include_torch if include_torch is not None else ("torch" in sys.modules or deterministic_torch)
    )
    if should_seed_torch:
        try:
            import torch

            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            if deterministic_torch:
                torch.use_deterministic_algorithms(True, warn_only=True)
        except ImportError:
            pass

    return seed


def canonical_json(obj: Any) -> str:
    """Serialize arbitrary JSON-compatible payloads deterministically."""

    def _default(value: Any) -> Any:
        if isinstance(value, Path):
            return value.as_posix()
        if isinstance(value, datetime):
            return value.astimezone(timezone.utc).isoformat()
        if isinstance(value, BaseModel):
            return value.model_dump(mode="json")
        if isinstance(value, set):
            return sorted(value)
        raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")

    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=_default)


def canonical_config_hash(config: dict[str, Any] | BaseModel) -> str:
    """Compute a deterministic SHA-256 fingerprint of an experiment configuration."""
    payload = config.model_dump(mode="json") if isinstance(config, BaseModel) else config
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def _git_info(repo_root: Path | None = None) -> tuple[str | None, bool | None]:
    cwd = str(repo_root or Path.cwd())
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        commit = None

    try:
        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        dirty: bool | None = bool(status)
    except Exception:
        dirty = None

    return commit, dirty


def _tracked_package_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for mod_name in ("numpy", "scipy", "pandas", "polars", "pydantic", "sklearn", "torch", "networkx"):
        mod = sys.modules.get(mod_name)
        if mod is not None and hasattr(mod, "__version__"):
            versions[mod_name] = str(mod.__version__)
    return versions


def capture_reproducibility_manifest(
    seed: int,
    config: dict[str, Any] | BaseModel,
    repo_root: Path | None = None,
) -> ReproducibilityManifest:
    """Capture a complete ReproducibilityManifest for a benchmark or training run."""
    commit, dirty = _git_info(repo_root)
    return ReproducibilityManifest(
        seed=seed,
        config_hash=canonical_config_hash(config),
        git_commit=commit,
        git_dirty=dirty,
        python_version=platform.python_version(),
        platform_info=platform.platform(),
        package_versions=_tracked_package_versions(),
    )
