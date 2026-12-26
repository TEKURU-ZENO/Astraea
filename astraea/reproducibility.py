"""Deterministic seeding, canonical config hashing, and clean-tree reproducibility manifests."""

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


class DirtyRepositoryError(RuntimeError):
    """Raised when a confirmatory benchmark run is attempted on a dirty Git working tree."""


class ReproducibilityManifest(BaseModel):
    """Complete ASBP-2 reproducibility fingerprint attached to every ASTRAEA run."""

    seed: int
    config_hash: str
    git_commit: str | None = None
    git_tree_sha: str | None = None
    git_dirty: bool | None = None
    lockfile_hash: str | None = None
    container_digest: str | None = None
    dataset_content_hash: str | None = None
    python_version: str
    platform_info: str
    hardware_info: dict[str, Any] = Field(default_factory=dict)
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


def sha256_path(path: Path) -> str | None:
    """Compute deterministic SHA-256 digest of a file or directory tree."""
    if not path.exists():
        return None
    h = hashlib.sha256()
    if path.is_file():
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    for child in sorted(p for p in path.rglob("*") if p.is_file()):
        h.update(child.relative_to(path).as_posix().encode("utf-8"))
        with child.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
    return h.hexdigest()


def _git_info(repo_root: Path | None = None) -> tuple[str | None, str | None, bool | None]:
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
        tree_sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD^{tree}"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        tree_sha = None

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

    return commit, tree_sha, dirty


def _tracked_package_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for mod_name in (
        "numpy",
        "scipy",
        "pandas",
        "polars",
        "pydantic",
        "sklearn",
        "xgboost",
        "torch",
        "torch_geometric",
        "networkx",
        "statsmodels",
    ):
        mod = sys.modules.get(mod_name)
        if mod is not None and hasattr(mod, "__version__"):
            versions[mod_name] = str(mod.__version__)
    return versions


def _hardware_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "cpu_count": os.cpu_count() or 1,
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "cuda_available": False,
    }
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        try:
            cuda_ok = bool(torch_mod.cuda.is_available())
            info["cuda_available"] = cuda_ok
            if cuda_ok:
                info["cuda_device"] = str(torch_mod.cuda.get_device_name(0))
        except Exception:
            pass
    return info


def capture_reproducibility_manifest(
    seed: int,
    config: dict[str, Any] | BaseModel,
    repo_root: Path | None = None,
    require_clean_git: bool = False,
    dataset_path: Path | None = None,
    dataset_content_hash: str | None = None,
) -> ReproducibilityManifest:
    """Capture a complete ASBP-2 ReproducibilityManifest; optionally enforce clean Git tree."""
    root = Path(repo_root) if repo_root else Path.cwd()
    commit, tree_sha, dirty = _git_info(root)
    if require_clean_git and dirty is not False:
        raise DirtyRepositoryError(
            "ASBP-2 confirmatory benchmark refused: Git working tree is dirty or unavailable. "
            "Commit or stash all changes before running confirmatory benchmarks."
        )

    lock_hash = sha256_path(root / "requirements.lock")
    dockerfile_hash = sha256_path(root / "infrastructure" / "deployment" / "Dockerfile")
    ds_hash = dataset_content_hash or (sha256_path(dataset_path) if dataset_path else None)

    return ReproducibilityManifest(
        seed=seed,
        config_hash=canonical_config_hash(config),
        git_commit=commit,
        git_tree_sha=tree_sha,
        git_dirty=dirty,
        lockfile_hash=lock_hash,
        container_digest=dockerfile_hash,
        dataset_content_hash=ds_hash,
        python_version=platform.python_version(),
        platform_info=platform.platform(),
        hardware_info=_hardware_info(),
        package_versions=_tracked_package_versions(),
    )
