"""Local-first runtime configuration for ASTRAEA."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


class AstraeaConfig(BaseModel):
    """Typed workspace configuration with local-first defaults and swappable backends."""

    env: Literal["development", "research", "staging", "production"] = "development"
    workspace_root: Path = Field(default_factory=lambda: Path.cwd())
    runtime_dir: Path = Field(default_factory=lambda: Path.cwd() / ".astraea")
    default_seed: int = 42

    storage_backend: Literal["sqlite", "duckdb", "postgres", "clickhouse"] = "sqlite"
    event_bus_backend: Literal["in_memory", "kafka"] = "in_memory"
    tracking_backend: Literal["local", "mlflow"] = "local"

    @property
    def data_dir(self) -> Path:
        return self.runtime_dir / "data"

    @property
    def ledger_dir(self) -> Path:
        return self.runtime_dir / "ledger"

    @property
    def audit_dir(self) -> Path:
        return self.runtime_dir / "audit"

    @property
    def registry_dir(self) -> Path:
        return self.runtime_dir / "registry"

    @property
    def benchmark_db_path(self) -> Path:
        return self.ledger_dir / "benchmark_ledger.sqlite"

    @property
    def audit_db_path(self) -> Path:
        return self.audit_dir / "audit_ledger.sqlite"

    @property
    def model_registry_db_path(self) -> Path:
        return self.registry_dir / "model_registry.sqlite"

    def ensure_directories(self) -> None:
        """Create local runtime directories if they do not exist."""
        for path in (self.data_dir, self.ledger_dir, self.audit_dir, self.registry_dir):
            path.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_env(cls, workspace_root: Path | None = None) -> AstraeaConfig:
        """Build configuration from environment variables with safe local defaults."""
        root = (workspace_root or Path.cwd()).resolve()
        runtime_override = os.getenv("ASTRAEA_RUNTIME_DIR")
        runtime_dir = Path(runtime_override).resolve() if runtime_override else root / ".astraea"
        return cls(
            env=os.getenv("ASTRAEA_ENV", "development"),  # type: ignore[arg-type]
            workspace_root=root,
            runtime_dir=runtime_dir,
            default_seed=int(os.getenv("ASTRAEA_DEFAULT_SEED", "42")),
            storage_backend=os.getenv("ASTRAEA_STORAGE_BACKEND", "sqlite"),  # type: ignore[arg-type]
            event_bus_backend=os.getenv("ASTRAEA_EVENT_BUS", "in_memory"),  # type: ignore[arg-type]
            tracking_backend=os.getenv("ASTRAEA_TRACKING_BACKEND", "local"),  # type: ignore[arg-type]
        )
