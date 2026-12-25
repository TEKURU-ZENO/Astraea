"""Prometheus-compatible observability metrics collector (Phase 10 / Monitoring)."""

from __future__ import annotations

import time
from collections import defaultdict


class MetricsRegistry:
    """Lightweight in-process Prometheus exposition registry."""

    def __init__(self) -> None:
        self.request_counts: dict[str, int] = defaultdict(int)
        self.error_counts: dict[str, int] = defaultdict(int)
        self.latency_sum_ms: dict[str, float] = defaultdict(float)
        self.started_at = time.time()

    def observe(self, endpoint: str, latency_ms: float, is_error: bool = False) -> None:
        self.request_counts[endpoint] += 1
        self.latency_sum_ms[endpoint] += latency_ms
        if is_error:
            self.error_counts[endpoint] += 1

    def render_prometheus(self, benchmark_runs: int, audit_events: int, audit_ok: bool) -> str:
        lines = [
            "# HELP astraea_uptime_seconds Process uptime in seconds",
            "# TYPE astraea_uptime_seconds gauge",
            f"astraea_uptime_seconds {time.time() - self.started_at:.2f}",
            "# HELP astraea_benchmark_runs_total Total scientific benchmark runs recorded",
            "# TYPE astraea_benchmark_runs_total gauge",
            f"astraea_benchmark_runs_total {benchmark_runs}",
            "# HELP astraea_audit_events_total Total append-only audit ledger events",
            "# TYPE astraea_audit_events_total gauge",
            f"astraea_audit_events_total {audit_events}",
            "# HELP astraea_audit_chain_intact Cryptographic audit chain validity (1=OK, 0=TAMPERED)",
            "# TYPE astraea_audit_chain_intact gauge",
            f"astraea_audit_chain_intact {1 if audit_ok else 0}",
        ]
        for ep, cnt in sorted(self.request_counts.items()):
            safe_ep = ep.replace('"', "")
            lines.append(f'astraea_http_requests_total{{endpoint="{safe_ep}"}} {cnt}')
            lines.append(f'astraea_http_latency_ms_sum{{endpoint="{safe_ep}"}} {self.latency_sum_ms[ep]:.2f}')
        return "\n".join(lines) + "\n"
