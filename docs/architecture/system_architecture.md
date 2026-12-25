# ASTRAEA System Architecture (Seven-Plane Local-First Design)

**Document:** Phase 0 Architecture Blueprint  
**Core Principle:** Build twelve specialized intelligence engines over **seven shared architectural planes**—not twelve disconnected microservices—starting with a **local-first lightweight stack** behind clean swap interfaces so PostgreSQL, ClickHouse, Kafka, and Kubernetes can be adopted in Phase 10 without rewriting scientific code.

---

## 1. Seven Architectural Planes

```mermaid
flowchart TB
    subgraph P7["P7 — Experience Plane"]
        UI["Command Centre & Workspaces"]
        API["FastAPI Gateway & Identity"]
    end

    subgraph P6["P6 — Continuous Governance Plane (Engine 10)"]
        POL["Policy & Permission Gate"]
        REG["Model Registry"]
        AUD["Append-Only Hash-Chained Audit Ledger"]
    end

    subgraph P5["P5 — Decision Plane"]
        ORCH["Research & Inference Orchestrator"]
        UNC["Uncertainty & Abstention Gate (Engine 07)"]
        OPT["Investigation Optimization (Engine 09)"]
    end

    subgraph P4["P4 — Intelligence Plane (Engines 01–08, 12)"]
        E1["E01 Fraud"]
        E2["E02 Crime Graph"]
        E3["E03 Credit Risk"]
        E4["E04 Econometrics"]
        E5["E05 Causal AI"]
        E6["E06 Adversarial AI"]
        E8["E08 Portfolio & Systemic"]
        E12["E12 Simulation Lab"]
    end

    subgraph P3["P3 — Representation Plane"]
        AFFM["E11 ASTRAEA Financial Foundation Model"]
        FS["Point-in-Time Feature Store"]
    end

    subgraph P2["P2 — Financial Knowledge Plane"]
        ER["Entity Resolution"]
        TG["Temporal Heterogeneous Financial Graph"]
    end

    subgraph P1["P1 — Financial Data Plane"]
        ING["Batch & Streaming Ingestion"]
        VAL["Schema Contracts & Data Quality"]
        STOR["Canonical Store & Provenance"]
    end

    P1 --> P2 --> P3 --> P4 --> P5 --> P7
    P6 -. "governs & audits" .-> P1
    P6 -. "governs & audits" .-> P4
    P6 -. "governs & audits" .-> P5
```

---

## 2. Local-First Stack & Production Swap Interfaces

All planes program strictly against typed Python protocols in `astraea/interfaces.py`.

| Capability | Local-First Implementation (Phases 0–9) | Distributed Production Swap (Phase 10+) | Interface Contract |
| :--- | :--- | :--- | :--- |
| Analytical / Tabular Store | Polars + DuckDB / SQLite + Parquet | ClickHouse + PostgreSQL + Object Storage | `DataRepository` |
| Event & Transaction Stream | In-memory / SQLite WAL / file replay | Apache Kafka + Flink / Rust consumer | `EventStream` |
| Temporal Financial Graph | NetworkX + PyTorch Geometric (PyG) | Distributed Graph DB + PyG Temporal | `GraphStore` |
| Experiment & Benchmark Ledger | Local SQLite + JSONL (+ optional MLflow) | Managed MLflow + DVC Remote | `BenchmarkLedger` |
| Audit & Model Registry | Local SQLite + SHA-256 hash chain | Immutable WORM ledger + Postgres | `AuditLedger`, `ModelRegistry` |
| Policy & Governance Gate | In-process `PolicyEngine` | Centralized Policy Service (OPA / FastAPI) | `PolicyEngine` |

---

## 3. Architectural Invariants

1. **Governance Cross-Cuts Every Plane:** Engine 10 (`governance/`) is not an optional post-processing dashboard. Every model registration, promotion, and high-stakes recommendation passes through `PolicyEngine` and appends an immutable record to `AuditLedger`.
2. **No Blind Score Fusion:** The orchestrator synthesizes multi-engine evidence into structured `EngineAssessment` objects (score + epistemic/aleatoric uncertainty + provenance + abstention flag) rather than collapsing heterogeneous risks into an opaque single number.
3. **Strict Point-in-Time Isolation:** Feature computation (P3) and graph neighborhood queries (P2) take an explicit `as_of: datetime` parameter; reading any record with `event_timestamp > as_of` is treated as a contract violation.
4. **Polyglot Discipline:** Phases 0–9 are implemented in Python for research velocity and mathematical clarity. Rust (streaming ingestion) and C++ (numerical Monte Carlo / contagion kernels) are introduced strictly where profiling proves a bottleneck.
