"""Deterministic multi-scale synthetic financial world generator (`astraea_synth_v1`).

Generates coupled Micro (transactions, accounts, borrowers), Meso (coordinated fraud rings,
money-laundering cycles, shared-device networks, counterparty links), and Macro (economic
regimes & downturn shocks) canonical records with known ground truth and zero label leakage.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import numpy as np

from astraea.interfaces import AccessClassification, ProvenanceMetadata
from data.contracts.entities import (
    Account,
    Counterparty,
    Customer,
    EconomicIndicator,
    FinancialEntity,
    FinancialInstitution,
    Loan,
    Merchant,
    Repayment,
    Transaction,
)


def _sha_short(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


@dataclass
class SyntheticFinancialWorld:
    """Complete generated multi-scale dataset with explicit ground truth."""

    dataset_id: str
    seed: int
    institutions: list[FinancialInstitution]
    entities: list[FinancialEntity]
    customers: list[Customer]
    merchants: list[Merchant]
    accounts: list[Account]
    counterparties: list[Counterparty]
    transactions: list[Transaction]
    loans: list[Loan]
    repayments: list[Repayment]
    economic_indicators: list[EconomicIndicator]
    fraud_ring_members: dict[str, list[str]]
    ground_truth_illicit_entities: set[str]


def generate_synthetic_financial_world(
    seed: int = 42,
    n_customers: int = 160,
    n_merchants: int = 25,
    n_days: int = 45,
    n_fraud_rings: int = 5,
    ring_size: int = 4,
) -> SyntheticFinancialWorld:
    """Deterministically generate `astraea_synth_v1` with realistic benign & illicit dynamics."""
    rng = np.random.default_rng(seed)
    base_time = datetime(2025, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    lineage_id = f"lin_synth_v1_seed{seed}"

    def _prov(rec_id: str, ts: datetime) -> ProvenanceMetadata:
        return ProvenanceMetadata(
            record_id=rec_id,
            event_timestamp=ts,
            ingestion_timestamp=ts + timedelta(seconds=5),
            source_system="astraea_synth_v1",
            schema_version="1.0.0",
            confidence=1.0,
            lineage_id=lineage_id,
            access_classification=AccessClassification.SYNTHETIC,
        )

    # 1. Institutions
    institutions: list[FinancialInstitution] = []
    entities: list[FinancialEntity] = []
    for i in range(3):
        ent_id = f"ent_inst_{i:02d}"
        inst_id = f"inst_{i:02d}"
        entities.append(
            FinancialEntity(
                entity_id=ent_id,
                entity_type="institution",
                legal_name=f"Astraea Bank {i + 1}",
                country="US",
                sector="banking",
                provenance=_prov(f"rec_{ent_id}", base_time),
            )
        )
        institutions.append(
            FinancialInstitution(
                institution_id=inst_id,
                entity_id=ent_id,
                name=f"Astraea Bank {i + 1}",
                institution_type="bank",
                jurisdiction="US",
                tier1_capital=float(rng.uniform(2e8, 9e8)),
                total_assets=float(rng.uniform(3e9, 12e9)),
                provenance=_prov(f"rec_{inst_id}", base_time),
            )
        )

    # 2. Merchants & Merchant Accounts
    merchants: list[Merchant] = []
    accounts: list[Account] = []
    merchant_account_ids: list[str] = []
    merchant_entity_map: dict[str, str] = {}
    categories = ["retail", "grocery", "electronics", "travel", "saas", "crypto_exchange"]
    for i in range(n_merchants):
        ent_id = f"ent_merch_{i:03d}"
        m_id = f"merch_{i:03d}"
        acct_id = f"acct_m_{i:03d}"
        cat = categories[i % len(categories)]
        entities.append(
            FinancialEntity(
                entity_id=ent_id,
                entity_type="merchant",
                legal_name=f"Merchant {cat.title()} {i}",
                country="US" if i % 5 != 0 else "GB",
                sector=cat,
                provenance=_prov(f"rec_{ent_id}", base_time),
            )
        )
        merchants.append(
            Merchant(
                merchant_id=m_id,
                entity_id=ent_id,
                mcc_code=f"{5000 + i * 17}",
                category=cat,
                country="US" if i % 5 != 0 else "GB",
                registered_at=base_time - timedelta(days=365),
                provenance=_prov(f"rec_{m_id}", base_time),
            )
        )
        accounts.append(
            Account(
                account_id=acct_id,
                entity_id=ent_id,
                institution_id=institutions[i % len(institutions)].institution_id,
                account_type="merchant",
                opened_at=base_time - timedelta(days=360),
                balance=float(rng.uniform(50_000, 300_000)),
                provenance=_prov(f"rec_{acct_id}", base_time),
            )
        )
        merchant_account_ids.append(acct_id)
        merchant_entity_map[acct_id] = ent_id

    # 3. Customers & Accounts (with designated coordinated fraud rings)
    customers: list[Customer] = []
    cust_account_ids: list[str] = []
    acct_to_entity: dict[str, str] = dict(merchant_entity_map)
    acct_to_devices: dict[str, list[str]] = {}
    acct_to_ip: dict[str, str] = {}
    acct_typical_amt: dict[str, float] = {}

    fraud_ring_members: dict[str, list[str]] = {}
    ground_truth_illicit_entities: set[str] = set()
    ring_acct_to_ring: dict[str, str] = {}

    for i in range(n_customers):
        ent_id = f"ent_cust_{i:04d}"
        c_id = f"cust_{i:04d}"
        acct_id = f"acct_c_{i:04d}"
        dev_id = f"dev_{i:04d}"
        ip_h = _sha_short(f"ip_{i:04d}")
        income = float(np.exp(rng.normal(8.4, 0.55)))  # ~2500-15000/month
        seg = "sme" if i % 6 == 0 else "retail"

        entities.append(
            FinancialEntity(
                entity_id=ent_id,
                entity_type="business" if seg == "sme" else "individual",
                legal_name=f"Entity {i:04d}",
                country="US",
                sector="retail_consumer" if seg == "retail" else "manufacturing",
                provenance=_prov(f"rec_{ent_id}", base_time),
            )
        )
        customers.append(
            Customer(
                customer_id=c_id,
                entity_id=ent_id,
                full_name=f"Customer {i:04d}",
                segment=seg,
                email_hash=_sha_short(f"user{i}@example.com"),
                phone_hash=_sha_short(f"+1555{i:06d}"),
                address_hash=_sha_short(f"addr_{i // 2 if i < 10 else i}"),
                device_ids=[dev_id],
                monthly_income=income,
                provenance=_prov(f"rec_{c_id}", base_time),
            )
        )
        accounts.append(
            Account(
                account_id=acct_id,
                entity_id=ent_id,
                customer_id=c_id,
                institution_id=institutions[i % len(institutions)].institution_id,
                account_type="corporate" if seg == "sme" else "checking",
                opened_at=base_time - timedelta(days=int(rng.integers(30, 900))),
                balance=float(rng.uniform(1_500, 40_000)),
                provenance=_prov(f"rec_{acct_id}", base_time),
            )
        )
        cust_account_ids.append(acct_id)
        acct_to_entity[acct_id] = ent_id
        acct_to_devices[acct_id] = [dev_id]
        acct_to_ip[acct_id] = ip_h
        acct_typical_amt[acct_id] = float(np.clip(income * rng.uniform(0.02, 0.08), 25.0, 900.0))

    # Assign fraud rings from the tail of customer accounts (so rings span normal + illicit actors)
    counterparties: list[Counterparty] = []
    cp_counter = 0
    cursor = n_customers - 1
    for r in range(n_fraud_rings):
        ring_id = f"ring_{r:02d}"
        shared_ring_dev = f"dev_ring_{r:02d}"
        shared_ring_ip = _sha_short(f"ip_ring_{r:02d}")
        members: list[str] = []
        for _ in range(ring_size):
            if cursor < 0:
                break
            acct_id = cust_account_ids[cursor]
            ent_id = acct_to_entity[acct_id]
            members.append(acct_id)
            ring_acct_to_ring[acct_id] = ring_id
            ground_truth_illicit_entities.add(ent_id)
            # Ring members share a covert device and/or IP
            acct_to_devices[acct_id].append(shared_ring_dev)
            customers[cursor].device_ids.append(shared_ring_dev)
            acct_to_ip[acct_id] = shared_ring_ip
            cursor -= 1
        fraud_ring_members[ring_id] = members
        # Record shared-device counterparty links between ring members
        for idx_a in range(len(members)):
            for idx_b in range(idx_a + 1, len(members)):
                cp_counter += 1
                counterparties.append(
                    Counterparty(
                        counterparty_id=f"cp_{cp_counter:05d}",
                        source_entity_id=acct_to_entity[members[idx_a]],
                        target_entity_id=acct_to_entity[members[idx_b]],
                        relationship_type="shared_device",
                        exposure_amount=0.0,
                        shared_attribute=shared_ring_dev,
                        provenance=_prov(f"rec_cp_{cp_counter:05d}", base_time),
                    )
                )

    # Also create legitimate supplier / common-counterparty business links
    for i in range(0, min(40, n_customers - n_fraud_rings * ring_size), 2):
        cp_counter += 1
        counterparties.append(
            Counterparty(
                counterparty_id=f"cp_{cp_counter:05d}",
                source_entity_id=acct_to_entity[cust_account_ids[i]],
                target_entity_id=acct_to_entity[cust_account_ids[i + 1]],
                relationship_type="supplier",
                exposure_amount=float(rng.uniform(5_000, 60_000)),
                provenance=_prov(f"rec_cp_{cp_counter:05d}", base_time),
            )
        )

    # 4. Macroeconomic series (with a stress downturn starting in final third of timeline)
    economic_indicators: list[EconomicIndicator] = []
    macro_stress_by_day: dict[int, float] = {}
    for d in range(n_days):
        day_ts = base_time + timedelta(days=d)
        stress = 0.0 if d < int(n_days * 0.65) else float(min(1.0, (d - int(n_days * 0.65)) / 10.0))
        macro_stress_by_day[d] = stress
        rate_val = 4.25 + 1.75 * stress + float(rng.normal(0, 0.05))
        unemp_val = 3.9 + 2.1 * stress + float(rng.normal(0, 0.08))
        for code, val in (("FEDFUNDS", rate_val), ("UNRATE", unemp_val)):
            ind_id = f"ind_{code}_{d:03d}"
            economic_indicators.append(
                EconomicIndicator(
                    indicator_id=ind_id,
                    series_code=code,
                    jurisdiction="US",
                    value=val,
                    period_start=day_ts,
                    period_end=day_ts + timedelta(days=1),
                    release_timestamp=day_ts + timedelta(hours=1),
                    provenance=_prov(f"rec_{ind_id}", day_ts),
                )
            )

    # 5. Transactions (Benign + Coordinated Fraud Rings + ATO + Structuring)
    transactions: list[Transaction] = []
    tx_counter = 0

    def _add_tx(
        src_acct: str,
        dst_acct: str,
        ts: datetime,
        amount: float,
        channel: str,
        device_id: str,
        ip_hash: str,
        geo: str,
        is_fraud: int,
        category: str | None,
        merchant_id: str | None = None,
    ) -> None:
        nonlocal tx_counter
        tx_counter += 1
        tx_id = f"tx_{tx_counter:07d}"
        transactions.append(
            Transaction(
                transaction_id=tx_id,
                source_account_id=src_acct,
                target_account_id=dst_acct,
                source_entity_id=acct_to_entity[src_acct],
                target_entity_id=acct_to_entity[dst_acct],
                merchant_id=merchant_id,
                amount=round(float(max(1.0, amount)), 2),
                currency="USD",
                channel=channel,  # type: ignore[arg-type]
                device_id=device_id,
                ip_hash=ip_hash,
                geo_country=geo,
                is_fraud_label=is_fraud,
                fraud_category=category,
                provenance=_prov(f"rec_{tx_id}", ts),
            )
        )

    # 5a. Benign day-to-day transactions (customers -> merchants and P2P)
    for d in range(n_days):
        day_start = base_time + timedelta(days=d)
        for acct_id in cust_account_ids:
            # 1-2 normal transactions per day per account on average
            n_tx = int(rng.poisson(0.95))
            base_amt = acct_typical_amt[acct_id]
            home_dev = acct_to_devices[acct_id][0]
            home_ip = acct_to_ip[acct_id]
            for _ in range(n_tx):
                hour = int(np.clip(rng.normal(14.0, 4.2), 6, 23))
                minute = int(rng.integers(0, 60))
                sec = int(rng.integers(0, 60))
                ts = day_start + timedelta(hours=hour, minutes=minute, seconds=sec)
                amt = float(base_amt * np.exp(rng.normal(0.0, 0.55)))
                if rng.random() < 0.78:
                    m_idx = int(rng.integers(0, n_merchants))
                    dst = merchant_account_ids[m_idx]
                    m_id = merchants[m_idx].merchant_id
                    chan = "card"
                else:
                    dst = cust_account_ids[int(rng.integers(0, n_customers))]
                    if dst == acct_id:
                        dst = merchant_account_ids[0]
                    m_id = None
                    chan = "ach"
                _add_tx(
                    src_acct=acct_id,
                    dst_acct=dst,
                    ts=ts,
                    amount=amt,
                    channel=chan,
                    device_id=home_dev,
                    ip_hash=home_ip,
                    geo="US",
                    is_fraud=0,
                    category=None,
                    merchant_id=m_id,
                )

    # 5b. Coordinated Ring Cycles & Layering Chains spread across the full timeline
    for r_idx, (ring_id, members) in enumerate(fraud_ring_members.items()):
        if len(members) < 3:
            continue
        shared_dev = f"dev_ring_{r_idx:02d}"
        shared_ip = _sha_short(f"ip_ring_{r_idx:02d}")
        # Execute multiple coordinated cycles/layering waves across early, mid, and OOT windows
        wave_days = list(range(3 + r_idx, n_days - 1, 6))
        for wd in wave_days:
            start_ts = base_time + timedelta(
                days=wd, hours=int(rng.integers(0, 5)), minutes=int(rng.integers(0, 50))
            )
            amt = float(rng.uniform(4_800.0, 9_600.0))
            # Circular round-tripping: m0 -> m1 -> m2 -> ... -> m0 with slight fee erosion
            cur_ts = start_ts
            cur_amt = amt
            for k in range(len(members)):
                src = members[k]
                dst = members[(k + 1) % len(members)]
                _add_tx(
                    src_acct=src,
                    dst_acct=dst,
                    ts=cur_ts,
                    amount=cur_amt,
                    channel="wire",
                    device_id=shared_dev,
                    ip_hash=shared_ip,
                    geo="KY" if k % 2 == 1 else "US",
                    is_fraud=1,
                    category="money_laundering_cycle",
                )
                cur_ts += timedelta(minutes=int(rng.integers(8, 35)))
                cur_amt *= float(rng.uniform(0.95, 0.99))

            # Structuring / smurfing burst just below $10,000 reporting threshold
            if wd % 2 == 0:
                smurf_src = members[0]
                smurf_dst = members[-1]
                st_ts = start_ts + timedelta(hours=3)
                for split_i in range(3):
                    _add_tx(
                        src_acct=smurf_src,
                        dst_acct=smurf_dst,
                        ts=st_ts + timedelta(minutes=12 * split_i),
                        amount=float(rng.uniform(9_100.0, 9_850.0)),
                        channel="wire",
                        device_id=shared_dev,
                        ip_hash=shared_ip,
                        geo="US",
                        is_fraud=1,
                        category="structuring",
                    )

    # 5c. Account Takeover (ATO) spikes on otherwise legitimate accounts
    benign_pool = [a for a in cust_account_ids if a not in ring_acct_to_ring]
    ato_targets = benign_pool[: max(8, n_customers // 12)]
    for idx, acct_id in enumerate(ato_targets):
        attack_day = int(5 + (idx * (n_days - 8)) // max(1, len(ato_targets)))
        attack_ts = base_time + timedelta(days=attack_day, hours=int(rng.integers(1, 5)))
        rogue_dev = f"dev_ato_{idx:03d}"
        rogue_ip = _sha_short(f"ip_ato_{idx:03d}")
        for burst in range(3):
            dst = merchant_account_ids[(idx + burst) % n_merchants]
            _add_tx(
                src_acct=acct_id,
                dst_acct=dst,
                ts=attack_ts + timedelta(minutes=4 * burst),
                amount=float(acct_typical_amt[acct_id] * rng.uniform(8.5, 16.0)),
                channel="card",
                device_id=rogue_dev,
                ip_hash=rogue_ip,
                geo="NG" if burst == 0 else "RU",
                is_fraud=1,
                category="account_takeover",
                merchant_id=merchants[(idx + burst) % n_merchants].merchant_id,
            )

    # Sort all transactions strictly chronologically
    transactions.sort(key=lambda t: t.provenance.event_timestamp)

    # 6. Coupled Credit Portfolio (Loans & Repayments)
    loans: list[Loan] = []
    repayments: list[Repayment] = []
    for idx in range(0, n_customers, 2):
        acct_id = cust_account_ids[idx]
        ent_id = acct_to_entity[acct_id]
        loan_id = f"loan_{idx:04d}"
        principal = float(rng.uniform(8_000, 95_000))
        income = customers[idx].monthly_income
        dti = principal / max(1.0, income * 12.0)
        is_illicit = ent_id in ground_truth_illicit_entities
        # Default probability coupled to DTI, macro stress, and illicit risk
        logit = -3.1 + 1.4 * dti + 0.8 * macro_stress_by_day[n_days - 1] + (1.2 if is_illicit else 0.0)
        p_def = float(1.0 / (1.0 + np.exp(-logit)))
        defaulted = int(rng.random() < p_def)
        orig_ts = base_time - timedelta(days=int(rng.integers(30, 180)))
        loans.append(
            Loan(
                loan_id=loan_id,
                borrower_entity_id=ent_id,
                account_id=acct_id,
                lender_institution_id=institutions[idx % len(institutions)].institution_id,
                principal_amount=round(principal, 2),
                interest_rate=round(float(rng.uniform(0.06, 0.16)), 4),
                term_months=36,
                originated_at=orig_ts,
                collateral_value=round(principal * float(rng.uniform(0.2, 0.8)), 2),
                status="default" if defaulted else "current",
                is_default_label=defaulted,
                provenance=_prov(f"rec_{loan_id}", orig_ts),
            )
        )
        due_ts = base_time + timedelta(days=30)
        dpd = int(rng.integers(90, 150)) if defaulted else int(rng.choice([0, 0, 0, 5, 12]))
        paid_amt = 0.0 if defaulted else round(principal / 36.0, 2)
        rep_id = f"rep_{idx:04d}_01"
        repayments.append(
            Repayment(
                repayment_id=rep_id,
                loan_id=loan_id,
                account_id=acct_id,
                due_timestamp=due_ts,
                paid_timestamp=None if defaulted else due_ts + timedelta(days=dpd),
                amount_due=round(principal / 36.0, 2),
                amount_paid=paid_amt,
                days_past_due=dpd,
                provenance=_prov(f"rec_{rep_id}", due_ts),
            )
        )

    return SyntheticFinancialWorld(
        dataset_id="astraea_synth_v1",
        seed=seed,
        institutions=institutions,
        entities=entities,
        customers=customers,
        merchants=merchants,
        accounts=accounts,
        counterparties=counterparties,
        transactions=transactions,
        loans=loans,
        repayments=repayments,
        economic_indicators=economic_indicators,
        fraud_ring_members=fraud_ring_members,
        ground_truth_illicit_entities=ground_truth_illicit_entities,
    )
