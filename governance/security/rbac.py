"""Role-Based and Attribute-Based Access Control (RBAC/ABAC) for ASTRAEA Governance."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel

from astraea.interfaces import AccessClassification


class Role(str, Enum):
    INVESTIGATOR = "investigator"
    QUANT_RESEARCHER = "quant_researcher"
    RISK_OFFICER = "risk_officer"
    MODEL_GOVERNANCE = "model_governance"
    ADMIN = "admin"


class Permission(str, Enum):
    READ_OVERVIEW = "read_overview"
    RUN_INVESTIGATION = "run_investigation"
    DISPOSITION_CASE = "disposition_case"
    RUN_STRESS_SCENARIO = "run_stress_scenario"
    OPTIMIZE_DECISIONS = "optimize_decisions"
    APPROVE_MODEL = "approve_model"
    VIEW_RESTRICTED_PII = "view_restricted_pii"
    VERIFY_AUDIT = "verify_audit"


ROLE_PERMISSIONS: dict[Role, set[Permission]] = {
    Role.INVESTIGATOR: {
        Permission.READ_OVERVIEW,
        Permission.RUN_INVESTIGATION,
        Permission.DISPOSITION_CASE,
        Permission.OPTIMIZE_DECISIONS,
        Permission.VERIFY_AUDIT,
    },
    Role.QUANT_RESEARCHER: {
        Permission.READ_OVERVIEW,
        Permission.RUN_INVESTIGATION,
        Permission.RUN_STRESS_SCENARIO,
        Permission.OPTIMIZE_DECISIONS,
        Permission.VERIFY_AUDIT,
    },
    Role.RISK_OFFICER: {
        Permission.READ_OVERVIEW,
        Permission.RUN_INVESTIGATION,
        Permission.DISPOSITION_CASE,
        Permission.RUN_STRESS_SCENARIO,
        Permission.OPTIMIZE_DECISIONS,
        Permission.APPROVE_MODEL,
        Permission.VERIFY_AUDIT,
    },
    Role.MODEL_GOVERNANCE: {
        Permission.READ_OVERVIEW,
        Permission.APPROVE_MODEL,
        Permission.VERIFY_AUDIT,
    },
    Role.ADMIN: set(Permission),
}


class Principal(BaseModel):
    user_id: str
    role: Role
    tenant_id: str = "default_institution"
    clearance: AccessClassification = AccessClassification.CONFIDENTIAL


_CLEARANCE_RANK: dict[AccessClassification, int] = {
    AccessClassification.PUBLIC: 0,
    AccessClassification.SYNTHETIC: 0,
    AccessClassification.INTERNAL: 1,
    AccessClassification.CONFIDENTIAL: 2,
    AccessClassification.RESTRICTED_PII: 3,
}


class AccessControlEngine:
    """Enforces RBAC permission checks and ABAC clearance/tenant isolation."""

    def authorize(
        self,
        principal: Principal,
        permission: Permission,
        resource_classification: AccessClassification = AccessClassification.INTERNAL,
        resource_tenant: str = "default_institution",
    ) -> tuple[bool, str]:
        if principal.role != Role.ADMIN and principal.tenant_id != resource_tenant:
            return False, f"Tenant isolation violation: {principal.tenant_id} != {resource_tenant}"
        if permission not in ROLE_PERMISSIONS.get(principal.role, set()):
            return False, f"Role '{principal.role.value}' lacks permission '{permission.value}'."
        if _CLEARANCE_RANK[principal.clearance] < _CLEARANCE_RANK[resource_classification]:
            return (
                False,
                f"Clearance '{principal.clearance.value}' insufficient for '{resource_classification.value}'.",
            )
        return True, "Authorized"
