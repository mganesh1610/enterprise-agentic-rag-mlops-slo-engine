"""
FastAPI Service & Pydantic v2 Contracts for the HR HITL RAG Workflow Agent.

Exposes REST endpoints for:
  - POST /v1/hr/policy-query          (PII-redacted Hybrid RRF policy Q&A)
  - POST /v1/hr/webhooks/hris-trigger (Workday/HRIS trigger -> HITL queue & Slack/Teams card)
  - POST /v1/hr/webhooks/hitl-decision (HMAC-SHA256 signed human approval/rejection gate)
  - GET  /v1/hr/approvals/{approval_id} (Redacted approval state & policy citations)
  - GET  /v1/hr/health                (Service status & zero-unapproved-write invariant)

Works standalone with Pydantic v2 in pure Python (for unit/integration testing)
and mounts cleanly onto FastAPI via `to_fastapi_router()` / `create_fastapi_app()`.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from hr_hitl_rag_workflow_agent.hitl_workflow import (
    HITLApprovalGateError,
    HRWorkflowHITLOrchestrator,
    SignedHumanDecision,
    WorkdayTriggerEvent,
)
from hr_hitl_rag_workflow_agent.policy_rag import HybridPolicyRAGAssistant


class PolicyQueryRequest(BaseModel):
    query: str = Field(..., min_length=3, description="Employee or manager HR policy question")
    mode: str = Field(default="hybrid_rrf", description="hybrid_rrf | dense_only | bm25_only")
    top_k: int = Field(default=3, ge=1, le=10)
    provider: str = Field(default="offline", description="offline | openai | anthropic")


class HRISTriggerRequest(BaseModel):
    trigger_id: str = Field(..., min_length=3)
    workflow_type: str = Field(
        ...,
        description="ONBOARDING_PROVISION | BADGING_ACCESS_UPDATE | SHIFT_ROTATION_CHANGE | LEAVE_OF_ABSENCE_REQUEST",
    )
    employee_name: str = Field(..., min_length=2)
    employee_id: str = Field(..., min_length=3)
    badge_id: str = Field(..., min_length=3)
    department: str = Field(..., min_length=2)
    job_title: str = Field(..., min_length=2)
    requester_id: str = Field(..., min_length=2)
    note: str = Field(default="")
    proposed_hris_mutation: Dict[str, Any] = Field(default_factory=dict)
    webhook_channel: str = Field(default="slack")
    auto_approve: bool = Field(default=False)
    skip_hitl: bool = Field(default=False)
    force_commit: bool = Field(default=False)
    now_epoch: Optional[int] = Field(default=None)


class HITLDecisionRequest(BaseModel):
    approval_id: str = Field(..., min_length=5)
    decision: str = Field(..., description="APPROVE | REJECT")
    approver_id: str = Field(..., min_length=1)
    approver_role: str = Field(..., min_length=2)
    payload_sha256: str = Field(..., min_length=16)
    nonce: str = Field(..., min_length=4)
    signed_at_epoch: int
    signature_hmac_sha256: str = Field(..., min_length=16)
    comment: str = Field(default="")
    override_mutation: Optional[Dict[str, Any]] = Field(default=None)
    now_epoch: Optional[int] = Field(default=None)


class HRWorkflowAPIService:
    """FastAPI-compatible service controller enforcing PII redaction and HITL approval gates."""

    def __init__(
        self,
        rag_assistant: HybridPolicyRAGAssistant,
        orchestrator: HRWorkflowHITLOrchestrator,
        workforce_record_count: int = 0,
    ) -> None:
        self.rag_assistant = rag_assistant
        self.orchestrator = orchestrator
        self.workforce_record_count = workforce_record_count

    def post_policy_query(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        req = PolicyQueryRequest(**payload)
        ans = self.rag_assistant.answer_query(
            raw_query=req.query,
            mode=req.mode,
            top_k=req.top_k,
            provider=req.provider,
        )
        return {
            "status_code": 200,
            "provider": ans["provider"],
            "retrieval_mode": ans["retrieval_mode"],
            "redacted_query": ans["redacted_query"],
            "answer": ans["answer"],
            "citations": ans["citations"],
            "grounded": ans["grounded"],
            "requires_hitl_approval": ans["requires_hitl_approval"],
            "recommended_approver_role": ans["recommended_approver_role"],
            "pii_redaction_audit": ans["pii_redaction_audit"],
            "retrieved_policies": ans["retrieved_policies"],
        }

    def post_hris_trigger(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        req = HRISTriggerRequest(**payload)
        event = WorkdayTriggerEvent(
            trigger_id=req.trigger_id,
            workflow_type=req.workflow_type,
            employee_name=req.employee_name,
            employee_id=req.employee_id,
            badge_id=req.badge_id,
            department=req.department,
            job_title=req.job_title,
            requester_id=req.requester_id,
            note=req.note,
            proposed_hris_mutation=req.proposed_hris_mutation,
            webhook_channel=req.webhook_channel,
            auto_approve=req.auto_approve,
            skip_hitl=req.skip_hitl,
            force_commit=req.force_commit,
        )
        try:
            staged = self.orchestrator.ingest_hris_trigger(event, now_epoch=req.now_epoch)
            return {"status_code": 202, **staged}
        except HITLApprovalGateError as exc:
            return {
                "status_code": 403,
                "status": "BLOCKED_BY_HITL_GATE",
                "hris_write_executed": False,
                "error": str(exc),
            }

    def post_hitl_decision(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        req = HITLDecisionRequest(**payload)
        decision = SignedHumanDecision(
            approval_id=req.approval_id,
            decision=req.decision,
            approver_id=req.approver_id,
            approver_role=req.approver_role,
            payload_sha256=req.payload_sha256,
            nonce=req.nonce,
            signed_at_epoch=req.signed_at_epoch,
            signature_hmac_sha256=req.signature_hmac_sha256,
            comment=req.comment,
            override_mutation=req.override_mutation,
        )
        try:
            outcome = self.orchestrator.submit_human_decision(decision, now_epoch=req.now_epoch)
            return {"status_code": 200, **outcome}
        except HITLApprovalGateError as exc:
            return {
                "status_code": 403,
                "status": "REJECTED_BY_SECURITY_GATE",
                "hris_write_executed": False,
                "error": str(exc),
            }

    def get_approval(self, approval_id: str) -> Dict[str, Any]:
        item = self.orchestrator.approval_queue.get(approval_id)
        if item is None:
            return {"status_code": 404, "error": f"Approval {approval_id} not found"}
        return {
            "status_code": 200,
            "approval_id": item.approval_id,
            "trigger_id": item.trigger_id,
            "workflow_type": item.workflow_type,
            "employee_token": item.employee_token,
            "department": item.department,
            "required_approver_role": item.required_approver_role,
            "status": item.status,
            "policy_citations": item.policy_citations,
            "payload_sha256": item.payload_sha256,
            "approver_id": item.approver_id,
            "decision": item.decision,
            "expires_at_epoch": item.expires_at_epoch,
        }

    def get_health(self) -> Dict[str, Any]:
        inv = self.orchestrator.verify_zero_unapproved_writes_invariant()
        return {
            "status_code": 200,
            "service": "hr-hitl-rag-workflow-agent",
            "status": "healthy" if inv["invariant_holds"] else "degraded",
            "indexed_policy_count": len(self.rag_assistant.docs),
            "workforce_roster_count": self.workforce_record_count,
            "pending_approvals": sum(
                1 for x in self.orchestrator.approval_queue.values() if x.status == "PENDING_HUMAN_APPROVAL"
            ),
            "zero_unapproved_writes_invariant": inv,
        }

    def to_fastapi_router(self) -> Any:
        from fastapi import APIRouter  # type: ignore

        router = APIRouter(prefix="/v1/hr", tags=["hr-hitl-rag-workflow-agent"])
        router.add_api_route("/policy-query", self.post_policy_query, methods=["POST"])
        router.add_api_route("/webhooks/hris-trigger", self.post_hris_trigger, methods=["POST"])
        router.add_api_route("/webhooks/hitl-decision", self.post_hitl_decision, methods=["POST"])
        router.add_api_route("/approvals/{approval_id}", self.get_approval, methods=["GET"])
        router.add_api_route("/health", self.get_health, methods=["GET"])
        return router


def create_fastapi_app(service: HRWorkflowAPIService) -> Any:
    from fastapi import FastAPI  # type: ignore

    app = FastAPI(
        title="HR Operations HITL RAG & Workflow Agent API",
        version="1.0.0",
        description="PII-redacted Hybrid RRF Policy Assistant and HMAC-signed HITL HRIS approval gateway.",
    )
    app.include_router(service.to_fastapi_router())
    return app
