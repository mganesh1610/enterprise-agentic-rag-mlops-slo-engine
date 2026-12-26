"""
FastAPI Router & Pydantic v2 Contract for the Property Analyst Agent.

Provides REST endpoints for live broker-email underwriting reconciliation,
canonical property lookup, discrepancy reporting, and Excel/PowerPoint exports.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from property_analyst_agent.mongo_store import PropertyMongoRepository
from property_analyst_agent.workflow import (
    build_property_analyst_graph,
    run_single_broker_update,
)


class BrokerEmailRequest(BaseModel):
    update_id: Optional[str] = Field(default=None, description="Unique broker update identifier")
    email_subject: str = Field(..., min_length=3, description="Broker update email subject")
    email_body: str = Field(..., min_length=5, description="Broker update email body text")
    broker_name: str = Field(default="Institutional Brokerage Desk")
    received_at: str = Field(default="2026-12-26T12:00:00Z")


class ReconciliationResponse(BaseModel):
    status_code: int
    reconciliation_id: str
    governance_status: str
    matched_bbl: Optional[str]
    match_method: str
    match_confidence: float
    reconciliation_status: str
    discrepancy_flags: List[str]
    underwriting_metrics: Dict[str, Any]
    executive_summary_card: Dict[str, Any]


class PropertyAnalystRouter:
    """FastAPI-compatible service router backed by MongoDB store & 4-node LangGraph."""

    def __init__(
        self,
        repo: PropertyMongoRepository,
        summary: Optional[Dict[str, Any]] = None,
        output_dir: Optional[Path] = None,
    ) -> None:
        self.repo = repo
        self.graph = build_property_analyst_graph(repo)
        self.summary = summary or {}
        self.output_dir = output_dir or (Path(__file__).resolve().parent / "outputs")

    def post_reconcile(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        req = BrokerEmailRequest(**payload)
        result = run_single_broker_update(
            graph=self.graph,
            email_subject=req.email_subject,
            email_body=req.email_body,
            update_id=req.update_id,
            broker_name=req.broker_name,
            received_at=req.received_at,
        )
        gov_status = result.get("governance_status", "PASSED")
        status_code = 403 if gov_status != "PASSED" else 200
        resp = ReconciliationResponse(
            status_code=status_code,
            reconciliation_id=result.get("reconciliation_id", ""),
            governance_status=gov_status,
            matched_bbl=result.get("matched_bbl"),
            match_method=result.get("match_method", "UNMATCHED"),
            match_confidence=float(result.get("match_confidence", 0.0)),
            reconciliation_status=result.get("reconciliation_status", "REVIEW_UNMATCHED"),
            discrepancy_flags=list(result.get("discrepancy_flags", [])),
            underwriting_metrics=dict(result.get("underwriting_metrics", {})),
            executive_summary_card=dict(result.get("executive_summary_card", {})),
        )
        return resp.model_dump()

    def get_property(self, bbl: str) -> Dict[str, Any]:
        prop = self.repo.lookup_by_bbl(bbl)
        if prop is None:
            return {"status_code": 404, "error": f"Property BBL {bbl} not found"}
        recons = self.repo.reconciliations.find({"matched_bbl": bbl})
        return {
            "status_code": 200,
            "property": prop,
            "reconciliation_history": recons,
        }

    def get_summary(self) -> Dict[str, Any]:
        return {
            "status_code": 200,
            "storage_backend": self.repo.storage_backend,
            "summary": self.summary,
        }

    def get_discrepancies(self, flag: Optional[str] = None, limit: int = 50) -> Dict[str, Any]:
        query: Dict[str, Any] = {"discrepancy_count": {"$gt": 0}}
        if flag:
            query["discrepancy_flags"] = flag
        rows = self.repo.reconciliations.aggregate(
            [
                {"$match": query},
                {"$sort": {"discrepancy_count": -1}},
                {"$limit": limit},
            ]
        )
        return {"status_code": 200, "count": len(rows), "discrepancies": rows}

    def get_exports(self) -> Dict[str, Any]:
        excel_path = self.output_dir / "underwriting_table.xlsx"
        pptx_path = self.output_dir / "executive_summary.pptx"
        json_path = self.output_dir / "executive_summary.json"
        return {
            "status_code": 200,
            "artifacts": {
                "excel_underwriting_workbook": {
                    "path": str(excel_path),
                    "exists": excel_path.exists(),
                    "size_bytes": excel_path.stat().st_size if excel_path.exists() else 0,
                },
                "pptx_executive_deck": {
                    "path": str(pptx_path),
                    "exists": pptx_path.exists(),
                    "size_bytes": pptx_path.stat().st_size if pptx_path.exists() else 0,
                },
                "json_executive_summary": {
                    "path": str(json_path),
                    "exists": json_path.exists(),
                    "size_bytes": json_path.stat().st_size if json_path.exists() else 0,
                },
            },
        }

    def to_fastapi_router(self) -> Any:
        from fastapi import APIRouter  # type: ignore

        router = APIRouter(prefix="/v1/property-analyst", tags=["property-analyst-agent"])
        router.add_api_route("/reconcile", self.post_reconcile, methods=["POST"])
        router.add_api_route("/properties/{bbl}", self.get_property, methods=["GET"])
        router.add_api_route("/summary", self.get_summary, methods=["GET"])
        router.add_api_route("/discrepancies", self.get_discrepancies, methods=["GET"])
        router.add_api_route("/exports", self.get_exports, methods=["GET"])
        return router
