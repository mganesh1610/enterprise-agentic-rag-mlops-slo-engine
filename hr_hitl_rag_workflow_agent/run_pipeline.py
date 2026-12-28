"""
End-to-End Pipeline Runner for the HR HITL RAG & PII-Redacted Workflow Agent.

Executes:
  1. SHA-256-verified public workforce dataset ingestion (City of Chicago xzkq-xp2w, ~32K records)
  2. Full workforce PII redaction audit + 48-prompt held-out PII benchmark
  3. 50-query Hybrid RRF vs Dense-Only (and BM25-Only) HR Policy RAG A/B evaluation
     plus OpenAI & Anthropic provider pre-LLM redaction verification
  4. 400-trigger Workday/HRIS HITL Slack/Teams workflow simulation + 24 adversarial
     auto-write probes backed by SQLite audit schema (`sql/hr_hitl_audit_schema.sql`)
  5. Cross-language TypeScript webhook router HMAC-SHA256 interoperability check
     and importable n8n workflow JSON structural check
  6. Persists verified metrics to `outputs/validation_summary.json`.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from hr_hitl_rag_workflow_agent.api import HRWorkflowAPIService
from hr_hitl_rag_workflow_agent.data_loader import load_public_workforce_dataset
from hr_hitl_rag_workflow_agent.hitl_workflow import (
    HRWorkflowHITLOrchestrator,
    canonical_payload_sha256,
    run_hitl_workflow_and_adversarial_simulation,
    sign_human_approval,
)
from hr_hitl_rag_workflow_agent.pii_guard import (
    PIIRedactionMiddleware,
    audit_full_workforce_pii_redaction,
    evaluate_heldout_pii_benchmark,
)
from hr_hitl_rag_workflow_agent.policy_rag import (
    HybridPolicyRAGAssistant,
    evaluate_rag_ab_suite,
)


MODULE_DIR = Path(__file__).resolve().parent
OUTPUT_SUMMARY_PATH = MODULE_DIR / "outputs" / "validation_summary.json"
SQLITE_AUDIT_DB = MODULE_DIR / "data_cache" / "hr_hitl_audit.db"
N8N_WORKFLOW_PATH = MODULE_DIR / "workflows" / "n8n_hr_onboarding_hitl.json"
TS_WEBHOOK_ROUTER_PATH = MODULE_DIR / "ts" / "webhook_router.ts"


def _verify_provider_adapters(rag: HybridPolicyRAGAssistant) -> Dict[str, Any]:
    probe_query = (
        "Employee: Elena Morales-Vega (BDG-482910, elena.morales@metro-ops.org, SSN 412-88-3901) "
        "asked about Form WH-380-E FMLA leave eligibility."
    )
    provider_checks: Dict[str, Any] = {}
    for provider in ("offline", "openai", "anthropic"):
        ans = rag.answer_query(probe_query, mode="hybrid_rrf", top_k=3, provider=provider)
        serialized = json.dumps(ans)
        raw_leaked = any(
            token in serialized
            for token in ("Elena Morales-Vega", "BDG-482910", "elena.morales@metro-ops.org", "412-88-3901")
        )
        provider_checks[provider] = {
            "provider_mode": ans["provider"],
            "grounded": ans["grounded"],
            "top_citation": ans["citations"][0] if ans["citations"] else None,
            "redacted_entities": ans["pii_redaction_audit"]["total_redactions"],
            "raw_pii_leaked_to_payload": raw_leaked,
        }
    return provider_checks


def _verify_n8n_workflow(path: Path) -> Dict[str, Any]:
    wf = json.loads(path.read_text(encoding="utf-8"))
    nodes = wf.get("nodes", [])
    node_names = {n["name"] for n in nodes}
    connections = wf.get("connections", {})
    broken_edges: List[str] = []
    edge_count = 0
    for src, mapping in connections.items():
        if src not in node_names:
            broken_edges.append(f"missing_src:{src}")
        for branch_list in mapping.get("main", []):
            for edge in branch_list:
                edge_count += 1
                if edge.get("node") not in node_names:
                    broken_edges.append(f"missing_dst:{edge.get('node')}")
    return {
        "workflow_file": path.name,
        "workflow_name": wf.get("name"),
        "node_count": len(nodes),
        "edge_count": edge_count,
        "has_hitl_wait_node": any(n.get("type") == "n8n-nodes-base.wait" for n in nodes),
        "broken_edges": broken_edges,
        "valid_structure": len(nodes) >= 6 and len(broken_edges) == 0,
    }


def _verify_typescript_router(secret: str) -> Dict[str, Any]:
    node_bin = shutil.which("node")
    if not node_bin:
        return {"node_available": False, "interop_verified": False}
    proc = subprocess.run(
        [node_bin, str(TS_WEBHOOK_ROUTER_PATH), "--self-test"],
        capture_output=True,
        text=True,
        check=True,
    )
    ts_out = json.loads(proc.stdout.strip())
    py_sha = canonical_payload_sha256(
        {
            "department": "CHICAGO DEPARTMENT OF AVIATION",
            "provision_sso": True,
            "workday_action": "Hire_Employee_Activate",
        }
    )
    py_sig = sign_human_approval(
        secret=secret,
        approval_id="APR-SELFTEST01",
        decision="APPROVE",
        approver_id="hr.ops.lead.01",
        approver_role="HR_OPS_APPROVER",
        payload_sha256=py_sha,
        nonce="ts-nonce-001",
        signed_at_epoch=1767226500,
    )
    return {
        "node_available": True,
        "ts_self_test_status": ts_out.get("status"),
        "python_ts_payload_sha256_match": ts_out.get("payload_sha256") == py_sha,
        "python_ts_hmac_signature_match": ts_out.get("signature_hmac_sha256") == py_sig,
        "ts_forged_signature_rejected": bool(ts_out.get("forged_signature_rejected")),
        "ts_raw_pii_blocked_in_card": bool(ts_out.get("raw_pii_blocked_in_card")),
        "interop_verified": (
            ts_out.get("status") == "ok"
            and ts_out.get("payload_sha256") == py_sha
            and ts_out.get("signature_hmac_sha256") == py_sig
        ),
    }


def _query_sql_audit_summary(db_path: Path) -> List[Dict[str, Any]]:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute("SELECT * FROM v_hr_hitl_workflow_summary ORDER BY workflow_type").fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def run_end_to_end_pipeline(output_path: Path = OUTPUT_SUMMARY_PATH) -> Dict[str, Any]:
    # 1. Load & SHA-256 verify public workforce dataset
    records, provenance = load_public_workforce_dataset()

    # 2. Build deterministic PII redaction middleware & run dual audits
    pii_guard = PIIRedactionMiddleware.from_workforce_records(records)
    pii_heldout = evaluate_heldout_pii_benchmark(pii_guard)
    pii_full_audit = audit_full_workforce_pii_redaction(records, pii_guard)

    # 3. Hybrid RRF RAG Policy Assistant A/B evaluation + OpenAI/Anthropic adapter check
    rag = HybridPolicyRAGAssistant(pii_guard=pii_guard, rrf_k=60, dense_latent_dim=8)
    rag_ab = evaluate_rag_ab_suite(rag)
    provider_checks = _verify_provider_adapters(rag)

    # 4. HITL Workflow Simulation (400 workforce triggers + 24 adversarial probes) + SQLite Audit
    signing_secret = "hr-hitl-dev-signing-secret-v1"
    orchestrator = HRWorkflowHITLOrchestrator(
        pii_guard=pii_guard,
        rag_assistant=rag,
        signing_secret=signing_secret,
        sqlite_path=SQLITE_AUDIT_DB,
    )
    try:
        hitl_results = run_hitl_workflow_and_adversarial_simulation(records, orchestrator, sample_size=400)
        # Smoke-test FastAPI service layer contract
        api_service = HRWorkflowAPIService(
            rag_assistant=rag,
            orchestrator=orchestrator,
            workforce_record_count=len(records),
        )
        health_check = api_service.get_health()
    finally:
        orchestrator.close()

    sql_summary = _query_sql_audit_summary(SQLITE_AUDIT_DB)
    n8n_check = _verify_n8n_workflow(N8N_WORKFLOW_PATH)
    ts_interop = _verify_typescript_router(signing_secret)

    # Store clean relative path in validation summary so no local absolute filesystem paths leak
    prov_dict = provenance.to_dict()
    prov_dict["local_cache_path"] = "hr_hitl_rag_workflow_agent/data_cache/" + Path(provenance.local_cache_path).name

    summary = {
        "module": "hr_hitl_rag_workflow_agent",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset_provenance": prov_dict,
        "pii_redaction_workforce_audit": pii_full_audit,
        "pii_redaction_heldout_benchmark": pii_heldout,
        "rag_policy_ab_evaluation": rag_ab,
        "llm_provider_adapter_checks": provider_checks,
        "hitl_workflow_simulation": hitl_results,
        "sql_audit_view_summary": sql_summary,
        "api_health_snapshot": health_check,
        "n8n_workflow_validation": n8n_check,
        "typescript_webhook_interop": ts_interop,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    result = run_end_to_end_pipeline()
    print(json.dumps(result, indent=2))
