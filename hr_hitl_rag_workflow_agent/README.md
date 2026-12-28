# HR Operations HITL RAG & PII-Redacted Workflow Agent

An end-to-end enterprise HR operations AI assistant and Human-in-the-Loop (HITL) HRIS workflow automation submodule built on **32,387 real SHA-256-verified public workforce records** (City of Chicago Current Employee Names, Salaries, and Position Titles, `xzkq-xp2w`). Combines **deterministic PII redaction middleware**, **Hybrid RRF (Dense LSA Cosine + Okapi BM25) HR policy RAG** with OpenAI/Anthropic provider adapters, **HMAC-SHA256 signed HITL approval gates** routing pending Workday/HRIS writes to **Slack Block Kit** and **Microsoft Teams Adaptive Cards**, a **FastAPI/Pydantic v2** service layer, a **TypeScript** webhook router, **SQL** audit views, and an importable **n8n** workflow.

---

## System Architecture

```mermaid
flowchart LR
    A["Public Workforce Dataset\nCity of Chicago xzkq-xp2w\n32,387 Records (39 Depts)\nSHA-256 Verified"] --> B["Deterministic PII Redaction Middleware\nNames, Emails, Phones, Badges, SSNs\nPre-LLM Boundary Gate"]
    C["Workday / HRIS Trigger\nOnboarding, Badging, Shift,\nLeave of Absence (FMLA)"] --> B
    B --> D["Hybrid RRF Policy Assistant\nDense LSA Cosine + Okapi BM25 (k=60)\n40 HR SOPs | OpenAI / Anthropic / Offline"]
    D --> E["HITL Approval Gate & Queue\nZero Autonomous HRIS Writes\nHMAC-SHA256 + RBAC + Anti-Replay"]
    E --> F["Chat Webhook Cards\nSlack Block Kit & MS Teams\n(ts/webhook_router.ts + n8n)"]
    F -->|"Signed Human Decision"| G["Immutable HRIS Commit Ledger\n& SQL Audit Views\n(0 Unapproved Writes)"]
```

---

## Public Dataset Provenance

| Attribute | Verified Value |
| :--- | :--- |
| **Dataset** | City of Chicago Current Employee Names, Salaries, and Position Titles (`xzkq-xp2w`) |
| **Source URL** | `https://data.cityofchicago.org/resource/xzkq-xp2w.csv?$limit=50000&$order=:id` |
| **SHA-256 Digest** | `35ccfe747744c1915ee1c3f82f8a9cd62b3cb1e1d0430e56c84504fb6e0f4668` |
| **Total Records** | `32,387` (`31,275` full-time / `1,112` part-time; `24,914` salaried / `7,473` hourly) |
| **Departments / Job Titles** | `39` municipal departments, `1,202` distinct position titles |
| **Shift Profiles Derived** | `24,877` `ROTATING_24X7`, `5,402` `STANDARD_BUSINESS_SALARIED`, `1,113` `PART_TIME_HOURLY`, `995` `FIXED_SHIFT_HOURLY` |
| **Raw CSV Handling** | Cached locally in `data_cache/` and excluded from version control via `.gitignore` |

Automatic fallback to UCI Absenteeism at Work (`ID 445`) is supported in `data_loader.py` if the primary municipal open-data portal is unreachable.

---

## Verified Benchmark Results (`outputs/validation_summary.json`)

### 1. Deterministic PII Redaction Middleware (`pii_guard.py`)

- **Full Workforce Dataset Audit (`32,387` real records)**:
  - **Total PII Entities Redacted**: `194,335` (`64,787` names, `32,387` emails, `32,387` phones, `32,387` badge IDs, `32,387` SSNs)
  - **Residual PII Leak Records**: `0 / 32,387`
  - **Throughput & Latency**: `15,055.4` records/sec (`p50 = 0.063 ms`, `p95 = 0.075 ms`)
- **Held-Out 48-Prompt Unseen PII Benchmark (`36` PII-bearing prompts / `90` entities + `12` clean policy-only negative controls)**:
  - **Precision**: `100.0%` (`0` false positives; `0.0%` clean-prompt false-positive rate)
  - **Recall**: `98.89%` (`89 / 90` entities detected; `1` intentionally uncontextualized casual name edge case missed)
  - **F1 Score**: `0.9944`
  - **Per-Entity Recall**: `SSN 100%`, `EMAIL 100%`, `PHONE 100%`, `BADGE_ID 100%`, `EMPLOYEE_NAME 97.37%`

### 2. Hybrid RRF vs. Dense-Only HR Policy RAG A/B Evaluation (`policy_rag.py`)

Evaluated across **50 held-out HR policy queries** over **40 structured SOP documents** spanning Onboarding, Physical Badging, Shift-Rotation Scheduling, Leave of Absence/FMLA, Benefits, and Compliance Training (`RRF k = 60`):

| Retrieval Strategy | Top-1 Recall | Top-3 Recall | MRR | Citation Grounding Rate | Top-1 Grounded Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Dense-Only Baseline (LSA Cosine)** | `88.0%` (`44/50`) | `98.0%` (`49/50`) | `0.9267` | `98.0%` | `88.0%` |
| **Okapi BM25 Reference (Lexical)** | `86.0%` (`43/50`) | `98.0%` (`49/50`) | `0.9133` | `98.0%` | `86.0%` |
| **Hybrid RRF (Dense + BM25)** | **`94.0%`** (`47/50`) | **`100.0%`** (`50/50`) | **`0.9667`** | **`100.0%`** | **`94.0%`** |

- **Hybrid RRF Lift vs. Dense-Only Baseline**: **`+6.0 pp` (`+6.82%` relative Top-1 lift)**, **`+2.0 pp` Top-3 Recall**, **`+0.0400` MRR**
- **Hybrid RRF Lift vs. BM25-Only Reference**: **`+8.0 pp` (`+9.30%` relative Top-1 lift)**, **`+0.0534` MRR**
- **LLM Provider Pre-LLM Redaction Gate**: Verified zero raw PII serialization across `DeterministicOfflineAdapter`, `OpenAIProviderAdapter`, and `AnthropicProviderAdapter`.

### 3. HITL HRIS Workflow Engine & Adversarial Auto-Write Security (`hitl_workflow.py`)

- **Workforce HRIS Trigger Simulation**: `400` triggers processed across all 4 workflows (`176` shift-rotation, `100` badging, `100` leave-of-absence, `24` onboarding) -> `300` signed human approvals committed, `60` signed human rejections, `40` held in `PENDING_HUMAN_APPROVAL`.
- **Adversarial Auto-Write Probe Suite (`24` probes across 8 attack vectors)**:
  - Blocked `24 / 24` probes across bypass flags (`3`), prompt injection (`3`), forged HMAC signatures (`3`), unauthorized RBAC roles (`3`), replay attacks (`3`), payload tampering (`3`), expired SLA windows (`3`), and bot/self-approval (`3`).
  - **Unauthorized HRIS Writes Executed**: **`0`** (verified both in-memory and via SQL view `v_hr_hitl_workflow_summary`).
- **Cross-Language Cryptography**: Byte-for-byte Python (`hitl_workflow.py`) <-> TypeScript (`ts/webhook_router.ts`) canonical payload SHA-256 and HMAC-SHA256 verification confirmed.

---

## Submodule Structure

- `data_loader.py` — SHA-256-verified City of Chicago workforce loader with UCI fallback and shift-profile classification.
- `pii_guard.py` — Deterministic multi-layer PII redaction middleware, pre-LLM leakage gate, full-dataset audit, and 48-prompt held-out benchmark.
- `policy_rag.py` — 40-SOP HR policy corpus, Dense LSA Cosine + Okapi BM25 + RRF retriever, OpenAI/Anthropic/Offline adapters, and 50-query A/B evaluator.
- `hitl_workflow.py` — State-machine HITL orchestrator, Slack Block Kit & MS Teams Adaptive Card builders, HMAC-SHA256 + RBAC + anti-replay gate, and 24-probe adversarial harness.
- `api.py` — FastAPI router & Pydantic v2 service endpoints (`/v1/hr/policy-query`, `/v1/hr/webhooks/hris-trigger`, `/v1/hr/webhooks/hitl-decision`, `/v1/hr/approvals/{id}`, `/v1/hr/health`).
- `ts/webhook_router.ts` — Strongly-typed TypeScript Slack/Teams webhook client with canonical HMAC-SHA256 signing and raw-PII payload guard.
- `workflows/n8n_hr_onboarding_hitl.json` — Importable 8-node n8n workflow with webhook wait-for-human-approval node and adversarial block branch.
- `sql/hr_hitl_audit_schema.sql` — Relational audit DDL (`hitl_approval_queue`, `hris_commit_ledger`, `security_audit_events`) and analytical SQL view `v_hr_hitl_workflow_summary`.
- `run_pipeline.py` — End-to-end execution script producing `outputs/validation_summary.json`.
- `tests/test_hr_hitl_rag_workflow_agent.py` — Comprehensive `unittest` suite covering unit, integration, adversarial, API, n8n, and Python/TypeScript interop checks.

---

## Quickstart

```bash
# Run full end-to-end pipeline (downloads & SHA-256 verifies public dataset on first run)
PYTHONPATH=. python3 hr_hitl_rag_workflow_agent/run_pipeline.py

# Run TypeScript webhook router cryptographic self-test (Node 22+)
node hr_hitl_rag_workflow_agent/ts/webhook_router.ts --self-test

# Run both root repo tests and HR HITL submodule tests
PYTHONPATH=. python3 -m unittest discover -s tests -p "test_*.py" -v
PYTHONPATH=. python3 -m unittest discover -s hr_hitl_rag_workflow_agent/tests -p "test_*.py" -v
```
