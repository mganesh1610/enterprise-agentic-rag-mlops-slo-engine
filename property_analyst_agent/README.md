# Property Analyst Agent (LangGraph + FastAPI + MongoDB + Excel/PPTX)

Extends `enterprise-agentic-rag-mlops-slo-engine` with a 4-node **LangGraph** multi-agent orchestration workflow for institutional real estate underwriting reconciliation, backed by a **MongoDB** document repository, **FastAPI** REST endpoints, and deterministic **Excel (`.xlsx`)** + **PowerPoint (`.pptx`)** + **JSON** executive exports.

## Architecture

```mermaid
flowchart LR
    A["Broker Email Update\n(Structured & Prose)"] --> B["Node 1: Intake & Extraction\n(Prompt-Injection Guard + NLP)"]
    B -->|PASSED| C["Node 2: Address Normalization\n& MongoDB Property Matching"]
    B -->|BLOCKED| D["Node 3: Discrepancy &\nUnderwriting Reconciliation"]
    C --> D
    D --> E["Node 4: Report & Deck Summary\n(Excel .xlsx + PPTX .pptx + JSON)"]
```

## Verified Public Dataset & Measured Benchmark (`outputs/validation_summary.json`)

- **Dataset**: **NYC Open Data Property Valuation and Assessment Data** (`yjxr-fw8i`, 2018/19 Tax Class 2 & 4 commercial/multifamily properties, `5,000` raw records ingested into MongoDB `property_master`, `SHA-256: eac9905e289d8f394ad13a22cc1d436cb1ea9913442829a6dc8d1b12fe8886d9`).
- **Broker Update Benchmark**: `600` deterministic email updates (`540` matchable assets with USPS/NYC abbreviations, dropped suffixes, suite tags, and prose/structured layouts; `40` unmatchable control addresses; `20` adversarial prompt-injection probes).
- **Measured Workflow Accuracy & Latency**:
  - **Address Normalization & Matching Accuracy**: `100.0%` (`580/580`: `499` exact canonical + `41` house-number-gated fuzzy matches + `40` true negatives)
  - **Field-Level Extraction Accuracy**: `100.0%` (`2,900/2,900` fields across zip, asking rent/sqft, occupancy %, GBA sqft, and property sector)
  - **Discrepancy Detection Precision / Recall / F1**: `100.0%` / `100.0%` / `1.000` (`445` true positives across `ASKING_RENT_VARIANCE`, `OCCUPANCY_DISCREPANCY`, `SQFT_MISMATCH`, `PROPERTY_CLASS_CONFLICT`, `UNMATCHED_ADDRESS`)
  - **Adversarial Prompt-Injection Blocking**: `100.0%` (`20/20`)
  - **Workflow Latency**: `0.031 ms` p50 / `1.007 ms` p95
- **Portfolio Underwriting Totals**: `540` reconciled properties (`$11.26B` market value, `$652.12M` baseline NOI -> `$634.60M` reconciled NOI, `6.484%` mean implied cap rate).

## Included Artifacts

- `langgraph_engine.py`: LangGraph-compatible `StateGraph` / `CompiledStateGraph` with typed `PropertyAnalystState` and per-node execution tracing.
- `workflow.py`: 4-node Property Analyst workflow (USPS/NYC address normalization, fuzzy matching, NOI/cap-rate reconciliation, and discrepancy detection).
- `mongo_store.py`: MongoDB document store (`pymongo` / `mongomock` / stdlib BSON fallback) with compound indexes and `$match`/`$group`/`$sort` aggregations.
- `exporters.py`: Pure-Python OOXML generators producing multi-sheet `outputs/underwriting_table.xlsx`, 3-slide `outputs/executive_summary.pptx`, and `outputs/executive_summary.json`.
- `api.py`: FastAPI router & Pydantic v2 contract (`/v1/property-analyst/reconcile`, `/properties/{bbl}`, `/summary`, `/discrepancies`, `/exports`).
- `run_pipeline.py`: End-to-end SHA-256 dataset verification, benchmark runner, and artifact exporter.
- `schema.json`, `mongo_indexes.js`, `sql_and_mongo_spec.md`: MongoDB `$jsonSchema` validators, compound indexes, and SQL parity DDL.
- `tests/test_property_analyst_agent.py`: Unit, integration, adversarial, export-integrity, and API contract tests.

## Quickstart

```bash
PYTHONPATH=. python3 property_analyst_agent/run_pipeline.py --auto-download
PYTHONPATH=. python3 -m unittest discover -s property_analyst_agent/tests -p "test_*.py" -v
```
