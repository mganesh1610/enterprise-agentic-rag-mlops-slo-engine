# MongoDB Evaluation, Cohort Analysis, Data Integration & Post-Training Pipeline

Extends `enterprise-agentic-rag-mlops-slo-engine` with a MongoDB document warehouse (`pymongo` / `mongomock`), multi-stage aggregation pipelines (`$match`, `$unwind`, `$group`, `$sort`), bad-actor & quality anomaly filtering, grounded context retrieval evaluation, post-training SFT/DPO preference curation, and a FastAPI + TypeScript observability telemetry contract.

## Integrated Public Datasets (SHA-256 Verified)

1. **Databricks Dolly 15k (`databricks-dolly-15k.jsonl`)** — `15,011` instruction/context/response evaluation records across 8 task cohorts (`SHA-256: 2df9083338b4abd6bceb5635764dab5d833b393b55759dffb0959b6fcbf794ec`).
2. **UCI Incident Management Process Enriched Event Log (`incident_event_log.zip`)** — `141,712` lifecycle event snapshots consolidated into `24,918` unique incident records across 4 priority cohorts (`SHA-256: 6294e29a311647306bfdfc85783f7df66517c197b9cd49aa5ee36ba9c525d1d6`).
- **Combined Scale**: `156,723` raw records normalized into `39,929` unified MongoDB BSON documents across `12` evaluation cohorts.

## Included Artifacts

- `pipeline.py`: Heterogeneous data normalization, SHA-256 dataset verification, MongoDB collection ingestion, compound index creation, cohort & anomaly aggregation pipelines, grounded context retrieval evaluation, SFT/DPO preference curation, and `MongoEvalTelemetryRouter`.
- `mongo_indexes.js`: MongoDB `$jsonSchema` collection validator and compound index DDL script (`eval_documents`, `post_training_preferences`, `cohort_telemetry_snapshots`).
- `schema/eval_telemetry.ts`: TypeScript observability contract (`CohortMetricRow`, `AnomalyBreakdownItem`, `PostTrainingReadinessSummary`, `EvalTelemetryDashboardPayload`).
- `docs/mongodb_schema_and_aggregation_spec.md`: BSON schema, aggregation stages, anomaly filtering rules, and DPO curation specification.
- `outputs/validation_summary.json`: Exact pipeline execution output metrics.
- `tests/test_mongodb_eval_pipeline.py`: Unit, integration, adversarial/bad-actor, and API/TypeScript contract tests.

## Quickstart

```bash
EVAL_DATA_DIR=/path/to/data_cache PYTHONPATH=. python3 mongodb_eval_post_training_pipeline/pipeline.py
PYTHONPATH=. python3 -m unittest discover -s mongodb_eval_post_training_pipeline/tests -p "test_*.py" -v
```
