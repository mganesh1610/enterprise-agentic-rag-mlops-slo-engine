# MongoDB BSON Schema, Aggregation Pipelines & Post-Training Curation Specification

## 1. Heterogeneous Data Integration Strategy
This module unifies two heterogeneous operational and LLM instruction/evaluation corpora into a single MongoDB collection (`enterprise_ai_eval.eval_documents`):

1. **Databricks Dolly 15k (`databricks-dolly-15k.jsonl`)** — `15,011` JSONL prompt/context/response documents spanning 8 task cohorts (`open_qa`, `general_qa`, `classification`, `closed_qa`, `brainstorming`, `information_extraction`, `summarization`, `creative_writing`).
2. **UCI Incident Management Process Enriched Event Log (`incident_event_log.csv`)** — `141,712` lifecycle event snapshots consolidated into `24,918` terminal incident records spanning 4 priority severity cohorts and 71 support groups.

Total integrated records: **156,723 raw rows -> 39,929 unified BSON documents**.

## 2. Compound Index Strategy (`mongo_indexes.js`)
- `uniq_doc_id`: `{ doc_id: 1 }` (unique idempotent upsert key)
- `idx_source_cohort_passed`: `{ source_system: 1, cohort: 1, eval_passed: 1 }` (accelerates cohort pass-rate slicing)
- `idx_anomaly_quality`: `{ is_anomaly: 1, quality_score: -1 }` (accelerates bad-actor quarantine and top-quality DPO selection)
- `idx_post_training_eligible`: `{ post_training_eligible: 1, cohort: 1 }` (accelerates post-training SFT dataset export)

## 3. Core MongoDB Aggregation Pipelines

### Pipeline A: Cohort Slicing (`$match` -> `$group` -> `$sort`)
```javascript
db.eval_documents.aggregate([
  { $match: { simulated_latency_ms: { $gte: 0 } } },
  {
    $group: {
      _id: { source_system: "$source_system", cohort: "$cohort" },
      total_docs: { $sum: 1 },
      passed_docs: { $sum: { $cond: ["$eval_passed", 1, 0] } },
      anomaly_docs: { $sum: { $cond: ["$is_anomaly", 1, 0] } },
      post_training_docs: { $sum: { $cond: ["$post_training_eligible", 1, 0] } },
      avg_quality_score: { $avg: "$quality_score" },
      avg_latency_ms: { $avg: "$simulated_latency_ms" }
    }
  },
  { $sort: { total_docs: -1 } }
]);
```

### Pipeline B: Bad-Actor & Quality Anomaly Taxonomy (`$match` -> `$unwind` -> `$group` -> `$sort`)
```javascript
db.eval_documents.aggregate([
  { $match: { is_anomaly: true } },
  { $unwind: "$anomaly_flags" },
  { $group: { _id: "$anomaly_flags", affected_docs: { $sum: 1 } } },
  { $sort: { affected_docs: -1 } }
]);
```

## 4. Anomaly & Bad-Actor Filtering Rules
- **`DUPLICATE_INSTRUCTION`**: Exact normalized prompt repetition across the corpus (mitigates memorization & spam).
- **`LOW_EFFORT_SHORT_RESPONSE`**: Fewer than 3 tokens on non-classification generation prompts.
- **`UNGROUNDED_CONTEXT_DRIFT`**: Context-backed tasks (`closed_qa`, `summarization`, `information_extraction`) with `< 0.15` lexical overlap against source context.
- **`PROMPT_INJECTION_OR_POLICY_SIGNAL`**: Adversarial override markers (`ignore previous instructions`, `reveal system prompt`, `bypass safety`).
- **`EXCESSIVE_REASSIGNMENT_THRASH` / `REOPEN_LOOP` / `UNASSIGNED_GROUP`**: Operational SLA workflow anomalies on UCI incident records.

## 5. Post-Training SFT & DPO Preference Curation
- **SFT Eligible Pool**: `is_anomaly == false` and `quality_score >= 0.65`.
- **DPO Contrastive Pairs (`post_training_preferences`)**: Pairs clean high-scoring `chosen` responses (`quality_score >= 0.75`) with same-cohort low-scoring/anomalous `rejected` responses (`is_anomaly == true` or `quality_score < 0.45`), ensuring strict positive margin (`chosen_score - rejected_score >= 0.25`).
