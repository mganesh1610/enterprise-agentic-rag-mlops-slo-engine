/**
 * TypeScript Observability & Evaluation Telemetry Contract
 * Mirrors the FastAPI / MongoEvalTelemetryRouter JSON responses for
 * cohort slicing, grounded citation quality, bad-actor filtering, and post-training readiness.
 */

export type SourceSystem = "dolly_15k_llm_eval" | "uci_incident_triage";

export type AnomalyFlag =
  | "DUPLICATE_INSTRUCTION"
  | "LOW_EFFORT_SHORT_RESPONSE"
  | "UNGROUNDED_CONTEXT_DRIFT"
  | "PROMPT_INJECTION_OR_POLICY_SIGNAL"
  | "EXTREME_LENGTH_OUTLIER"
  | "EXCESSIVE_REASSIGNMENT_THRASH"
  | "REOPEN_LOOP"
  | "UNASSIGNED_GROUP";

export interface CohortMetricRow {
  source_system: SourceSystem;
  cohort: string;
  total_docs: number;
  passed_docs: number;
  anomaly_docs: number;
  post_training_docs: number;
  pass_rate_pct: number;
  anomaly_rate_pct: number;
  post_training_yield_pct: number;
  avg_quality_score: number;
  avg_grounding_score: number | null;
  p50_latency_ms: number;
  p95_latency_ms: number;
}

export interface AnomalyBreakdownItem {
  anomaly_flag: AnomalyFlag | string;
  affected_docs: number;
  share_of_anomalies_pct: number;
}

export interface PostTrainingReadinessSummary {
  total_unified_documents: number;
  sft_eligible_documents: number;
  sft_yield_pct: number;
  dpo_contrastive_pairs_curated: number;
  mean_dpo_quality_margin: number;
  filtered_anomaly_documents: number;
  anomaly_filter_rate_pct: number;
}

export interface GroundedRetrievalEvaluation {
  evaluated_queries: number;
  corpus_size: number;
  recall_at_1: number;
  recall_at_4: number;
  mean_citation_overlap: number;
}

export interface EvalTelemetryDashboardPayload {
  module: "mongodb_eval_post_training_pipeline";
  storage_backend: "pymongo_live" | "mongomock" | "stdlib_mongo_fallback";
  cohorts: CohortMetricRow[];
  anomaly_breakdown: AnomalyBreakdownItem[];
  post_training_readiness: PostTrainingReadinessSummary;
  grounded_retrieval_eval: GroundedRetrievalEvaluation;
}

export interface EvalTelemetryApiEndpoints {
  getCohorts: "/v1/eval/cohorts";
  getPostTrainingReadiness: "/v1/eval/post-training-readiness";
  getAnomalies: "/v1/eval/anomalies";
  postIngestEvalRecord: "/v1/eval/ingest";
}
