// MongoDB Collection Validators & Compound Indexes for LLM Evaluation & Post-Training Pipeline
// Execute via: mongosh "<MONGODB_URI>" mongodb_eval_post_training_pipeline/mongo_indexes.js

const dbName = "enterprise_ai_eval";
const targetDb = db.getSiblingDB(dbName);

// 1. Unified Heterogeneous Evaluation Documents Collection
if (!targetDb.getCollectionNames().includes("eval_documents")) {
  targetDb.createCollection("eval_documents", {
    validator: {
      $jsonSchema: {
        bsonType: "object",
        required: [
          "doc_id",
          "source_system",
          "cohort",
          "severity_tier",
          "quality_score",
          "is_anomaly",
          "eval_passed",
          "post_training_eligible",
          "simulated_latency_ms"
        ],
        properties: {
          doc_id: { bsonType: "string" },
          source_system: { enum: ["dolly_15k_llm_eval", "uci_incident_triage"] },
          cohort: { bsonType: "string" },
          severity_tier: { bsonType: "string" },
          quality_score: { bsonType: ["double", "int"], minimum: 0.0, maximum: 1.0 },
          grounding_overlap_score: { bsonType: ["double", "null"] },
          is_anomaly: { bsonType: "bool" },
          anomaly_flags: { bsonType: "array", items: { bsonType: "string" } },
          eval_passed: { bsonType: "bool" },
          post_training_eligible: { bsonType: "bool" },
          simulated_latency_ms: { bsonType: ["double", "int"], minimum: 0.0 }
        }
      }
    }
  });
}

targetDb.eval_documents.createIndex(
  { doc_id: 1 },
  { unique: true, name: "uniq_doc_id" }
);
targetDb.eval_documents.createIndex(
  { source_system: 1, cohort: 1, eval_passed: 1 },
  { name: "idx_source_cohort_passed" }
);
targetDb.eval_documents.createIndex(
  { is_anomaly: 1, quality_score: -1 },
  { name: "idx_anomaly_quality" }
);
targetDb.eval_documents.createIndex(
  { post_training_eligible: 1, cohort: 1 },
  { name: "idx_post_training_eligible" }
);

// 2. Curated Post-Training SFT & DPO Preference Pairs Collection
if (!targetDb.getCollectionNames().includes("post_training_preferences")) {
  targetDb.createCollection("post_training_preferences");
}
targetDb.post_training_preferences.createIndex(
  { cohort: 1, pair_margin: -1 },
  { name: "idx_cohort_pair_margin" }
);

// 3. Cohort Telemetry Snapshots Collection
if (!targetDb.getCollectionNames().includes("cohort_telemetry_snapshots")) {
  targetDb.createCollection("cohort_telemetry_snapshots");
}
targetDb.cohort_telemetry_snapshots.createIndex(
  { run_id: 1, cohort: 1 },
  { name: "idx_run_cohort" }
);
