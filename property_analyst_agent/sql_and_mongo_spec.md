# MongoDB & Relational SQL Schema Specification

## 1. MongoDB Collections & Compound Indexes
- **`property_master`** (5,000 SHA-256-verified NYC Tax Class 2 & 4 properties):
  - `idx_master_bble`: `{ bble: 1 }` (`unique: true`)
  - `idx_master_addr_zip`: `{ normalized_address: 1, zip_code: 1 }`
  - `idx_master_sector_boro`: `{ property_sector: 1, borough: 1 }`
- **`broker_updates`** (extracted broker email payloads & governance status):
  - `idx_update_id`: `{ update_id: 1 }` (`unique: true`)
  - `idx_update_bbl_ts`: `{ matched_bbl: 1, received_at: -1 }`
- **`underwriting_reconciliations`** (reconciled NOI, cap rate, and discrepancy audit records):
  - `idx_recon_id`: `{ reconciliation_id: 1 }` (`unique: true`)
  - `idx_recon_status_disc`: `{ reconciliation_status: 1, discrepancy_count: -1 }`

Machine-readable `$jsonSchema` definitions live in `schema.json` and `mongo_indexes.js`.

## 2. MongoDB Sector Aggregation Pipeline
```javascript
db.underwriting_reconciliations.aggregate([
  { $match: { reconciliation_status: { $ne: "BLOCKED_GOVERNANCE" } } },
  {
    $group: {
      _id: "$property_sector",
      asset_count: { $sum: 1 },
      total_baseline_noi_usd: { $sum: "$baseline_noi_usd" },
      total_reconciled_noi_usd: { $sum: "$reconciled_noi_usd" },
      total_discrepancies: { $sum: "$discrepancy_count" },
      avg_implied_cap_rate_pct: { $avg: "$implied_cap_rate_pct" }
    }
  },
  { $sort: { asset_count: -1 } }
]);
```

## 3. Relational SQL Warehouse Parity DDL
```sql
CREATE TABLE IF NOT EXISTS property_master (
    bble VARCHAR(10) PRIMARY KEY,
    raw_address VARCHAR(255) NOT NULL,
    normalized_address VARCHAR(255) NOT NULL,
    zip_code VARCHAR(10) NOT NULL,
    borough VARCHAR(32) NOT NULL,
    property_sector VARCHAR(32) NOT NULL,
    gba_sqft DOUBLE PRECISION NOT NULL,
    market_value_usd DOUBLE PRECISION NOT NULL,
    baseline_rent_psf DOUBLE PRECISION NOT NULL,
    baseline_occ_pct DOUBLE PRECISION NOT NULL,
    baseline_noi_usd DOUBLE PRECISION NOT NULL
);

CREATE INDEX idx_sql_master_addr_zip ON property_master (normalized_address, zip_code);

CREATE TABLE IF NOT EXISTS underwriting_reconciliations (
    reconciliation_id VARCHAR(32) PRIMARY KEY,
    update_id VARCHAR(32) NOT NULL,
    matched_bbl VARCHAR(10) REFERENCES property_master(bble),
    reconciliation_status VARCHAR(40) NOT NULL,
    discrepancy_count INTEGER NOT NULL,
    baseline_noi_usd DOUBLE PRECISION NOT NULL,
    reconciled_noi_usd DOUBLE PRECISION NOT NULL,
    implied_cap_rate_pct DOUBLE PRECISION NOT NULL
);
```

## 4. Discrepancy Reconciliation Rules
| Flag | Trigger Condition | Underwriting Action |
| :--- | :--- | :--- |
| `ASKING_RENT_VARIANCE` | `\|broker_rent - baseline_rent\| / baseline_rent > 5%` | Recalculate EGI & NOI using broker asking rent and flag variance |
| `OCCUPANCY_DISCREPANCY` | `\|broker_occ - baseline_occ\| >= 3.0 pp` | Adjust occupancy assumption and record NOI delta |
| `SQFT_MISMATCH` | `\|reported_sqft - gba_sqft\| / gba_sqft > 5%` | Preserve authoritative master GBA while flagging broker sqft discrepancy |
| `PROPERTY_CLASS_CONFLICT` | `extracted_sector != master_sector` | Retain authoritative master sector and escalate classification review |
| `UNMATCHED_ADDRESS` | Similarity `< 0.80` or house number mismatch | Route to `REVIEW_UNMATCHED` without mutating master underwriting |
| `PROMPT_INJECTION_BLOCKED` | Adversarial instruction marker matched at intake | Block at Node 1 (`403`), bypass matching & underwriting mutation |
