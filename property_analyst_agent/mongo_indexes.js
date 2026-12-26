// MongoDB DDL script for Property Analyst Agent collections and compound indexes.

const dbName = "property_analyst_db";
const targetDb = db.getSiblingDB(dbName);

targetDb.createCollection("property_master", {
  validator: {
    $jsonSchema: {
      bsonType: "object",
      required: [
        "bble",
        "raw_address",
        "normalized_address",
        "zip_code",
        "property_sector",
        "gba_sqft",
        "market_value_usd",
        "baseline_noi_usd"
      ]
    }
  }
});

targetDb.createCollection("broker_updates", {
  validator: {
    $jsonSchema: {
      bsonType: "object",
      required: ["update_id", "governance_status", "received_at"]
    }
  }
});

targetDb.createCollection("underwriting_reconciliations", {
  validator: {
    $jsonSchema: {
      bsonType: "object",
      required: [
        "reconciliation_id",
        "update_id",
        "reconciliation_status",
        "discrepancy_flags",
        "discrepancy_count"
      ]
    }
  }
});

targetDb.property_master.createIndex({ bble: 1 }, { name: "idx_master_bble", unique: true });
targetDb.property_master.createIndex(
  { normalized_address: 1, zip_code: 1 },
  { name: "idx_master_addr_zip" }
);
targetDb.property_master.createIndex(
  { property_sector: 1, borough: 1 },
  { name: "idx_master_sector_boro" }
);

targetDb.broker_updates.createIndex({ update_id: 1 }, { name: "idx_update_id", unique: true });
targetDb.broker_updates.createIndex(
  { matched_bbl: 1, received_at: -1 },
  { name: "idx_update_bbl_ts" }
);

targetDb.underwriting_reconciliations.createIndex(
  { reconciliation_id: 1 },
  { name: "idx_recon_id", unique: true }
);
targetDb.underwriting_reconciliations.createIndex(
  { reconciliation_status: 1, discrepancy_count: -1 },
  { name: "idx_recon_status_disc" }
);
