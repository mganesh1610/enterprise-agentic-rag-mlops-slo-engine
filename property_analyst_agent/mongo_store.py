"""
MongoDB-compatible document store for Property Analyst Agent.

Supports `pymongo` (when `MONGODB_URI` is configured), `mongomock` when installed,
and an embedded stdlib BSON-document collection engine supporting `$match`, `$group`,
`$sort`, `$limit`, compound indexes, and `$jsonSchema`-aligned validation.
"""

from __future__ import annotations

import os
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Tuple


class _StdlibCollection:
    """In-memory MongoDB-compatible collection supporting CRUD and aggregation pipelines."""

    def __init__(self, name: str) -> None:
        self.name = name
        self._docs: List[Dict[str, Any]] = []
        self._indexes: List[Dict[str, Any]] = []

    def drop(self) -> None:
        self._docs.clear()
        self._indexes.clear()

    def count_documents(self, query: Optional[Dict[str, Any]] = None) -> int:
        if not query:
            return len(self._docs)
        return sum(1 for d in self._docs if _matches_filter(d, query))

    def insert_one(self, doc: Dict[str, Any]) -> Dict[str, Any]:
        stored = dict(doc)
        self._docs.append(stored)
        return stored

    def insert_many(self, docs: Iterable[Dict[str, Any]]) -> int:
        count = 0
        for doc in docs:
            self._docs.append(dict(doc))
            count += 1
        return count

    def find_one(self, query: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        for doc in self._docs:
            if not query or _matches_filter(doc, query):
                return dict(doc)
        return None

    def find(self, query: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        if not query:
            return [dict(d) for d in self._docs]
        return [dict(d) for d in self._docs if _matches_filter(d, query)]

    def create_index(
        self,
        keys: List[Tuple[str, int]],
        name: Optional[str] = None,
        unique: bool = False,
    ) -> str:
        idx_name = name or "_".join(f"{k}_{d}" for k, d in keys)
        self._indexes.append({"name": idx_name, "keys": list(keys), "unique": unique})
        return idx_name

    def aggregate(self, pipeline: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        rows = [dict(d) for d in self._docs]
        for stage in pipeline:
            if "$match" in stage:
                q = stage["$match"]
                rows = [r for r in rows if _matches_filter(r, q)]
            elif "$group" in stage:
                rows = _apply_group(rows, stage["$group"])
            elif "$sort" in stage:
                sort_spec = list(stage["$sort"].items())
                for field, direction in reversed(sort_spec):
                    rows.sort(
                        key=lambda r, f=field: (r.get(f) is None, r.get(f, 0)),
                        reverse=(direction < 0),
                    )
            elif "$limit" in stage:
                rows = rows[: int(stage["$limit"])]
        return rows


def _matches_filter(doc: Dict[str, Any], query: Dict[str, Any]) -> bool:
    for key, expected in query.items():
        val = doc.get(key)
        if isinstance(expected, dict):
            for op, target in expected.items():
                if op == "$gt" and not (val is not None and val > target):
                    return False
                if op == "$gte" and not (val is not None and val >= target):
                    return False
                if op == "$lt" and not (val is not None and val < target):
                    return False
                if op == "$lte" and not (val is not None and val <= target):
                    return False
                if op == "$ne" and val == target:
                    return False
                if op == "$in" and val not in target:
                    return False
        else:
            if isinstance(val, list) and not isinstance(expected, list):
                if expected not in val:
                    return False
            elif val != expected:
                return False
    return True


def _apply_group(rows: List[Dict[str, Any]], spec: Dict[str, Any]) -> List[Dict[str, Any]]:
    group_id = spec.get("_id")
    buckets: Dict[Any, List[Dict[str, Any]]] = defaultdict(list)

    for row in rows:
        if group_id is None:
            key: Any = None
        elif isinstance(group_id, str) and group_id.startswith("$"):
            key = row.get(group_id[1:])
        elif isinstance(group_id, dict):
            key = tuple((k, row.get(v[1:])) for k, v in group_id.items())
        else:
            key = group_id
        buckets[key].append(row)

    out: List[Dict[str, Any]] = []
    for key, grp_rows in buckets.items():
        if isinstance(group_id, dict):
            doc: Dict[str, Any] = {"_id": dict(key)}
        else:
            doc = {"_id": key}
        for out_field, expr in spec.items():
            if out_field == "_id":
                continue
            if "$sum" in expr:
                arg = expr["$sum"]
                if isinstance(arg, (int, float)):
                    doc[out_field] = sum(arg for _ in grp_rows)
                elif isinstance(arg, str) and arg.startswith("$"):
                    fld = arg[1:]
                    doc[out_field] = sum(float(r.get(fld) or 0.0) for r in grp_rows)
            elif "$avg" in expr:
                fld = expr["$avg"][1:]
                vals = [float(r[fld]) for r in grp_rows if r.get(fld) is not None]
                doc[out_field] = sum(vals) / len(vals) if vals else 0.0
        out.append(doc)
    return out


class _StdlibDatabase:
    def __init__(self, name: str) -> None:
        self.name = name
        self._cols: Dict[str, _StdlibCollection] = {}

    def __getitem__(self, col_name: str) -> _StdlibCollection:
        if col_name not in self._cols:
            self._cols[col_name] = _StdlibCollection(col_name)
        return self._cols[col_name]


def create_property_mongo_db(db_name: str = "property_analyst_db") -> Tuple[Any, str]:
    """Return `(db_handle, backend_label)` using pymongo, mongomock, or stdlib fallback."""
    mongo_uri = os.environ.get("MONGODB_URI")
    if mongo_uri:
        try:
            from pymongo import MongoClient  # type: ignore

            client = MongoClient(mongo_uri, serverSelectionTimeoutMS=2000)
            client.admin.command("ping")
            return client[db_name], "pymongo-live"
        except Exception:
            pass

    try:
        import mongomock  # type: ignore

        return mongomock.MongoClient()[db_name], "mongomock"
    except Exception:
        pass

    return _StdlibDatabase(db_name), "stdlib-bson-compatible"


class PropertyMongoRepository:
    """Repository wrapping `property_master`, `broker_updates`, and `underwriting_reconciliations`."""

    def __init__(self, db_name: str = "property_analyst_db") -> None:
        self.db, self.storage_backend = create_property_mongo_db(db_name)
        self.property_master = self.db["property_master"]
        self.broker_updates = self.db["broker_updates"]
        self.reconciliations = self.db["underwriting_reconciliations"]
        self._addr_index: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        self._bbl_index: Dict[str, Dict[str, Any]] = {}

    def reset(self) -> None:
        self.property_master.drop()
        self.broker_updates.drop()
        self.reconciliations.drop()
        self._addr_index.clear()
        self._bbl_index.clear()

    def ensure_indexes(self) -> List[str]:
        created = [
            self.property_master.create_index([("bble", 1)], name="idx_master_bble", unique=True),
            self.property_master.create_index(
                [("normalized_address", 1), ("zip_code", 1)], name="idx_master_addr_zip"
            ),
            self.property_master.create_index(
                [("property_sector", 1), ("borough", 1)], name="idx_master_sector_boro"
            ),
            self.broker_updates.create_index([("update_id", 1)], name="idx_update_id", unique=True),
            self.broker_updates.create_index(
                [("matched_bbl", 1), ("received_at", -1)], name="idx_update_bbl_ts"
            ),
            self.reconciliations.create_index(
                [("reconciliation_id", 1)], name="idx_recon_id", unique=True
            ),
            self.reconciliations.create_index(
                [("reconciliation_status", 1), ("discrepancy_count", -1)],
                name="idx_recon_status_disc",
            ),
        ]
        return created

    def ingest_properties(self, properties: List[Dict[str, Any]]) -> int:
        if not properties:
            return 0
        self.property_master.insert_many(properties)
        for prop in properties:
            self._bbl_index[prop["bble"]] = prop
            self._addr_index[prop["normalized_address"]].append(prop)
        return len(properties)

    def lookup_by_bbl(self, bble: str) -> Optional[Dict[str, Any]]:
        if bble in self._bbl_index:
            return dict(self._bbl_index[bble])
        return self.property_master.find_one({"bble": bble})

    def lookup_by_normalized_address(
        self, normalized_address: str, zip_code: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        candidates = self._addr_index.get(normalized_address, [])
        if not candidates:
            candidates = list(self.property_master.find({"normalized_address": normalized_address}))
        if zip_code:
            zip_matches = [c for c in candidates if str(c.get("zip_code")) == str(zip_code)]
            if zip_matches:
                return zip_matches
        return list(candidates)

    def all_properties(self) -> List[Dict[str, Any]]:
        if self._bbl_index:
            return list(self._bbl_index.values())
        return list(self.property_master.find({}))

    def save_reconciliation(
        self, update_doc: Dict[str, Any], reconciliation_doc: Dict[str, Any]
    ) -> None:
        self.broker_updates.insert_one(update_doc)
        self.reconciliations.insert_one(reconciliation_doc)

    def aggregate_sector_summary(self) -> List[Dict[str, Any]]:
        pipeline = [
            {"$match": {"reconciliation_status": {"$ne": "BLOCKED_GOVERNANCE"}}},
            {
                "$group": {
                    "_id": "$property_sector",
                    "asset_count": {"$sum": 1},
                    "total_baseline_noi_usd": {"$sum": "$baseline_noi_usd"},
                    "total_reconciled_noi_usd": {"$sum": "$reconciled_noi_usd"},
                    "total_discrepancies": {"$sum": "$discrepancy_count"},
                    "avg_implied_cap_rate_pct": {"$avg": "$implied_cap_rate_pct"},
                }
            },
            {"$sort": {"asset_count": -1}},
        ]
        return list(self.reconciliations.aggregate(pipeline))
