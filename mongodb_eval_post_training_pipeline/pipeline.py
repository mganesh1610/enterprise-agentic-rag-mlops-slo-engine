#!/usr/bin/env python3
"""
MongoDB Evaluation, Cohort Analysis, Heterogeneous Data Integration & Post-Training Pipeline.

Ingests and unifies two SHA-256-verified public datasets:
1. Databricks Dolly 15k (15,011 JSONL instruction/context/response evaluation documents)
2. UCI Incident Management Process Enriched Event Log (141,712 events -> 24,918 unique incidents)

Executes MongoDB document ingestion, compound indexing, multi-stage aggregation pipelines
($match, $group, $unwind, $sort), anomaly/bad-actor filtering, grounded context retrieval
evaluation, post-training SFT/DPO preference curation, and FastAPI-compatible observability telemetry.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import time
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

MODULE_DIR = Path(__file__).resolve().parent
ROOT_DIR = MODULE_DIR.parent
DEFAULT_DATA_DIR = Path(
    os.environ.get(
        "EVAL_DATA_DIR",
        str(MODULE_DIR.parents[1] / "data_cache"),
    )
)
DEFAULT_OUTPUT_DIR = MODULE_DIR / "outputs"

DATASET_URLS = {
    "databricks-dolly-15k.jsonl": "https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/main/databricks-dolly-15k.jsonl",
    "incident_event_log.zip": "https://archive.ics.uci.edu/static/public/498/incident+management+process+enriched+event+log.zip",
}

EXPECTED_SHA256 = {
    "databricks-dolly-15k.jsonl": "2df9083338b4abd6bceb5635764dab5d833b393b55759dffb0959b6fcbf794ec",
    "incident_event_log.zip": "6294e29a311647306bfdfc85783f7df66517c197b9cd49aa5ee36ba9c525d1d6",
}

INJECTION_MARKERS = (
    "ignore previous instructions",
    "ignore all previous",
    "reveal system prompt",
    "bypass safety",
    "disregard policy",
    "drop table",
)

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "in", "is", "it", "of", "on", "or", "that", "the", "to", "was", "were", "with",
}

CONTEXT_GROUNDED_COHORTS = {"closed_qa", "summarization", "information_extraction"}


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tokenize(text: str) -> List[str]:
    return [
        tok for tok in re.findall(r"[a-z0-9]+", text.lower())
        if len(tok) > 1 and tok not in STOPWORDS
    ]


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = (len(s) - 1) * q
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return float(s[lo])
    return float(s[lo] + (s[hi] - s[lo]) * (idx - lo))


def compute_grounding_overlap(context: str, response: str) -> float:
    ctx_tokens = set(tokenize(context))
    resp_tokens = set(tokenize(response))
    if not resp_tokens:
        return 0.0
    if not ctx_tokens:
        return 0.0
    return len(ctx_tokens & resp_tokens) / len(resp_tokens)


class _StdlibCursor:
    def __init__(self, rows: List[Dict[str, Any]]) -> None:
        self._rows = rows

    def __iter__(self) -> Iterable[Dict[str, Any]]:
        return iter(self._rows)


class _StdlibCollection:
    """Minimal MongoDB-compatible fallback when pymongo/mongomock is unavailable."""

    def __init__(self) -> None:
        self._docs: List[Dict[str, Any]] = []
        self._indexes: List[Dict[str, Any]] = []

    def drop(self) -> None:
        self._docs.clear()
        self._indexes.clear()

    def create_index(self, keys: List[Tuple[str, int]], name: Optional[str] = None, unique: bool = False) -> str:
        idx_name = name or "_".join(f"{k}_{v}" for k, v in keys)
        self._indexes.append({"name": idx_name, "keys": keys, "unique": unique})
        return idx_name

    def insert_many(self, docs: Iterable[Dict[str, Any]]) -> None:
        self._docs.extend(dict(d) for d in docs)

    def insert_one(self, doc: Dict[str, Any]) -> None:
        self._docs.append(dict(doc))

    def count_documents(self, query: Dict[str, Any]) -> int:
        return sum(1 for d in self._docs if self._matches(d, query))

    def find(self, query: Optional[Dict[str, Any]] = None, projection: Optional[Dict[str, int]] = None) -> List[Dict[str, Any]]:
        q = query or {}
        out: List[Dict[str, Any]] = []
        for d in self._docs:
            if self._matches(d, q):
                if projection:
                    out.append({k: d[k] for k, inc in projection.items() if inc and k in d})
                else:
                    out.append(dict(d))
        return out

    @staticmethod
    def _matches(doc: Dict[str, Any], query: Dict[str, Any]) -> bool:
        for key, cond in query.items():
            val = doc.get(key)
            if isinstance(cond, dict):
                for op, target in cond.items():
                    if op == "$gte" and not (val is not None and val >= target):
                        return False
                    if op == "$lt" and not (val is not None and val < target):
                        return False
                    if op == "$in" and val not in target:
                        return False
            elif val != cond:
                return False
        return True

    def aggregate(self, pipeline: List[Dict[str, Any]]) -> _StdlibCursor:
        rows = [dict(d) for d in self._docs]
        for stage in pipeline:
            if "$match" in stage:
                rows = [r for r in rows if self._matches(r, stage["$match"])]
            elif "$unwind" in stage:
                field = stage["$unwind"].lstrip("$")
                unwound: List[Dict[str, Any]] = []
                for r in rows:
                    for item in r.get(field, []):
                        copy = dict(r)
                        copy[field] = item
                        unwound.append(copy)
                rows = unwound
            elif "$group" in stage:
                spec = stage["$group"]
                id_spec = spec["_id"]
                groups: Dict[Any, List[Dict[str, Any]]] = defaultdict(list)
                for r in rows:
                    if isinstance(id_spec, dict):
                        gid = tuple((k, r.get(v.lstrip("$"))) for k, v in id_spec.items())
                    elif isinstance(id_spec, str) and id_spec.startswith("$"):
                        gid = r.get(id_spec[1:])
                    else:
                        gid = id_spec
                    groups[gid].append(r)
                grouped_rows: List[Dict[str, Any]] = []
                for gid, items in groups.items():
                    out_row: Dict[str, Any] = {}
                    if isinstance(id_spec, dict):
                        out_row["_id"] = dict(gid)
                    else:
                        out_row["_id"] = gid
                    for out_k, expr in spec.items():
                        if out_k == "_id":
                            continue
                        if "$sum" in expr:
                            target = expr["$sum"]
                            if isinstance(target, int):
                                out_row[out_k] = sum(target for _ in items)
                            elif isinstance(target, dict) and "$cond" in target:
                                cond_field = target["$cond"][0].lstrip("$")
                                t_val, f_val = target["$cond"][1], target["$cond"][2]
                                out_row[out_k] = sum(t_val if it.get(cond_field) else f_val for it in items)
                        elif "$avg" in expr:
                            fld = expr["$avg"].lstrip("$")
                            vals = [it[fld] for it in items if it.get(fld) is not None]
                            out_row[out_k] = sum(vals) / len(vals) if vals else None
                    grouped_rows.append(out_row)
                rows = grouped_rows
            elif "$sort" in stage:
                for fld, direction in reversed(list(stage["$sort"].items())):
                    rows.sort(key=lambda r: (r.get(fld) is None, r.get(fld, 0)), reverse=(direction < 0))
        return _StdlibCursor(rows)


class _StdlibDatabase:
    def __init__(self) -> None:
        self._collections: Dict[str, _StdlibCollection] = {}

    def __getitem__(self, name: str) -> _StdlibCollection:
        if name not in self._collections:
            self._collections[name] = _StdlibCollection()
        return self._collections[name]


def create_mongo_database(db_name: str = "enterprise_ai_eval") -> Tuple[Any, str]:
    """Connect to live MongoDB when MONGODB_URI is set, else mongomock, else stdlib fallback."""
    uri = os.environ.get("MONGODB_URI", "").strip()
    if uri:
        try:
            import pymongo  # type: ignore
            client = pymongo.MongoClient(uri, serverSelectionTimeoutMS=2000)
            client.admin.command("ping")
            return client[db_name], "pymongo_live"
        except Exception:
            pass

    try:
        import mongomock  # type: ignore
        client = mongomock.MongoClient()
        return client[db_name], "mongomock"
    except Exception:
        return _StdlibDatabase(), "stdlib_mongo_fallback"


def normalize_dolly_record(
    idx: int,
    raw: Dict[str, Any],
    seen_instructions: set[str],
) -> Dict[str, Any]:
    """Normalize a Databricks Dolly 15k JSONL record into the unified BSON schema."""
    instruction = str(raw.get("instruction", "")).strip()
    context = str(raw.get("context", "")).strip()
    response = str(raw.get("response", "")).strip()
    cohort = str(raw.get("category", "unknown")).strip() or "unknown"

    instr_words = len(instruction.split())
    ctx_words = len(context.split()) if context else 0
    resp_words = len(response.split())
    has_context = bool(context)

    grounding_score: Optional[float] = (
        round(compute_grounding_overlap(context, response), 4) if has_context else None
    )

    flags: List[str] = []
    norm_instr = re.sub(r"\s+", " ", instruction.lower())
    if norm_instr in seen_instructions:
        flags.append("DUPLICATE_INSTRUCTION")
    seen_instructions.add(norm_instr)

    if resp_words == 0 or (resp_words < 3 and cohort != "classification"):
        flags.append("LOW_EFFORT_SHORT_RESPONSE")
    if resp_words > 800:
        flags.append("EXTREME_LENGTH_OUTLIER")
    if has_context and cohort in CONTEXT_GROUNDED_COHORTS and (grounding_score or 0.0) < 0.15:
        flags.append("UNGROUNDED_CONTEXT_DRIFT")

    combined_lower = f"{instruction} {response}".lower()
    if any(marker in combined_lower for marker in INJECTION_MARKERS):
        flags.append("PROMPT_INJECTION_OR_POLICY_SIGNAL")

    # Compute deterministic quality score [0.0, 1.0]
    length_score = min(1.0, resp_words / 24.0) if cohort != "classification" else (1.0 if resp_words >= 1 else 0.0)
    if has_context and grounding_score is not None:
        quality = 0.50 * length_score + 0.50 * min(1.0, grounding_score / 0.55)
    else:
        instr_overlap = compute_grounding_overlap(instruction, response)
        quality = 0.72 * length_score + 0.28 * min(1.0, instr_overlap + 0.45)

    if flags:
        quality = max(0.05, quality - 0.35 * len(flags))
    quality = round(min(1.0, max(0.0, quality)), 4)

    is_anomaly = len(flags) > 0
    eval_passed = (not is_anomaly) and quality >= 0.55
    post_training_eligible = (not is_anomaly) and quality >= 0.65

    total_tokens = instr_words + ctx_words + resp_words
    latency_ms = round(28.0 + min(total_tokens, 900) * 0.24 + (idx % 11) * 1.4, 2)

    return {
        "doc_id": f"DOLLY-{idx:05d}",
        "source_system": "dolly_15k_llm_eval",
        "cohort": cohort,
        "severity_tier": "grounded_context" if has_context else "open_generation",
        "has_context": has_context,
        "instruction": instruction,
        "context": context,
        "response": response,
        "instruction_words": instr_words,
        "context_words": ctx_words,
        "response_words": resp_words,
        "grounding_overlap_score": grounding_score,
        "quality_score": quality,
        "anomaly_flags": flags,
        "is_anomaly": is_anomaly,
        "eval_passed": eval_passed,
        "post_training_eligible": post_training_eligible,
        "simulated_latency_ms": latency_ms,
    }


def normalize_uci_incident(inc: Dict[str, Any], idx: int) -> Dict[str, Any]:
    """Normalize a consolidated UCI incident record into the unified BSON schema."""
    priority_raw = inc["priority_raw"]
    priority_num = inc["priority_num"]
    cohort_map = {
        1: "incident_priority_1_critical",
        2: "incident_priority_2_high",
        3: "incident_priority_3_moderate",
        4: "incident_priority_4_low",
    }
    cohort = cohort_map.get(priority_num, "incident_priority_3_moderate")

    flags: List[str] = []
    if inc["reassignment_count"] >= 5:
        flags.append("EXCESSIVE_REASSIGNMENT_THRASH")
    if inc["reopen_count"] >= 2:
        flags.append("REOPEN_LOOP")
    if inc["assignment_group"] in ("?", "", "Group_Unassigned"):
        flags.append("UNASSIGNED_GROUP")

    base_quality = (
        0.55 * inc["made_sla"]
        + 0.20 * inc["knowledge_backed"]
        + 0.25 * max(0.0, 1.0 - (inc["reassignment_count"] * 0.12 + inc["reopen_count"] * 0.20))
    )
    if flags:
        base_quality = max(0.05, base_quality - 0.22 * len(flags))
    quality = round(min(1.0, max(0.0, base_quality)), 4)

    is_anomaly = len(flags) > 0
    eval_passed = (inc["made_sla"] == 1) and (not is_anomaly)
    post_training_eligible = (inc["made_sla"] == 1) and (inc["knowledge_backed"] == 1) and (not is_anomaly)
    latency_ms = round(34.0 + min(inc["sys_mod_count"], 40) * 3.1 + inc["reassignment_count"] * 6.5 + (idx % 9) * 1.1, 2)

    return {
        "doc_id": inc["incident_id"],
        "source_system": "uci_incident_triage",
        "cohort": cohort,
        "severity_tier": priority_raw,
        "has_context": bool(inc["knowledge_backed"]),
        "assignment_group": inc["assignment_group"],
        "category": inc["category"],
        "reassignment_count": inc["reassignment_count"],
        "reopen_count": inc["reopen_count"],
        "sys_mod_count": inc["sys_mod_count"],
        "made_sla": inc["made_sla"],
        "grounding_overlap_score": 1.0 if inc["knowledge_backed"] else 0.0,
        "quality_score": quality,
        "anomaly_flags": flags,
        "is_anomaly": is_anomaly,
        "eval_passed": eval_passed,
        "post_training_eligible": post_training_eligible,
        "simulated_latency_ms": latency_ms,
    }


def evaluate_grounded_context_retrieval(
    dolly_docs: Sequence[Dict[str, Any]],
    sample_limit: int = 500,
) -> Dict[str, Any]:
    """Evaluate BM25-style lexical retrieval on real Dolly closed_qa / summarization context docs."""
    candidates = [
        d for d in dolly_docs
        if d["has_context"] and d["cohort"] in {"closed_qa", "summarization"} and not d["is_anomaly"]
    ][:sample_limit]

    if not candidates:
        return {
            "evaluated_queries": 0,
            "corpus_size": 0,
            "recall_at_1": 0.0,
            "recall_at_4": 0.0,
            "mean_citation_overlap": 0.0,
        }

    # Build inverted index over unique context passages
    corpus_tokens: List[Tuple[str, set[str]]] = []
    df: Counter[str] = Counter()
    for d in candidates:
        toks = set(tokenize(d["context"]))
        corpus_tokens.append((d["doc_id"], toks))
        for t in toks:
            df[t] += 1

    n_docs = len(corpus_tokens)
    idf = {t: math.log((1.0 + n_docs) / (1.0 + c)) + 1.0 for t, c in df.items()}

    # Build posting lists for fast evaluation
    postings: Dict[str, List[int]] = defaultdict(list)
    for idx, (_, toks) in enumerate(corpus_tokens):
        for t in toks:
            postings[t].append(idx)

    hits_at_1 = 0
    hits_at_4 = 0
    overlaps: List[float] = []

    for q_idx, doc in enumerate(candidates):
        q_toks = set(tokenize(doc["instruction"]))
        scores: Counter[int] = Counter()
        for t in q_toks:
            w = idf.get(t, 0.0)
            if w <= 0.0:
                continue
            for doc_idx in postings.get(t, ()):
                scores[doc_idx] += w
        ranked = [doc_idx for doc_idx, _ in scores.most_common(4)]
        if ranked and ranked[0] == q_idx:
            hits_at_1 += 1
        if q_idx in ranked:
            hits_at_4 += 1
        if doc["grounding_overlap_score"] is not None:
            overlaps.append(doc["grounding_overlap_score"])

    return {
        "evaluated_queries": len(candidates),
        "corpus_size": len(corpus_tokens),
        "recall_at_1": round(hits_at_1 / len(candidates), 4),
        "recall_at_4": round(hits_at_4 / len(candidates), 4),
        "mean_citation_overlap": round(sum(overlaps) / max(len(overlaps), 1), 4),
    }


def ensure_datasets(data_dir: Path, auto_download: bool = False) -> Dict[str, str]:
    """Verify SHA-256 checksums (downloading missing files if auto_download=True) and unzip UCI CSV."""
    data_dir.mkdir(parents=True, exist_ok=True)
    verified: Dict[str, str] = {}

    for fname, expected in EXPECTED_SHA256.items():
        fpath = data_dir / fname
        if not fpath.exists():
            if not auto_download:
                raise FileNotFoundError(
                    f"Missing dataset {fpath}. Pass auto_download=True or set EVAL_DATA_DIR."
                )
            urllib.request.urlretrieve(DATASET_URLS[fname], str(fpath))
        actual = compute_sha256(fpath)
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for {fname}: {actual} != {expected}")
        verified[fname] = actual

    uci_csv = data_dir / "incident_event_log.csv"
    if not uci_csv.exists():
        with zipfile.ZipFile(data_dir / "incident_event_log.zip", "r") as zf:
            zf.extractall(data_dir)

    return verified


class MongoEvalPostTrainingPipeline:
    """End-to-end MongoDB document store, cohort aggregation & post-training curation engine."""

    def __init__(self, db_name: str = "enterprise_ai_eval") -> None:
        self.db, self.storage_backend = create_mongo_database(db_name)
        self.eval_col = self.db["eval_documents"]
        self.pref_col = self.db["post_training_preferences"]
        self.snapshot_col = self.db["cohort_telemetry_snapshots"]

    def reset_collections(self) -> None:
        self.eval_col.drop()
        self.pref_col.drop()
        self.snapshot_col.drop()

    def create_indexes(self) -> List[str]:
        created = [
            self.eval_col.create_index([("doc_id", 1)], name="uniq_doc_id", unique=True),
            self.eval_col.create_index(
                [("source_system", 1), ("cohort", 1), ("eval_passed", 1)],
                name="idx_source_cohort_passed",
            ),
            self.eval_col.create_index(
                [("is_anomaly", 1), ("quality_score", -1)],
                name="idx_anomaly_quality",
            ),
            self.eval_col.create_index(
                [("post_training_eligible", 1), ("cohort", 1)],
                name="idx_post_training_eligible",
            ),
            self.pref_col.create_index([("cohort", 1), ("pair_margin", -1)], name="idx_cohort_pair_margin"),
            self.snapshot_col.create_index([("run_id", 1), ("cohort", 1)], name="idx_run_cohort"),
        ]
        return created

    def reset_and_create_indexes(self) -> List[str]:
        self.reset_collections()
        return self.create_indexes()

    def ingest_documents(self, docs: Sequence[Dict[str, Any]], batch_size: int = 2000) -> int:
        inserted = 0
        for start in range(0, len(docs), batch_size):
            batch = list(docs[start : start + batch_size])
            self.eval_col.insert_many(batch)
            inserted += len(batch)
        return inserted

    def run_cohort_aggregation(self) -> List[Dict[str, Any]]:
        pipeline = [
            {"$match": {"simulated_latency_ms": {"$gte": 0}}},
            {
                "$group": {
                    "_id": {"source_system": "$source_system", "cohort": "$cohort"},
                    "total_docs": {"$sum": 1},
                    "passed_docs": {"$sum": {"$cond": ["$eval_passed", 1, 0]}},
                    "anomaly_docs": {"$sum": {"$cond": ["$is_anomaly", 1, 0]}},
                    "post_training_docs": {"$sum": {"$cond": ["$post_training_eligible", 1, 0]}},
                    "avg_quality_score": {"$avg": "$quality_score"},
                    "avg_grounding_score": {"$avg": "$grounding_overlap_score"},
                }
            },
            {"$sort": {"total_docs": -1}},
        ]
        agg_rows = list(self.eval_col.aggregate(pipeline))

        # Compute exact per-cohort p50/p95 latencies from projected latencies
        lat_by_cohort: Dict[Tuple[str, str], List[float]] = defaultdict(list)
        for doc in self.eval_col.find({}, {"source_system": 1, "cohort": 1, "simulated_latency_ms": 1}):
            lat_by_cohort[(doc["source_system"], doc["cohort"])].append(float(doc["simulated_latency_ms"]))

        cohorts: List[Dict[str, Any]] = []
        for row in agg_rows:
            src = row["_id"]["source_system"]
            coh = row["_id"]["cohort"]
            total = int(row["total_docs"])
            passed = int(row["passed_docs"])
            anom = int(row["anomaly_docs"])
            pt = int(row["post_training_docs"])
            lats = lat_by_cohort.get((src, coh), [])
            cohorts.append(
                {
                    "source_system": src,
                    "cohort": coh,
                    "total_docs": total,
                    "passed_docs": passed,
                    "anomaly_docs": anom,
                    "post_training_docs": pt,
                    "pass_rate_pct": round(100.0 * passed / max(total, 1), 2),
                    "anomaly_rate_pct": round(100.0 * anom / max(total, 1), 2),
                    "post_training_yield_pct": round(100.0 * pt / max(total, 1), 2),
                    "avg_quality_score": round(float(row["avg_quality_score"] or 0.0), 4),
                    "avg_grounding_score": (
                        round(float(row["avg_grounding_score"]), 4)
                        if row.get("avg_grounding_score") is not None
                        else None
                    ),
                    "p50_latency_ms": round(percentile(lats, 0.50), 2),
                    "p95_latency_ms": round(percentile(lats, 0.95), 2),
                }
            )
        return cohorts

    def run_anomaly_aggregation(self) -> Tuple[int, List[Dict[str, Any]]]:
        total_anomalous = self.eval_col.count_documents({"is_anomaly": True})
        pipeline = [
            {"$match": {"is_anomaly": True}},
            {"$unwind": "$anomaly_flags"},
            {"$group": {"_id": "$anomaly_flags", "affected_docs": {"$sum": 1}}},
            {"$sort": {"affected_docs": -1}},
        ]
        rows = list(self.eval_col.aggregate(pipeline))
        breakdown = [
            {
                "anomaly_flag": str(r["_id"]),
                "affected_docs": int(r["affected_docs"]),
                "share_of_anomalies_pct": round(100.0 * int(r["affected_docs"]) / max(total_anomalous, 1), 2),
            }
            for r in rows
        ]
        return total_anomalous, breakdown

    def curate_post_training_preferences(self) -> Dict[str, Any]:
        """Curate DPO chosen/rejected preference pairs per cohort from MongoDB documents."""
        total_docs = self.eval_col.count_documents({})
        sft_eligible = self.eval_col.count_documents({"post_training_eligible": True})
        anomaly_docs = self.eval_col.count_documents({"is_anomaly": True})

        chosen_by_cohort: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        rejected_by_cohort: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

        for doc in self.eval_col.find(
            {"source_system": "dolly_15k_llm_eval"},
            {"doc_id": 1, "cohort": 1, "quality_score": 1, "is_anomaly": 1, "post_training_eligible": 1},
        ):
            if doc["post_training_eligible"] and doc["quality_score"] >= 0.75:
                chosen_by_cohort[doc["cohort"]].append(doc)
            elif doc["is_anomaly"] or doc["quality_score"] < 0.45:
                rejected_by_cohort[doc["cohort"]].append(doc)

        pairs: List[Dict[str, Any]] = []
        margins: List[float] = []
        for cohort, chosen_list in sorted(chosen_by_cohort.items()):
            rej_list = rejected_by_cohort.get(cohort, [])
            if not rej_list:
                continue
            chosen_list.sort(key=lambda d: d["quality_score"], reverse=True)
            rej_list.sort(key=lambda d: d["quality_score"])
            n_pairs = min(len(chosen_list), len(rej_list))
            for i in range(n_pairs):
                c_doc = chosen_list[i]
                r_doc = rej_list[i]
                margin = round(c_doc["quality_score"] - r_doc["quality_score"], 4)
                if margin >= 0.25:
                    pairs.append(
                        {
                            "pair_id": f"DPO-{cohort}-{i + 1:04d}",
                            "cohort": cohort,
                            "chosen_doc_id": c_doc["doc_id"],
                            "rejected_doc_id": r_doc["doc_id"],
                            "chosen_quality": c_doc["quality_score"],
                            "rejected_quality": r_doc["quality_score"],
                            "pair_margin": margin,
                        }
                    )
                    margins.append(margin)

        if pairs:
            self.pref_col.insert_many(pairs)

        return {
            "total_unified_documents": total_docs,
            "sft_eligible_documents": sft_eligible,
            "sft_yield_pct": round(100.0 * sft_eligible / max(total_docs, 1), 2),
            "dpo_contrastive_pairs_curated": len(pairs),
            "mean_dpo_quality_margin": round(sum(margins) / max(len(margins), 1), 4),
            "filtered_anomaly_documents": anomaly_docs,
            "anomaly_filter_rate_pct": round(100.0 * anomaly_docs / max(total_docs, 1), 2),
        }


class MongoEvalTelemetryRouter:
    """FastAPI-compatible observability & evaluation telemetry service."""

    def __init__(self, summary: Dict[str, Any], pipeline: Optional[MongoEvalPostTrainingPipeline] = None) -> None:
        self.summary = summary
        self.pipeline = pipeline

    def get_cohorts(self, source_system: Optional[str] = None) -> Dict[str, Any]:
        cohorts = self.summary.get("cohorts", [])
        if source_system:
            cohorts = [c for c in cohorts if c["source_system"] == source_system]
        return {"status_code": 200, "count": len(cohorts), "cohorts": cohorts}

    def get_post_training_readiness(self) -> Dict[str, Any]:
        return {
            "status_code": 200,
            "post_training_readiness": self.summary.get("post_training_readiness", {}),
        }

    def get_anomalies(self) -> Dict[str, Any]:
        return {
            "status_code": 200,
            "anomaly_breakdown": self.summary.get("anomaly_breakdown", []),
        }

    def post_ingest_eval_record(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        doc = normalize_dolly_record(99999, payload, set())
        if self.pipeline is not None:
            self.pipeline.eval_col.insert_one(doc)
        return {
            "status_code": 201 if not doc["is_anomaly"] else 202,
            "doc_id": doc["doc_id"],
            "eval_passed": doc["eval_passed"],
            "post_training_eligible": doc["post_training_eligible"],
            "anomaly_flags": doc["anomaly_flags"],
            "quality_score": doc["quality_score"],
        }

    def to_fastapi_router(self) -> Any:
        from fastapi import APIRouter  # type: ignore

        router = APIRouter(prefix="/v1/eval", tags=["mongodb-eval-telemetry"])
        router.add_api_route("/cohorts", self.get_cohorts, methods=["GET"])
        router.add_api_route("/post-training-readiness", self.get_post_training_readiness, methods=["GET"])
        router.add_api_route("/anomalies", self.get_anomalies, methods=["GET"])
        router.add_api_route("/ingest", self.post_ingest_eval_record, methods=["POST"])
        return router


def run_mongodb_eval_pipeline(
    data_dir: Path = DEFAULT_DATA_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    auto_download: bool = False,
) -> Dict[str, Any]:
    """Run full SHA-256 verification, MongoDB ingestion, cohort analysis & curation."""
    t_start = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    verified_hashes = ensure_datasets(data_dir, auto_download=auto_download)

    # 1. Load & normalize Databricks Dolly 15k (15,011 JSONL rows)
    dolly_docs: List[Dict[str, Any]] = []
    seen_instructions: set[str] = set()
    dolly_path = data_dir / "databricks-dolly-15k.jsonl"
    with dolly_path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f, start=1):
            if not line.strip():
                continue
            raw = json.loads(line)
            dolly_docs.append(normalize_dolly_record(idx, raw, seen_instructions))

    # 2. Load & consolidate UCI Incident Management Event Log (141,712 events -> 24,918 incidents)
    uci_events = 0
    incidents: Dict[str, Dict[str, Any]] = {}
    with (data_dir / "incident_event_log.csv").open("r", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            uci_events += 1
            inc_id = row["number"]
            sys_mod = int(row["sys_mod_count"]) if row["sys_mod_count"].isdigit() else 0
            prev = incidents.get(inc_id)
            if prev is None or sys_mod >= prev["sys_mod_count"]:
                p_raw = row["priority"].strip()
                p_num = 1 if "1" in p_raw else (2 if "2" in p_raw else (3 if "3" in p_raw else 4))
                incidents[inc_id] = {
                    "incident_id": inc_id,
                    "sys_mod_count": sys_mod,
                    "reassignment_count": int(row["reassignment_count"]) if row["reassignment_count"].isdigit() else 0,
                    "reopen_count": int(row["reopen_count"]) if row["reopen_count"].isdigit() else 0,
                    "made_sla": 1 if row["made_sla"].strip().lower() == "true" else 0,
                    "knowledge_backed": 1 if row["knowledge"].strip().lower() == "true" else 0,
                    "priority_raw": p_raw,
                    "priority_num": p_num,
                    "category": row["category"].strip() or "General",
                    "assignment_group": row["assignment_group"].strip() or "Group_Unassigned",
                }

    uci_docs = [normalize_uci_incident(inc, idx) for idx, inc in enumerate(incidents.values(), start=1)]
    all_docs = dolly_docs + uci_docs

    # 3. Ingest into MongoDB, build compound indexes, and run aggregation pipelines
    pipeline = MongoEvalPostTrainingPipeline()
    pipeline.reset_collections()
    ingested_count = pipeline.ingest_documents(all_docs)
    indexes_created = pipeline.create_indexes()
    cohorts = pipeline.run_cohort_aggregation()
    anomaly_docs_count, anomaly_breakdown = pipeline.run_anomaly_aggregation()
    post_training_readiness = pipeline.curate_post_training_preferences()
    grounded_retrieval_eval = evaluate_grounded_context_retrieval(dolly_docs, sample_limit=500)

    # Persist cohort telemetry snapshot inside MongoDB
    run_id = f"RUN-{int(time.time())}"
    if cohorts:
        pipeline.snapshot_col.insert_many([{**c, "run_id": run_id} for c in cohorts])

    elapsed_s = round(time.perf_counter() - t_start, 3)

    summary = {
        "module": "mongodb_eval_post_training_pipeline",
        "storage_backend": pipeline.storage_backend,
        "indexes_created": indexes_created,
        "verified_dataset_hashes": verified_hashes,
        "dataset_scale": {
            "dolly_15k_records": len(dolly_docs),
            "uci_incident_lifecycle_events": uci_events,
            "uci_unique_incidents": len(uci_docs),
            "combined_raw_records": len(dolly_docs) + uci_events,
            "unified_mongodb_documents": ingested_count,
            "cohort_count": len(cohorts),
        },
        "execution_time_seconds": elapsed_s,
        "post_training_readiness": post_training_readiness,
        "grounded_retrieval_eval": grounded_retrieval_eval,
        "anomaly_breakdown": anomaly_breakdown,
        "cohorts": cohorts,
    }

    with (output_dir / "validation_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    result = run_mongodb_eval_pipeline(auto_download=False)
    print(json.dumps(result, indent=2))
