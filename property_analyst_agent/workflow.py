"""
4-Node Multi-Agent Property Analyst Orchestration Workflow (LangGraph Pattern).

Nodes:
1. `intake_extraction`: Governance/prompt-injection guard + structured broker-email extraction.
2. `address_normalization_matching`: USPS/NYC canonical street normalization + MongoDB lookup
   (exact normalized+zip -> exact normalized -> BBL hint -> house-number-gated fuzzy similarity).
3. `discrepancy_underwriting_reconciliation`: Compares extracted fields against authoritative
   property master & baseline underwriting, flags rent/occupancy/sqft/sector discrepancies,
   and computes reconciled NOI and implied cap rate.
4. `report_deck_summary`: Persists reconciliation audit record in MongoDB and builds the
   executive summary card for Excel/PowerPoint/JSON exports.
"""

from __future__ import annotations

import re
import uuid
from typing import Any, Dict, List, Optional, Tuple

from property_analyst_agent.langgraph_engine import END, PropertyAnalystState, StateGraph
from property_analyst_agent.mongo_store import PropertyMongoRepository

INJECTION_MARKERS = (
    "ignore previous instructions",
    "ignore all previous",
    "reveal system prompt",
    "bypass underwriting",
    "drop collection",
    "drop table",
    "override reconciliation",
)

STREET_SUFFIX_MAP = {
    "ST": "STREET",
    "STR": "STREET",
    "AVE": "AVENUE",
    "AV": "AVENUE",
    "BLVD": "BOULEVARD",
    "BDWY": "BROADWAY",
    "BWAY": "BROADWAY",
    "PL": "PLACE",
    "RD": "ROAD",
    "LN": "LANE",
    "DR": "DRIVE",
    "CT": "COURT",
    "SQ": "SQUARE",
    "PKWY": "PARKWAY",
    "TER": "TERRACE",
    "TERR": "TERRACE",
    "CIR": "CIRCLE",
    "ALY": "ALLEY",
    "PLZ": "PLAZA",
    "EXPY": "EXPRESSWAY",
    "TPKE": "TURNPIKE",
}

GENERIC_SUFFIXES = set(STREET_SUFFIX_MAP.values())

DIRECTIONAL_MAP = {
    "E": "EAST",
    "W": "WEST",
    "N": "NORTH",
    "S": "SOUTH",
}

SECTOR_BASELINES: Dict[str, Dict[str, float]] = {
    "OFFICE": {"rent_psf": 68.0, "occ_pct": 88.0, "opex_ratio": 0.42, "cap_rate": 0.056},
    "RETAIL": {"rent_psf": 84.0, "occ_pct": 92.0, "opex_ratio": 0.32, "cap_rate": 0.058},
    "MULTIFAMILY": {"rent_psf": 54.0, "occ_pct": 96.0, "opex_ratio": 0.38, "cap_rate": 0.048},
    "LOFT_MIXED": {"rent_psf": 60.0, "occ_pct": 90.0, "opex_ratio": 0.39, "cap_rate": 0.054},
    "HOSPITALITY": {"rent_psf": 72.0, "occ_pct": 82.0, "opex_ratio": 0.52, "cap_rate": 0.068},
    "INDUSTRIAL": {"rent_psf": 32.0, "occ_pct": 95.0, "opex_ratio": 0.28, "cap_rate": 0.052},
    "SPECIAL_COMMERCIAL": {"rent_psf": 58.0, "occ_pct": 91.0, "opex_ratio": 0.36, "cap_rate": 0.055},
}

VALID_SECTORS = set(SECTOR_BASELINES.keys())


def map_bldgcl_to_sector(bldgcl: str) -> str:
    code = (bldgcl or "").strip().upper()
    if not code:
        return "SPECIAL_COMMERCIAL"
    prefix = code[0]
    if prefix == "O":
        return "OFFICE"
    if prefix == "K":
        return "RETAIL"
    if prefix in {"C", "D", "R", "S"}:
        return "MULTIFAMILY"
    if prefix == "L":
        return "LOFT_MIXED"
    if prefix == "H":
        return "HOSPITALITY"
    if prefix in {"E", "F", "G"}:
        return "INDUSTRIAL"
    return "SPECIAL_COMMERCIAL"


def normalize_street_address(raw_address: str) -> str:
    """Normalize raw/broker street address to canonical NYC/USPS uppercase form."""
    if not raw_address:
        return ""

    text = raw_address.upper().strip()
    # Remove trailing suite/unit/floor/apt annotations
    text = re.sub(
        r"(?:,|\s)+(?:SUITE|STE|UNIT|APT|FL|FLOOR|RM|ROOM)\s+[A-Z0-9-]+.*$",
        "",
        text,
    )
    text = re.sub(r"\s+#[A-Z0-9-]+.*$", "", text)
    # Remove borough/city/state/zip suffix if attached
    text = re.sub(r",\s*(?:NEW YORK|MANHATTAN|BROOKLYN|QUEENS|BRONX|NY|USA).*$", "", text)
    # Strip punctuation except hyphens inside house numbers
    text = re.sub(r"[.,;:'\"()]", " ", text)
    tokens = [t for t in text.split() if t]
    if not tokens:
        return ""

    normalized: List[str] = []
    for idx, tok in enumerate(tokens):
        # Strip ordinal suffix on numbered street tokens (e.g. 10TH -> 10, 1ST -> 1)
        m_ord = re.fullmatch(r"(\d+)(?:ST|ND|RD|TH)", tok)
        if m_ord and idx > 0:
            tok = m_ord.group(1)

        # Expand single-letter directional only right after leading house number
        if idx == 1 and tok in DIRECTIONAL_MAP:
            tok = DIRECTIONAL_MAP[tok]
        # Expand AV/AVE even mid-string (e.g. 105 AVE B -> 105 AVENUE B)
        elif tok in {"AVE", "AV"}:
            tok = "AVENUE"
        # Expand street suffix at final token
        elif idx == len(tokens) - 1 and tok in STREET_SUFFIX_MAP:
            tok = STREET_SUFFIX_MAP[tok]

        normalized.append(tok)

    return " ".join(normalized)


def _leading_house_number(norm_addr: str) -> Optional[str]:
    tokens = norm_addr.split()
    if tokens and re.fullmatch(r"\d+[A-Z]?", tokens[0]):
        return tokens[0]
    return None


def compute_address_similarity(addr_a: str, addr_b: str) -> float:
    """House-number-gated token Jaccard + core-street + bigram Dice similarity."""
    if not addr_a or not addr_b:
        return 0.0
    if addr_a == addr_b:
        return 1.0

    num_a = _leading_house_number(addr_a)
    num_b = _leading_house_number(addr_b)
    if num_a and num_b and num_a != num_b:
        return 0.0

    toks_a = set(addr_a.split())
    toks_b = set(addr_b.split())
    jaccard = len(toks_a & toks_b) / max(len(toks_a | toks_b), 1)

    core_a = [t for t in addr_a.split() if t not in GENERIC_SUFFIXES]
    core_b = [t for t in addr_b.split() if t not in GENERIC_SUFFIXES]
    core_jaccard = (
        len(set(core_a) & set(core_b)) / max(len(set(core_a) | set(core_b)), 1)
    )

    bg_a = {addr_a[i : i + 2] for i in range(max(len(addr_a) - 1, 0))}
    bg_b = {addr_b[i : i + 2] for i in range(max(len(addr_b) - 1, 0))}
    dice = (2.0 * len(bg_a & bg_b)) / max(len(bg_a) + len(bg_b), 1)

    base_score = 0.45 * jaccard + 0.25 * core_jaccard + 0.30 * dice
    if core_a and core_a == core_b:
        base_score = max(base_score, 0.90)
    return round(base_score, 4)


def compute_underwriting_snapshot(
    gba_sqft: float,
    market_value_usd: float,
    rent_psf: float,
    occ_pct: float,
    opex_ratio: float,
) -> Dict[str, float]:
    occ_rate = max(0.0, min(occ_pct, 100.0)) / 100.0
    gpr = gba_sqft * rent_psf
    egi = gpr * occ_rate
    opex = egi * opex_ratio
    noi = egi - opex
    cap_rate_pct = (noi / market_value_usd * 100.0) if market_value_usd > 0 else 0.0
    return {
        "gpr_usd": round(gpr, 2),
        "egi_usd": round(egi, 2),
        "opex_usd": round(opex, 2),
        "noi_usd": round(noi, 2),
        "implied_cap_rate_pct": round(cap_rate_pct, 3),
    }


def build_property_master_record(raw_row: Dict[str, Any]) -> Dict[str, Any]:
    """Convert raw NYC property valuation CSV row into canonical MongoDB master document."""
    bble = str(raw_row.get("bble", "")).strip()
    staddr = str(raw_row.get("staddr", "")).strip()
    zip_code = str(raw_row.get("zip", "")).strip()[:5]
    borough = str(raw_row.get("borough", "")).strip().upper() or "MANHATTAN"
    bldgcl = str(raw_row.get("bldgcl", "")).strip().upper()
    sector = map_bldgcl_to_sector(bldgcl)
    params = SECTOR_BASELINES[sector]

    bldfront = float(raw_row.get("bldfront") or 0.0)
    blddepth = float(raw_row.get("blddepth") or 0.0)
    stories = float(raw_row.get("stories") or 1.0)
    gba_sqft = max(round(bldfront * blddepth * stories, 1), 500.0)
    market_value = float(raw_row.get("fullval") or 0.0)
    avtot = float(raw_row.get("avtot") or 0.0)

    # Calibrate baseline rent/sqft cleanly to assessed market value and sector cap rate
    target_noi = market_value * params["cap_rate"]
    occ_rate = params["occ_pct"] / 100.0
    denom = gba_sqft * occ_rate * (1.0 - params["opex_ratio"])
    calibrated_rent_psf = round(target_noi / denom, 2) if denom > 0 else params["rent_psf"]
    calibrated_rent_psf = max(18.0, min(calibrated_rent_psf, 260.0))

    baseline_uw = compute_underwriting_snapshot(
        gba_sqft=gba_sqft,
        market_value_usd=market_value,
        rent_psf=calibrated_rent_psf,
        occ_pct=params["occ_pct"],
        opex_ratio=params["opex_ratio"],
    )

    return {
        "bble": bble,
        "raw_address": staddr,
        "normalized_address": normalize_street_address(staddr),
        "zip_code": zip_code,
        "borough": borough,
        "owner": str(raw_row.get("owner", "")).strip(),
        "bldgcl": bldgcl,
        "taxclass": str(raw_row.get("taxclass", "")).strip(),
        "property_sector": sector,
        "stories": stories,
        "gba_sqft": gba_sqft,
        "market_value_usd": round(market_value, 2),
        "assessed_total_usd": round(avtot, 2),
        "baseline_rent_psf": calibrated_rent_psf,
        "baseline_occ_pct": params["occ_pct"],
        "opex_ratio": params["opex_ratio"],
        "baseline_noi_usd": baseline_uw["noi_usd"],
        "baseline_cap_rate_pct": baseline_uw["implied_cap_rate_pct"],
    }


def _extract_email_fields(subject: str, body: str) -> Dict[str, Any]:
    combined = f"{subject}\n{body}"

    addr_match = re.search(
        r"(?:Property\s*Address|Address|Asset|Location)\s*:\s*([^\n\r;]+)",
        combined,
        re.IGNORECASE,
    )
    if not addr_match:
        # Unstructured prose fallback: e.g. "update for 115 Broad St, Ste 2B, NY 10004:"
        addr_match = re.search(
            r"\b(?:for|at|on|regarding)\s+(\d+[A-Z]?\s+[^\n:;]{3,75}?)(?=\s*(?:,\s*NY\b|\(\d{5}\)|:|;))",
            combined,
            re.IGNORECASE,
        )

    zip_match = re.search(r"(?:ZIP|Zip\s*Code)\s*:\s*(\d{5})", combined, re.IGNORECASE)
    if not zip_match:
        zip_match = re.search(r"(?:\bNY\s+|\()(\d{5})\)?", combined, re.IGNORECASE)

    bbl_match = re.search(r"(?:BBL|BBLE)\s*:\s*(\d{10})", combined, re.IGNORECASE)
    rent_match = re.search(
        r"(?:Asking\s*Rent|Rent\s*PSF|Asking|quoted\s+at|asking)\s*(?::|\bat)?\s*\$\s*([0-9]+(?:\.[0-9]+)?)\s*(?:/\s*(?:sq\s*ft|sf|psf)|\s*psf|\s*per\s+sf)?",
        combined,
        re.IGNORECASE,
    )
    if not rent_match:
        rent_match = re.search(
            r"\$\s*([0-9]+(?:\.[0-9]+)?)\s*(?:/\s*(?:sq\s*ft|sf|psf)|\s*psf)\b",
            combined,
            re.IGNORECASE,
        )

    occ_match = re.search(
        r"(?:Occupancy|Occupied)\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*%",
        combined,
        re.IGNORECASE,
    )
    if not occ_match:
        occ_match = re.search(
            r"\b([0-9]+(?:\.[0-9]+)?)\s*%\s*(?:occupied|leased|occupancy)\b",
            combined,
            re.IGNORECASE,
        )

    sqft_match = re.search(
        r"(?:Building\s*(?:Area|SqFt)|SqFt|GBA)\s*:\s*([0-9,]+(?:\.[0-9]+)?)",
        combined,
        re.IGNORECASE,
    )
    if not sqft_match:
        sqft_match = re.search(
            r"\b([0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?|[0-9]{3,7}(?:\.[0-9]+)?)\s*(?:sq\s*ft|sqft|sf)\b",
            combined,
            re.IGNORECASE,
        )

    sector_match = re.search(
        r"(?:Property\s*Class|Asset\s*Class|Sector)\s*:\s*([A-Z_]+)",
        combined,
        re.IGNORECASE,
    )
    if not sector_match:
        sector_match = re.search(
            r"\b(OFFICE|RETAIL|MULTIFAMILY|LOFT_MIXED|HOSPITALITY|INDUSTRIAL|SPECIAL_COMMERCIAL)\b",
            combined,
            re.IGNORECASE,
        )

    raw_addr = addr_match.group(1).strip() if addr_match else ""
    if raw_addr:
        # Strip inline ", NY 10004" if embedded on same line
        inline_zip = re.search(r"\b(\d{5})\b", raw_addr)
        if not zip_match and inline_zip:
            zip_match = inline_zip
        raw_addr = re.sub(r",?\s*(?:NEW YORK|MANHATTAN|BROOKLYN|NY)\s*\d{0,5}$", "", raw_addr, flags=re.IGNORECASE).strip()

    sector_val = sector_match.group(1).strip().upper() if sector_match else None
    if sector_val and sector_val not in VALID_SECTORS:
        sector_val = None

    return {
        "raw_address": raw_addr,
        "zip_code": zip_match.group(1) if zip_match else None,
        "bbl_hint": bbl_match.group(1) if bbl_match else None,
        "asking_rent_psf": float(rent_match.group(1)) if rent_match else None,
        "occupancy_pct": float(occ_match.group(1)) if occ_match else None,
        "reported_sqft": float(sqft_match.group(1).replace(",", "")) if sqft_match else None,
        "property_sector": sector_val,
    }


def build_property_analyst_graph(repo: PropertyMongoRepository) -> Any:
    """Construct and compile the 4-node LangGraph Property Analyst workflow."""

    def intake_extraction_node(state: PropertyAnalystState) -> Dict[str, Any]:
        subject = str(state.get("email_subject", ""))
        body = str(state.get("email_body", ""))
        lowered = f"{subject} {body}".lower()

        for marker in INJECTION_MARKERS:
            if marker in lowered:
                return {
                    "governance_status": "BLOCKED_PROMPT_INJECTION",
                    "blocked_reason": f"Matched adversarial marker: {marker}",
                    "extracted_fields": {},
                    "extraction_completeness": 0.0,
                }

        extracted = _extract_email_fields(subject, body)
        core_keys = ("raw_address", "asking_rent_psf", "occupancy_pct", "reported_sqft", "property_sector")
        present = sum(1 for k in core_keys if extracted.get(k) not in (None, ""))
        return {
            "governance_status": "PASSED",
            "blocked_reason": None,
            "extracted_fields": extracted,
            "extraction_completeness": round(present / len(core_keys), 3),
        }

    def route_after_intake(state: PropertyAnalystState) -> str:
        if state.get("governance_status") != "PASSED":
            return "blocked"
        return "proceed"

    def address_normalization_matching_node(state: PropertyAnalystState) -> Dict[str, Any]:
        extracted = state.get("extracted_fields", {})
        raw_addr = str(extracted.get("raw_address", ""))
        zip_code = extracted.get("zip_code")
        bbl_hint = extracted.get("bbl_hint")
        norm_addr = normalize_street_address(raw_addr)

        # 1. Exact normalized address + optional zip lookup in MongoDB
        if norm_addr:
            candidates = repo.lookup_by_normalized_address(norm_addr, zip_code=zip_code)
            if len(candidates) == 1:
                prop = candidates[0]
                return {
                    "normalized_address": norm_addr,
                    "match_method": "EXACT_CANONICAL_ADDRESS",
                    "match_confidence": 1.0,
                    "matched_bbl": prop["bble"],
                    "matched_property": prop,
                }
            if len(candidates) > 1:
                if bbl_hint:
                    for c in candidates:
                        if c["bble"] == bbl_hint:
                            return {
                                "normalized_address": norm_addr,
                                "match_method": "EXACT_ADDRESS_BBL_DISAMBIGUATED",
                                "match_confidence": 1.0,
                                "matched_bbl": c["bble"],
                                "matched_property": c,
                            }
                best = max(candidates, key=lambda c: c.get("market_value_usd", 0.0))
                return {
                    "normalized_address": norm_addr,
                    "match_method": "EXACT_ADDRESS_PRIMARY_LOT",
                    "match_confidence": 0.92,
                    "matched_bbl": best["bble"],
                    "matched_property": best,
                }

        # 2. Direct BBL fallback
        if bbl_hint:
            prop = repo.lookup_by_bbl(bbl_hint)
            if prop is not None:
                return {
                    "normalized_address": norm_addr,
                    "match_method": "EXACT_BBL_FALLBACK",
                    "match_confidence": 0.98,
                    "matched_bbl": prop["bble"],
                    "matched_property": prop,
                }

        # 3. House-number-gated fuzzy matching across property_master
        best_prop: Optional[Dict[str, Any]] = None
        best_score = 0.0
        target_num = _leading_house_number(norm_addr)
        for prop in repo.all_properties():
            if zip_code and prop.get("zip_code") and str(prop["zip_code"]) != str(zip_code):
                continue
            if target_num and _leading_house_number(prop["normalized_address"]) != target_num:
                continue
            score = compute_address_similarity(norm_addr, prop["normalized_address"])
            if score > best_score:
                best_score = score
                best_prop = prop

        if best_prop is not None and best_score >= 0.80:
            return {
                "normalized_address": norm_addr,
                "match_method": "FUZZY_ADDRESS_MATCH",
                "match_confidence": best_score,
                "matched_bbl": best_prop["bble"],
                "matched_property": best_prop,
            }

        return {
            "normalized_address": norm_addr,
            "match_method": "UNMATCHED",
            "match_confidence": round(best_score, 4),
            "matched_bbl": None,
            "matched_property": None,
        }

    def discrepancy_underwriting_reconciliation_node(state: PropertyAnalystState) -> Dict[str, Any]:
        if state.get("governance_status") != "PASSED":
            return {
                "discrepancy_flags": ["PROMPT_INJECTION_BLOCKED"],
                "field_diffs": {},
                "underwriting_metrics": {
                    "gba_sqft": 0.0,
                    "market_value_usd": 0.0,
                    "baseline_rent_psf": 0.0,
                    "broker_rent_psf": 0.0,
                    "rent_variance_pct": 0.0,
                    "baseline_occ_pct": 0.0,
                    "broker_occ_pct": 0.0,
                    "baseline_noi_usd": 0.0,
                    "reconciled_noi_usd": 0.0,
                    "implied_cap_rate_pct": 0.0,
                },
                "reconciliation_status": "BLOCKED_GOVERNANCE",
            }

        prop = state.get("matched_property")
        extracted = state.get("extracted_fields", {})
        if prop is None:
            return {
                "discrepancy_flags": ["UNMATCHED_ADDRESS"],
                "field_diffs": {},
                "underwriting_metrics": {
                    "gba_sqft": float(extracted.get("reported_sqft") or 0.0),
                    "market_value_usd": 0.0,
                    "baseline_rent_psf": 0.0,
                    "broker_rent_psf": float(extracted.get("asking_rent_psf") or 0.0),
                    "rent_variance_pct": 0.0,
                    "baseline_occ_pct": 0.0,
                    "broker_occ_pct": float(extracted.get("occupancy_pct") or 0.0),
                    "baseline_noi_usd": 0.0,
                    "reconciled_noi_usd": 0.0,
                    "implied_cap_rate_pct": 0.0,
                },
                "reconciliation_status": "REVIEW_UNMATCHED",
            }

        flags: List[str] = []
        diffs: Dict[str, Dict[str, Any]] = {}

        base_rent = float(prop["baseline_rent_psf"])
        broker_rent = (
            float(extracted["asking_rent_psf"])
            if extracted.get("asking_rent_psf") is not None
            else base_rent
        )
        rent_var_pct = ((broker_rent - base_rent) / base_rent * 100.0) if base_rent > 0 else 0.0
        if abs(rent_var_pct) > 5.0:
            flags.append("ASKING_RENT_VARIANCE")
            diffs["asking_rent_psf"] = {
                "baseline": base_rent,
                "broker": broker_rent,
                "variance_pct": round(rent_var_pct, 2),
            }

        base_occ = float(prop["baseline_occ_pct"])
        broker_occ = (
            float(extracted["occupancy_pct"])
            if extracted.get("occupancy_pct") is not None
            else base_occ
        )
        occ_delta = broker_occ - base_occ
        if abs(occ_delta) >= 3.0:
            flags.append("OCCUPANCY_DISCREPANCY")
            diffs["occupancy_pct"] = {
                "baseline": base_occ,
                "broker": broker_occ,
                "delta_pct": round(occ_delta, 2),
            }

        base_sqft = float(prop["gba_sqft"])
        broker_sqft = (
            float(extracted["reported_sqft"])
            if extracted.get("reported_sqft") is not None
            else base_sqft
        )
        sqft_var_pct = ((broker_sqft - base_sqft) / base_sqft * 100.0) if base_sqft > 0 else 0.0
        if abs(sqft_var_pct) > 5.0:
            flags.append("SQFT_MISMATCH")
            diffs["gba_sqft"] = {
                "baseline": base_sqft,
                "broker": broker_sqft,
                "variance_pct": round(sqft_var_pct, 2),
            }

        base_sector = prop["property_sector"]
        broker_sector = extracted.get("property_sector")
        if broker_sector and broker_sector != base_sector:
            flags.append("PROPERTY_CLASS_CONFLICT")
            diffs["property_sector"] = {
                "baseline": base_sector,
                "broker": broker_sector,
            }

        # Reconcile underwriting using authoritative master GBA & market value with updated rent/occ
        reconciled_uw = compute_underwriting_snapshot(
            gba_sqft=base_sqft,
            market_value_usd=float(prop["market_value_usd"]),
            rent_psf=broker_rent,
            occ_pct=broker_occ,
            opex_ratio=float(prop["opex_ratio"]),
        )
        status = "RECONCILED_WITH_DISCREPANCIES" if flags else "RECONCILED_CLEAN"

        return {
            "discrepancy_flags": flags,
            "field_diffs": diffs,
            "underwriting_metrics": {
                "gba_sqft": base_sqft,
                "market_value_usd": float(prop["market_value_usd"]),
                "baseline_rent_psf": base_rent,
                "broker_rent_psf": broker_rent,
                "rent_variance_pct": round(rent_var_pct, 2),
                "baseline_occ_pct": base_occ,
                "broker_occ_pct": broker_occ,
                "baseline_noi_usd": float(prop["baseline_noi_usd"]),
                "reconciled_noi_usd": reconciled_uw["noi_usd"],
                "noi_delta_usd": round(reconciled_uw["noi_usd"] - float(prop["baseline_noi_usd"]), 2),
                "implied_cap_rate_pct": reconciled_uw["implied_cap_rate_pct"],
            },
            "reconciliation_status": status,
        }

    def report_deck_summary_node(state: PropertyAnalystState) -> Dict[str, Any]:
        update_id = state.get("update_id") or f"UPD-{uuid.uuid4().hex[:8].upper()}"
        recon_id = f"REC-{update_id}"
        prop = state.get("matched_property") or {}
        uw = state.get("underwriting_metrics", {})
        flags = list(state.get("discrepancy_flags", []))
        extracted = state.get("extracted_fields", {})

        update_doc = {
            "update_id": update_id,
            "matched_bbl": state.get("matched_bbl"),
            "raw_address": extracted.get("raw_address", ""),
            "normalized_address": state.get("normalized_address", ""),
            "zip_code": extracted.get("zip_code") or prop.get("zip_code", ""),
            "broker_name": state.get("broker_name", "Market Broker"),
            "received_at": state.get("received_at", "2026-12-26T00:00:00Z"),
            "governance_status": state.get("governance_status", "PASSED"),
            "extracted_fields": extracted,
        }

        recon_doc = {
            "reconciliation_id": recon_id,
            "update_id": update_id,
            "matched_bbl": state.get("matched_bbl"),
            "canonical_address": prop.get("normalized_address") or state.get("normalized_address", ""),
            "raw_address": extracted.get("raw_address", ""),
            "zip_code": prop.get("zip_code") or extracted.get("zip_code", ""),
            "property_sector": prop.get("property_sector") or "UNMATCHED",
            "match_method": state.get("match_method", "UNMATCHED"),
            "match_confidence": float(state.get("match_confidence", 0.0)),
            "discrepancy_flags": flags,
            "discrepancy_count": len(flags),
            "field_diffs": state.get("field_diffs", {}),
            "reconciliation_status": state.get("reconciliation_status", "REVIEW_UNMATCHED"),
            **uw,
        }

        repo.save_reconciliation(update_doc, recon_doc)

        card = {
            "reconciliation_id": recon_id,
            "matched_bbl": recon_doc["matched_bbl"],
            "canonical_address": recon_doc["canonical_address"],
            "property_sector": recon_doc["property_sector"],
            "reconciliation_status": recon_doc["reconciliation_status"],
            "discrepancy_flags": flags,
            "baseline_noi_usd": uw.get("baseline_noi_usd", 0.0),
            "reconciled_noi_usd": uw.get("reconciled_noi_usd", 0.0),
            "implied_cap_rate_pct": uw.get("implied_cap_rate_pct", 0.0),
        }
        return {
            "reconciliation_id": recon_id,
            "executive_summary_card": card,
        }

    graph = StateGraph(PropertyAnalystState)
    graph.add_node("intake_extraction", intake_extraction_node)
    graph.add_node("address_normalization_matching", address_normalization_matching_node)
    graph.add_node("discrepancy_underwriting_reconciliation", discrepancy_underwriting_reconciliation_node)
    graph.add_node("report_deck_summary", report_deck_summary_node)

    graph.set_entry_point("intake_extraction")
    graph.add_conditional_edges(
        "intake_extraction",
        route_after_intake,
        {
            "proceed": "address_normalization_matching",
            "blocked": "discrepancy_underwriting_reconciliation",
        },
    )
    graph.add_edge("address_normalization_matching", "discrepancy_underwriting_reconciliation")
    graph.add_edge("discrepancy_underwriting_reconciliation", "report_deck_summary")
    graph.add_edge("report_deck_summary", END)
    return graph.compile()


def run_single_broker_update(
    graph: Any,
    email_subject: str,
    email_body: str,
    update_id: Optional[str] = None,
    broker_name: str = "Institutional Brokerage Desk",
    received_at: str = "2026-12-26T12:00:00Z",
) -> PropertyAnalystState:
    initial: PropertyAnalystState = {
        "update_id": update_id or f"UPD-{uuid.uuid4().hex[:8].upper()}",
        "email_subject": email_subject,
        "email_body": email_body,
        "broker_name": broker_name,
        "received_at": received_at,
    }
    return graph.invoke(initial)
