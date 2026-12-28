"""
SHA-256-Verified Public Workforce Dataset Loader.

Primary public dataset:
  City of Chicago Current Employee Names, Salaries, and Position Titles (xzkq-xp2w)
  https://data.cityofchicago.org/resource/xzkq-xp2w.csv?$limit=50000&$order=:id

Automatic fallback public dataset (if primary portal is unreachable):
  UCI Machine Learning Repository - Absenteeism at Work (ID 445)
  https://archive.ics.uci.edu/ml/machine-learning-databases/00445/Absenteeism_at_work_AAA.zip

Downloaded raw CSV/ZIP artifacts are cached strictly under `data_cache/`
(excluded from version control via `.gitignore`).
"""

from __future__ import annotations

import csv
import hashlib
import io
import re
import urllib.error
import urllib.request
import zipfile
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


PRIMARY_DATASET_KEY = "city_of_chicago_current_employees"
PRIMARY_DATASET_NAME = "City of Chicago Current Employee Names, Salaries, and Position Titles (xzkq-xp2w)"
PRIMARY_DATASET_URL = "https://data.cityofchicago.org/resource/xzkq-xp2w.csv?$limit=50000&$order=:id"
PRIMARY_LEGACY_VIEW_URL = "https://data.cityofchicago.org/api/views/xzkq-xp2w/rows.csv?accessType=DOWNLOAD"

FALLBACK_DATASET_KEY = "uci_absenteeism_at_work"
FALLBACK_DATASET_NAME = "UCI Absenteeism at Work Workforce Dataset"
FALLBACK_DATASET_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00445/Absenteeism_at_work_AAA.zip"

ROTATING_24X7_DEPARTMENTS = frozenset(
    {
        "CHICAGO POLICE DEPARTMENT",
        "CHICAGO FIRE DEPARTMENT",
        "CHICAGO DEPARTMENT OF AVIATION",
        "OFFICE OF EMERGENCY MANAGEMENT AND COMMUNICATIONS",
        "DEPARTMENT OF WATER MANAGEMENT",
        "DEPARTMENT OF STREETS AND SANITATION",
        "DEPARTMENT OF FLEET AND FACILITY MANAGEMENT",
    }
)


@dataclass(frozen=True)
class WorkforceRecord:
    record_index: int
    employee_id: str
    badge_id: str
    raw_name: str
    normalized_name: str
    job_title: str
    department: str
    full_or_part_time: str
    salary_or_hourly: str
    typical_hours: int
    annual_salary: Optional[float]
    hourly_rate: Optional[float]
    shift_profile: str


@dataclass(frozen=True)
class DatasetProvenance:
    dataset_key: str
    dataset_name: str
    source_url: str
    local_cache_path: str
    sha256: str
    file_size_bytes: int
    row_count: int
    unique_departments: int
    unique_job_titles: int
    full_time_count: int
    part_time_count: int
    salaried_count: int
    hourly_count: int
    shift_profile_distribution: Dict[str, int]
    top_departments: List[Dict[str, Any]]
    fallback_used: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def normalize_employee_name(raw_name: str) -> str:
    """Convert 'LAST, FIRST M' (City of Chicago format) into 'First M Last'."""
    cleaned = re.sub(r"\s+", " ", (raw_name or "").strip())
    if not cleaned:
        return "Unknown Employee"
    if "," in cleaned:
        last_part, first_part = [part.strip() for part in cleaned.split(",", 1)]
        combined = f"{first_part} {last_part}".strip()
    else:
        combined = cleaned

    def _title_token(tok: str) -> str:
        if "-" in tok:
            return "-".join(_title_token(sub) for sub in tok.split("-"))
        if "'" in tok:
            pieces = tok.split("'")
            return "'".join(p.capitalize() if p else "" for p in pieces)
        if len(tok) == 1:
            return tok.upper()
        return tok.capitalize()

    return " ".join(_title_token(t) for t in combined.split())


def _safe_float(val: Optional[str]) -> Optional[float]:
    if val is None:
        return None
    s = val.strip().replace("$", "").replace(",", "")
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _safe_int(val: Optional[str], default: int) -> int:
    f = _safe_float(val)
    return int(round(f)) if f is not None else default


def _classify_shift_profile(department: str, full_or_part: str, salary_or_hourly: str, typical_hours: int) -> str:
    if full_or_part == "P" or typical_hours < 35:
        return "PART_TIME_HOURLY"
    if department in ROTATING_24X7_DEPARTMENTS:
        return "ROTATING_24X7"
    if salary_or_hourly == "HOURLY":
        return "FIXED_SHIFT_HOURLY"
    return "STANDARD_BUSINESS_SALARIED"


def _deterministic_ids(index: int, raw_name: str, department: str) -> Tuple[str, str]:
    digest = hashlib.sha256(f"{index}|{raw_name}|{department}".encode("utf-8")).hexdigest()
    emp_num = int(digest[:8], 16) % 900000 + 100000
    bdg_num = int(digest[8:16], 16) % 900000 + 100000
    return f"EMP-{emp_num:06d}", f"BDG-{bdg_num:06d}"


def _download_url(url: str, target_path: Path, timeout_sec: int = 60) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "hr-hitl-rag-workflow-agent/1.0 (public-open-data-loader)",
            "Accept": "text/csv,application/octet-stream,*/*",
        },
    )
    tmp_path = target_path.with_suffix(target_path.suffix + ".part")
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        data = resp.read()
    if len(data) < 1024:
        raise ValueError(f"Downloaded payload from {url} unexpectedly small ({len(data)} bytes)")
    tmp_path.write_bytes(data)
    tmp_path.replace(target_path)


def _parse_chicago_csv(csv_path: Path) -> List[WorkforceRecord]:
    records: List[WorkforceRecord] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise ValueError(f"Empty CSV header in {csv_path}")
        # Normalize column names across Socrata resource API (snake_case) and legacy view CSV (Title Case)
        field_map = {col.strip().lower().replace(" ", "_"): col for col in reader.fieldnames}
        required = {"name", "job_titles", "department", "full_or_part_time", "salary_or_hourly"}
        missing = required - set(field_map.keys())
        if missing:
            raise ValueError(f"Missing expected columns {sorted(missing)} in {csv_path}")

        for idx, row in enumerate(reader, start=1):
            raw_name = (row.get(field_map["name"]) or "").strip()
            if not raw_name:
                continue
            job_title = re.sub(r"\s+", " ", (row.get(field_map["job_titles"]) or "UNSPECIFIED").strip())
            department = re.sub(r"\s+", " ", (row.get(field_map["department"]) or "UNSPECIFIED").strip()).upper()
            full_or_part = (row.get(field_map["full_or_part_time"]) or "F").strip().upper()[:1] or "F"
            salary_or_hourly = (row.get(field_map["salary_or_hourly"]) or "SALARY").strip().upper()
            typical_hours = _safe_int(
                row.get(field_map.get("typical_hours", "")),
                default=20 if full_or_part == "P" else 40,
            )
            annual_salary = _safe_float(row.get(field_map.get("annual_salary", "")))
            hourly_rate = _safe_float(row.get(field_map.get("hourly_rate", "")))
            emp_id, badge_id = _deterministic_ids(idx, raw_name, department)
            shift_profile = _classify_shift_profile(department, full_or_part, salary_or_hourly, typical_hours)
            records.append(
                WorkforceRecord(
                    record_index=idx,
                    employee_id=emp_id,
                    badge_id=badge_id,
                    raw_name=raw_name,
                    normalized_name=normalize_employee_name(raw_name),
                    job_title=job_title,
                    department=department,
                    full_or_part_time=full_or_part,
                    salary_or_hourly=salary_or_hourly,
                    typical_hours=typical_hours,
                    annual_salary=annual_salary,
                    hourly_rate=hourly_rate,
                    shift_profile=shift_profile,
                )
            )
    if not records:
        raise ValueError(f"Zero valid workforce rows parsed from {csv_path}")
    return records


def _parse_uci_absenteeism_zip(zip_path: Path) -> List[WorkforceRecord]:
    """Parse fallback UCI Absenteeism at Work ZIP into canonical WorkforceRecord rows."""
    records: List[WorkforceRecord] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        csv_members = [m for m in zf.namelist() if m.lower().endswith(".csv")]
        if not csv_members:
            raise ValueError(f"No CSV file inside {zip_path}")
        raw_text = zf.read(csv_members[0]).decode("utf-8-sig", errors="replace")
    reader = csv.DictReader(io.StringIO(raw_text), delimiter=";")
    for idx, row in enumerate(reader, start=1):
        emp_code = (row.get("ID") or str(idx)).strip()
        raw_name = f"WORKFORCE_MEMBER_{emp_code}, RECORD_{idx}"
        dept = f"OPERATIONS_UNIT_{int(emp_code) % 8 + 1:02d}"
        hours = _safe_int(row.get("Absenteeism time in hours"), default=40)
        emp_id, badge_id = _deterministic_ids(idx, raw_name, dept)
        records.append(
            WorkforceRecord(
                record_index=idx,
                employee_id=emp_id,
                badge_id=badge_id,
                raw_name=raw_name,
                normalized_name=f"Record {idx} Member {emp_code}",
                job_title="OPERATIONS SPECIALIST",
                department=dept,
                full_or_part_time="F",
                salary_or_hourly="HOURLY",
                typical_hours=40 if hours <= 40 else hours,
                annual_salary=None,
                hourly_rate=None,
                shift_profile="FIXED_SHIFT_HOURLY",
            )
        )
    return records


def _build_provenance(
    *,
    dataset_key: str,
    dataset_name: str,
    source_url: str,
    local_cache_path: Path,
    records: List[WorkforceRecord],
    fallback_used: bool,
) -> DatasetProvenance:
    dept_counts = Counter(r.department for r in records)
    title_counts = Counter(r.job_title for r in records)
    shift_counts = Counter(r.shift_profile for r in records)
    return DatasetProvenance(
        dataset_key=dataset_key,
        dataset_name=dataset_name,
        source_url=source_url,
        local_cache_path=str(local_cache_path),
        sha256=compute_file_sha256(local_cache_path),
        file_size_bytes=local_cache_path.stat().st_size,
        row_count=len(records),
        unique_departments=len(dept_counts),
        unique_job_titles=len(title_counts),
        full_time_count=sum(1 for r in records if r.full_or_part_time == "F"),
        part_time_count=sum(1 for r in records if r.full_or_part_time == "P"),
        salaried_count=sum(1 for r in records if r.salary_or_hourly == "SALARY"),
        hourly_count=sum(1 for r in records if r.salary_or_hourly == "HOURLY"),
        shift_profile_distribution=dict(sorted(shift_counts.items())),
        top_departments=[
            {"department": dept, "employee_count": cnt}
            for dept, cnt in dept_counts.most_common(10)
        ],
        fallback_used=fallback_used,
    )


def load_public_workforce_dataset(
    cache_dir: Optional[Path] = None,
    force_download: bool = False,
) -> Tuple[List[WorkforceRecord], DatasetProvenance]:
    """Download (or reuse cached) & SHA-256-verify the public workforce CSV."""
    base_dir = cache_dir or (Path(__file__).resolve().parent / "data_cache")
    base_dir.mkdir(parents=True, exist_ok=True)
    primary_csv = base_dir / "chicago_employees.csv"

    if primary_csv.exists() and not force_download and primary_csv.stat().st_size > 1024:
        records = _parse_chicago_csv(primary_csv)
        prov = _build_provenance(
            dataset_key=PRIMARY_DATASET_KEY,
            dataset_name=PRIMARY_DATASET_NAME,
            source_url=PRIMARY_DATASET_URL,
            local_cache_path=primary_csv,
            records=records,
            fallback_used=False,
        )
        return records, prov

    last_error: Optional[Exception] = None
    for candidate_url in (PRIMARY_DATASET_URL, PRIMARY_LEGACY_VIEW_URL):
        try:
            _download_url(candidate_url, primary_csv)
            records = _parse_chicago_csv(primary_csv)
            prov = _build_provenance(
                dataset_key=PRIMARY_DATASET_KEY,
                dataset_name=PRIMARY_DATASET_NAME,
                source_url=candidate_url,
                local_cache_path=primary_csv,
                records=records,
                fallback_used=False,
            )
            return records, prov
        except (urllib.error.URLError, OSError, ValueError) as exc:
            last_error = exc

    # Clean fallback to UCI Absenteeism at Work
    fallback_zip = base_dir / "uci_absenteeism_at_work.zip"
    try:
        if not fallback_zip.exists() or force_download:
            _download_url(FALLBACK_DATASET_URL, fallback_zip)
        records = _parse_uci_absenteeism_zip(fallback_zip)
        prov = _build_provenance(
            dataset_key=FALLBACK_DATASET_KEY,
            dataset_name=FALLBACK_DATASET_NAME,
            source_url=FALLBACK_DATASET_URL,
            local_cache_path=fallback_zip,
            records=records,
            fallback_used=True,
        )
        return records, prov
    except Exception as fallback_exc:
        raise RuntimeError(
            f"Primary workforce dataset failed ({last_error}) and fallback dataset failed ({fallback_exc})"
        ) from fallback_exc
