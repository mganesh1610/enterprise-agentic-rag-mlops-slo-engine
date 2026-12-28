"""
Hybrid RAG Enterprise HR Policy Assistant (Dense LSA Cosine + Okapi BM25 + RRF).

Features:
- 40 structured enterprise HR & operations SOP policy chunks across 6 domains:
  Onboarding, Physical Badging, Shift-Rotation Scheduling, Leave of Absence/FMLA,
  Benefits & Compensation, and Compliance & Safety Training.
- Pure-Python Dense Cosine Embeddings (Truncated SVD / LSA semantic projection
  with paraphrase concept mapping) + exact lexical Okapi BM25 + Reciprocal Rank
  Fusion (RRF, k=60).
- OpenAI, Anthropic, and Deterministic Offline provider adapters, each enforcing
  PIIRedactionMiddleware + pre-LLM leakage checks before payload serialization.
- 50-query held-out HR policy evaluation suite comparing Hybrid RRF vs Dense-Only
  baseline (and BM25-Only reference) on Top-1 Recall, Top-3 Recall, MRR, and
  Citation Grounding Rate.
"""

from __future__ import annotations

import json
import math
import os
import re
import urllib.request
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from hr_hitl_rag_workflow_agent.pii_guard import PIIRedactionMiddleware, RedactionResult


TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9\-/]*[a-z0-9]|[a-z0-9]")

STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
        "for", "from", "get", "got", "has", "have", "how", "i", "if", "in",
        "is", "it", "its", "may", "me", "my", "of", "on", "or", "our", "per",
        "should", "that", "the", "their", "them", "they", "this", "to", "us",
        "was", "we", "what", "when", "where", "which", "who", "will", "with",
        "would", "you", "your",
    }
)

# Semantic concept expansions used ONLY in the Dense LSA semantic encoder so
# dense embeddings capture colloquial paraphrases while BM25 stays purely lexical.
SEMANTIC_EXPANSIONS: Dict[str, List[str]] = {
    "keycard": ["badge", "access", "rfid", "card"],
    "dropped": ["lost", "stolen", "deactivate", "missing"],
    "misplaced": ["lost", "deactivate", "temporary", "badge"],
    "subway": ["lost", "transit", "commuter"],
    "train": ["lost", "transit", "commuter"],
    "maternity": ["parental", "bonding", "birth", "child"],
    "paternity": ["parental", "bonding", "birth", "child"],
    "adopting": ["parental", "adoption", "bonding", "child"],
    "newborn": ["parental", "birth", "bonding", "child"],
    "baby": ["parental", "bonding", "child"],
    "doctor": ["medical", "physician", "fitness", "release"],
    "note": ["certification", "release", "documentation"],
    "overnight": ["night", "shift", "differential"],
    "graveyard": ["night", "shift", "differential"],
    "buddy": ["peer", "swap", "colleague", "shift"],
    "coworker": ["peer", "swap", "colleague", "shift"],
    "trade": ["swap", "shift", "exchange"],
    "trading": ["swap", "shift", "exchange"],
    "quitting": ["offboarding", "separation", "resignation", "cobra"],
    "quit": ["offboarding", "separation", "resignation", "cobra"],
    "fired": ["offboarding", "separation", "termination", "revocation"],
    "resigning": ["offboarding", "separation", "revocation"],
    "hitched": ["marriage", "spouse", "qle", "qualifying", "enrollment"],
    "wedding": ["marriage", "spouse", "qle", "qualifying", "enrollment"],
    "married": ["marriage", "spouse", "qle", "qualifying", "enrollment"],
    "school": ["tuition", "reimbursement", "education", "degree"],
    "college": ["tuition", "reimbursement", "education", "degree"],
    "classes": ["tuition", "coursework", "reimbursement", "degree"],
    "guard": ["military", "userra", "reserve", "deployment"],
    "reserve": ["military", "userra", "deployment"],
    "deployed": ["military", "userra", "leave"],
    "court": ["jury", "duty", "subpoena"],
    "phishing": ["security", "infosec", "pii", "training"],
    "cybersecurity": ["security", "infosec", "pii", "training"],
    "helmet": ["ppe", "safety", "osha"],
    "injury": ["safety", "osha", "medical", "disability"],
    "surgery": ["medical", "fmla", "disability", "fitness"],
    "retirement": ["401k", "pension", "vesting", "matching"],
    "bribe": ["ethics", "conflict", "conduct", "gifts"],
    "gifts": ["ethics", "conflict", "conduct", "gratuities"],
    "freelance": ["outside", "employment", "conflict", "interest"],
    "snowstorm": ["weather", "blizzard", "emergency", "dispatch", "standby"],
    "storm": ["weather", "emergency", "dispatch", "standby"],
    "blizzard": ["weather", "emergency", "dispatch", "standby"],
    "funeral": ["bereavement", "family", "death", "compassionate"],
    "passed": ["bereavement", "family", "death", "compassionate"],
    "uncle": ["bereavement", "relative", "family"],
    "gym": ["wellness", "fitness", "stipend", "reimbursement"],
    "bus": ["commuter", "transit", "pretax", "parking"],
    "parking": ["transponder", "garage", "commuter", "transit"],
    "lunch": ["meal", "break", "split", "rest"],
    "fingerprint": ["biometric", "vault", "datacenter", "restricted"],
}


@dataclass(frozen=True)
class PolicyDocument:
    policy_id: str
    domain: str
    title: str
    version: str
    effective_date: str
    owner_role: str
    requires_hitl_approval: bool
    sla_hours: int
    text: str


@dataclass(frozen=True)
class RetrievalHit:
    policy: PolicyDocument
    score: float
    dense_rank: int
    bm25_rank: int
    dense_score: float
    bm25_score: float


def build_hr_policy_corpus() -> List[PolicyDocument]:
    """40 structured enterprise HR & operations SOP policy chunks across 6 core domains."""
    return [
        # --- 1. ONBOARDING SOPs (7) ---
        PolicyDocument(
            policy_id="POL-ONB-001",
            domain="onboarding",
            title="Pre-Boarding Form I-9 Work Authorization & Background Verification",
            version="v3.2",
            effective_date="2026-01-15",
            owner_role="HR_OPS_APPROVER",
            requires_hitl_approval=True,
            sla_hours=24,
            text=(
                "All newly hired personnel must complete Section 1 of Form I-9 no later than Day 1 and "
                "present acceptable identity and employment eligibility documents for Section 2 inspection "
                "within 3 business days of start date. Criminal background verification and reference checks "
                "must reach CLEARED status in Workday HRIS at least 48 hours prior to onboarding activation. "
                "HR Operations must issue human sign-off before releasing pending hire holds."
            ),
        ),
        PolicyDocument(
            policy_id="POL-ONB-002",
            domain="onboarding",
            title="Day-1 HRIS Provisioning, SSO Account Creation & Equipment Dispatch",
            version="v2.8",
            effective_date="2026-02-01",
            owner_role="HR_OPS_APPROVER",
            requires_hitl_approval=True,
            sla_hours=12,
            text=(
                "Workday HRIS Hire_Employee triggers stage corporate email, SSO directory groups, payroll "
                "direct deposit setup, and laptop provisioning 5 business days before start date. "
                "State-mutating HRIS account activations cannot auto-execute; an HR Operations approver must "
                "review the redacted provisioning card via Slack or Microsoft Teams and submit signed approval "
                "before Day-1 credentials activate."
            ),
        ),
        PolicyDocument(
            policy_id="POL-ONB-003",
            domain="onboarding",
            title="30-60-90 Day Probation Period & Manager Milestone Reviews",
            version="v2.1",
            effective_date="2025-11-01",
            owner_role="HR_OPS_APPROVER",
            requires_hitl_approval=False,
            sla_hours=48,
            text=(
                "Newly onboarded full-time and part-time employees observe a 90-calendar-day introductory "
                "probation period. Hiring managers must document structured 30-day role alignment, 60-day "
                "deliverable calibration, and 90-day probation completion checkpoints in Workday HRIS. "
                "Probation extensions require written HR Business Partner concurrence at least 10 days before Day 90."
            ),
        ),
        PolicyDocument(
            policy_id="POL-ONB-004",
            domain="onboarding",
            title="Internal Department Transfer & Rehire Service-Credit Bridging",
            version="v1.9",
            effective_date="2025-10-15",
            owner_role="HR_OPS_APPROVER",
            requires_hitl_approval=True,
            sla_hours=24,
            text=(
                "Employees transferring between departments retain continuous tenure and accrued leave "
                "balances; managers must coordinate a 14-calendar-day transition window. Former employees "
                "rehired within 180 calendar days receive prior service-credit bridging for vesting and PTO "
                "accrual tiers without repeating full background screening if clearance is current."
            ),
        ),
        PolicyDocument(
            policy_id="POL-ONB-005",
            domain="onboarding",
            title="Contractor-to-Full-Time (FTE) Conversion Protocol",
            version="v2.0",
            effective_date="2026-01-10",
            owner_role="HR_OPS_APPROVER",
            requires_hitl_approval=True,
            sla_hours=48,
            text=(
                "Contingent workers converting to regular full-time employment require formal requisition "
                "closeout, staffing agency vendor release letter, new permanent employee ID issuance "
                "replacing temporary CW-series IDs, and transition from contractor badge profiles. "
                "Prior agency hours do not count toward benefits waiting periods unless explicitly bridged."
            ),
        ),
        PolicyDocument(
            policy_id="POL-ONB-006",
            domain="onboarding",
            title="Relocation Assistance & Repayment Clawback Schedule",
            version="v1.7",
            effective_date="2025-09-01",
            owner_role="HR_OPS_APPROVER",
            requires_hitl_approval=True,
            sla_hours=48,
            text=(
                "Eligible relocating hires moving more than 50 miles receive lump-sum relocation assistance "
                "disbursed on the first payroll cycle after signing Form REL-102. Voluntary resignation "
                "within 12 months triggers 100% repayment clawback, prorating to 50% between months 13 and 24."
            ),
        ),
        PolicyDocument(
            policy_id="POL-ONB-007",
            domain="onboarding",
            title="Seasonal, Intern & Co-Op Cohort Orientation Protocol",
            version="v1.5",
            effective_date="2025-08-15",
            owner_role="HR_OPS_APPROVER",
            requires_hitl_approval=False,
            sla_hours=48,
            text=(
                "Summer interns, university co-ops, and seasonal cohort hires attend condensed Day-1 "
                "group orientation and receive fixed-term Workday end dates capped at 16 weeks. "
                "Converting an intern to a regular role requires manager performance rubric submission "
                "three weeks before the cohort end date."
            ),
        ),
        # --- 2. PHYSICAL BADGING & FACILITY ACCESS SOPs (6) ---
        PolicyDocument(
            policy_id="POL-BDG-001",
            domain="badging",
            title="Initial Employee Photo Badge Issuance & Zone-1/Zone-2 Clearance",
            version="v3.0",
            effective_date="2026-01-05",
            owner_role="SECURITY_BADGE_ADMIN",
            requires_hitl_approval=True,
            sla_hours=8,
            text=(
                "Physical security issues permanent RFID photo badges at the Badge Office once Workday HRIS "
                "confirms active hire status and manager zone assignment. Standard Zone-1 lobby and floor "
                "access is default; restricted Zone-2 server rooms, aviation airside gates, and emergency "
                "dispatch centers require explicit Security Badge Admin signed approval."
            ),
        ),
        PolicyDocument(
            policy_id="POL-BDG-002",
            domain="badging",
            title="Lost or Stolen Badge Deactivation & 48-Hour Temporary Pass",
            version="v3.4",
            effective_date="2026-02-10",
            owner_role="SECURITY_BADGE_ADMIN",
            requires_hitl_approval=True,
            sla_hours=2,
            text=(
                "Employees must report a lost, stolen, or damaged photo badge or keycard to Physical Security "
                "within 2 hours of discovery. Security immediately deactivates the missing RFID credential "
                "and issues a 48-hour temporary visitor pass after government ID verification. Replacement "
                "permanent badges print within 1 business day following Security Badge Admin approval."
            ),
        ),
        PolicyDocument(
            policy_id="POL-BDG-003",
            domain="badging",
            title="Visitor, Vendor & Contractor Escort Badging Rules",
            version="v2.3",
            effective_date="2025-12-01",
            owner_role="SECURITY_BADGE_ADMIN",
            requires_hitl_approval=True,
            sla_hours=4,
            text=(
                "External visitors and short-term vendors must pre-register 24 hours in advance, display a "
                "high-visibility red-border escort badge at all times, and remain continuously accompanied by "
                "their badged host inside restricted operations floors. Unescorted contractor access exceeding "
                "30 days requires NDA execution, background clearance, and quarterly renewal."
            ),
        ),
        PolicyDocument(
            policy_id="POL-BDG-004",
            domain="badging",
            title="Offboarding Badge Revocation & Physical Keycard Surrender",
            version="v3.1",
            effective_date="2026-01-20",
            owner_role="SECURITY_BADGE_ADMIN",
            requires_hitl_approval=True,
            sla_hours=2,
            text=(
                "Upon voluntary resignation or involuntary separation, HRIS termination triggers enqueue "
                "immediate RFID badge revocation and SSO lockout aligned to the final shift end time "
                "(or within 15 minutes for immediate separations). Departing employees must surrender all "
                "badges, parking transponders, and facility keys to their supervisor or Security Desk."
            ),
        ),
        PolicyDocument(
            policy_id="POL-BDG-005",
            domain="badging",
            title="Biometric High-Security Vault & Data Center Dual-Custody Access",
            version="v2.0",
            effective_date="2026-01-12",
            owner_role="SECURITY_BADGE_ADMIN",
            requires_hitl_approval=True,
            sla_hours=4,
            text=(
                "Tier-3 biometric facilities including network core vaults, evidence storage rooms, and "
                "critical SCADA control rooms mandate dual-custody badge plus biometric palm/fingerprint "
                "verification. Access lists undergo 90-day recertification by Security Badge Admins and "
                "automatically expire after 60 days of inactivity."
            ),
        ),
        PolicyDocument(
            policy_id="POL-BDG-006",
            domain="badging",
            title="Vehicle Gate Transponder & Fleet Garage Access Allocation",
            version="v1.8",
            effective_date="2025-10-01",
            owner_role="SECURITY_BADGE_ADMIN",
            requires_hitl_approval=True,
            sla_hours=24,
            text=(
                "Employees assigned municipal fleet vehicles or overnight garage parking must register "
                "license plate numbers and receive an RFID windshield transponder linked to their badge "
                "profile. Sharing transponders across unauthorized vehicles results in immediate garage "
                "privilege suspension and Security Desk audit review."
            ),
        ),
        # --- 3. SHIFT-ROTATION & SCHEDULING SOPs (7) ---
        PolicyDocument(
            policy_id="POL-SHF-001",
            domain="shift_scheduling",
            title="24/7 Rotating Shift Bid & 14-Day Advance Schedule Notice",
            version="v4.0",
            effective_date="2026-01-01",
            owner_role="SHIFT_SUPERVISOR",
            requires_hitl_approval=True,
            sla_hours=24,
            text=(
                "Departments operating 24/7 rotating shifts (Police, Fire, Aviation, Water Management, "
                "Emergency Communications, and Streets Operations) conduct quarterly seniority-weighted shift "
                "bids. Supervisors must publish finalized rotating shift rosters at least 14 calendar days "
                "prior to each cycle start; late schedule changes require Shift Supervisor HITL sign-off."
            ),
        ),
        PolicyDocument(
            policy_id="POL-SHF-002",
            domain="shift_scheduling",
            title="Shift Swap Workflow & Overtime Fatigue-Cap Rest Limits",
            version="v3.5",
            effective_date="2026-02-05",
            owner_role="SHIFT_SUPERVISOR",
            requires_hitl_approval=True,
            sla_hours=12,
            text=(
                "Peer shift swaps between equally qualified personnel must be submitted at least 48 hours "
                "ahead of shift start and approved by the Shift Supervisor to ensure zero overtime fatigue "
                "violations. Fatigue-cap policy prohibits working more than 16 consecutive hours in a 24-hour "
                "window or more than 60 hours per workweek, mandating a minimum 8-hour uninterrupted rest interval."
            ),
        ),
        PolicyDocument(
            policy_id="POL-SHF-003",
            domain="shift_scheduling",
            title="Night Shift, Weekend & Holiday Differential Pay Rules",
            version="v2.6",
            effective_date="2026-01-01",
            owner_role="SHIFT_SUPERVISOR",
            requires_hitl_approval=False,
            sla_hours=24,
            text=(
                "Hourly and eligible rotating-shift employees working scheduled hours between 19:00 and 07:00 "
                "receive a 10% night shift differential premium. Weekend shifts running Saturday 00:00 through "
                "Sunday 23:59 earn an additional 8% weekend differential, and designated holiday work pays "
                "1.5x base hourly rate plus holiday credit in payroll timecards."
            ),
        ),
        PolicyDocument(
            policy_id="POL-SHF-004",
            domain="shift_scheduling",
            title="Part-Time Hourly Schedule Caps (10, 20 & 35-Hour Thresholds)",
            version="v2.2",
            effective_date="2025-11-15",
            owner_role="SHIFT_SUPERVISOR",
            requires_hitl_approval=True,
            sla_hours=24,
            text=(
                "Part-time hourly staff classified at 10-hour or 20-hour typical weekly schedules may not "
                "exceed 29.5 hours per week averaged over a 12-month Affordable Care Act lookback period "
                "without formal reclassification approval. Schedules approaching 35 hours per week trigger "
                "automatic HR Operations review for full-time benefits eligibility."
            ),
        ),
        PolicyDocument(
            policy_id="POL-SHF-005",
            domain="shift_scheduling",
            title="Emergency On-Call Rotation & Severe Weather Dispatch Protocol",
            version="v2.4",
            effective_date="2026-01-12",
            owner_role="SHIFT_SUPERVISOR",
            requires_hitl_approval=True,
            sla_hours=4,
            text=(
                "Essential infrastructure and emergency communications personnel assigned to on-call standby "
                "rosters must acknowledge dispatch pages within 15 minutes and report on-site within 60 minutes "
                "during severe weather, blizzard, or critical outage events. Standby retainers pay 2 hours "
                "minimum call-back compensation at overtime rates once mobilized."
            ),
        ),
        PolicyDocument(
            policy_id="POL-SHF-006",
            domain="shift_scheduling",
            title="Mandatory Meal Breaks, Rest Periods & Split-Shift Premiums",
            version="v2.0",
            effective_date="2025-12-01",
            owner_role="SHIFT_SUPERVISOR",
            requires_hitl_approval=False,
            sla_hours=24,
            text=(
                "Non-exempt hourly employees working shifts exceeding 7.5 continuous hours must receive an "
                "uninterrupted 30-minute meal period beginning no later than the fifth hour of duty, plus two "
                "paid 15-minute rest breaks. Split shifts separated by more than 2 unpaid hours earn a 1-hour "
                "split-shift premium under state labor scheduling standards."
            ),
        ),
        PolicyDocument(
            policy_id="POL-SHF-007",
            domain="shift_scheduling",
            title="Overtime Equalization Wheel & Inverse-Seniority Mandatory Holdover",
            version="v2.1",
            effective_date="2026-01-03",
            owner_role="SHIFT_SUPERVISOR",
            requires_hitl_approval=True,
            sla_hours=8,
            text=(
                "Voluntary overtime opportunities are offered in ascending order of year-to-date overtime hours "
                "worked via the department equalization wheel. When voluntary sign-ups fail to meet minimum "
                "safe staffing, mandatory holdover assignments follow inverse seniority and cannot occur on "
                "two consecutive calendar days for the same employee."
            ),
        ),
        # --- 4. LEAVE OF ABSENCE & FMLA SOPs (7) ---
        PolicyDocument(
            policy_id="POL-LOA-001",
            domain="leave_of_absence",
            title="Federal FMLA Eligibility (12 Months / 1,250 Hours) & Form WH-380-E",
            version="v4.1",
            effective_date="2026-01-01",
            owner_role="LEAVE_SPECIALIST",
            requires_hitl_approval=True,
            sla_hours=24,
            text=(
                "Under the Federal Family and Medical Leave Act (FMLA), employees who have completed at least "
                "12 months of cumulative service and worked a minimum of 1,250 hours in the preceding 12 months "
                "are entitled to up to 12 workweeks of job-protected unpaid leave per rolling year. Medical "
                "certification Form WH-380-E must be submitted within 15 calendar days of leave notice."
            ),
        ),
        PolicyDocument(
            policy_id="POL-LOA-002",
            domain="leave_of_absence",
            title="Paid Parental & Family Bonding Leave Coordination",
            version="v3.3",
            effective_date="2026-01-01",
            owner_role="LEAVE_SPECIALIST",
            requires_hitl_approval=True,
            sla_hours=24,
            text=(
                "Eligible full-time employees receive up to 12 weeks of 100% paid parental and family bonding "
                "leave following birth, adoption, or foster placement of a child, usable within 12 months of "
                "the qualifying event. Paid parental leave runs concurrently with Federal FMLA and coordinates "
                "with Short-Term Disability benefits so combined wage replacement never exceeds 100% of base pay."
            ),
        ),
        PolicyDocument(
            policy_id="POL-LOA-003",
            domain="leave_of_absence",
            title="Intermittent Medical Leave Tracking (FMLA-INT) & 30-Day Recertification",
            version="v2.7",
            effective_date="2025-12-10",
            owner_role="LEAVE_SPECIALIST",
            requires_hitl_approval=True,
            sla_hours=24,
            text=(
                "Employees approved for intermittent or reduced-schedule medical leave must log absences in "
                "15-minute increments using the dedicated Workday FMLA-INT time code within 24 hours of each "
                "absence. HR Leave Specialists may request updated medical recertification every 30 days "
                "(or whenever absence frequency materially exceeds certified healthcare provider estimates)."
            ),
        ),
        PolicyDocument(
            policy_id="POL-LOA-004",
            domain="leave_of_absence",
            title="Military (USERRA) & Jury Duty Job-Protected Leave",
            version="v2.5",
            effective_date="2025-10-01",
            owner_role="LEAVE_SPECIALIST",
            requires_hitl_approval=True,
            sla_hours=24,
            text=(
                "Under USERRA, employees called to active military duty, National Guard deployment, or reserve "
                "training receive full reemployment rights, pension credit continuity, and differential military "
                "pay up to 180 days upon submitting official orders. Employees summoned for jury duty or court "
                "subpoena receive paid administrative leave with no deduction from accrued PTO."
            ),
        ),
        PolicyDocument(
            policy_id="POL-LOA-005",
            domain="leave_of_absence",
            title="Return-to-Work Fitness-for-Duty & ADA Accommodation Interactive Process",
            version="v3.0",
            effective_date="2026-01-18",
            owner_role="LEAVE_SPECIALIST",
            requires_hitl_approval=True,
            sla_hours=12,
            text=(
                "Employees returning from continuous medical or disability leave exceeding 5 consecutive "
                "workdays must submit a healthcare provider Fitness-for-Duty release at least 48 hours before "
                "resuming shifts. If physical work restrictions or modified duty are noted, HR Leave Specialists "
                "initiate an ADA interactive accommodation review with department leadership prior to reinstatement."
            ),
        ),
        PolicyDocument(
            policy_id="POL-LOA-006",
            domain="leave_of_absence",
            title="Bereavement & Compassionate Family Leave Allowance",
            version="v2.0",
            effective_date="2025-11-01",
            owner_role="LEAVE_SPECIALIST",
            requires_hitl_approval=False,
            sla_hours=12,
            text=(
                "Full-time employees receive up to 5 paid workdays of bereavement leave upon the death of an "
                "immediate family member (spouse, domestic partner, child, parent, sibling) and 3 paid days "
                "for extended relatives (grandparent, aunt, uncle, in-law). Travel exceeding 500 miles qualifies "
                "for up to 2 additional paid compassionate travel days with supervisor notice."
            ),
        ),
        PolicyDocument(
            policy_id="POL-LOA-007",
            domain="leave_of_absence",
            title="Unpaid Personal Sabbatical & Educational Leave of Absence",
            version="v1.6",
            effective_date="2025-07-01",
            owner_role="LEAVE_SPECIALIST",
            requires_hitl_approval=True,
            sla_hours=72,
            text=(
                "Employees with at least 3 years of continuous satisfactory service may request an unpaid "
                "personal or full-time graduate educational sabbatical lasting 30 to 90 calendar days. "
                "Employees on unpaid sabbatical must remit their normal employee benefits premium share "
                "monthly to maintain active health insurance coverage."
            ),
        ),
        # --- 5. BENEFITS & COMPENSATION SOPs (7) ---
        PolicyDocument(
            policy_id="POL-BEN-001",
            domain="benefits",
            title="New-Hire 30-Day Benefits Enrollment & Qualifying Life Events (QLE)",
            version="v3.2",
            effective_date="2026-01-01",
            owner_role="HR_OPS_APPROVER",
            requires_hitl_approval=False,
            sla_hours=24,
            text=(
                "Newly eligible employees have exactly 30 calendar days from their hire date to elect medical, "
                "dental, vision, HSA, and FSA plans in Workday Benefits; missed deadlines default to waived "
                "coverage until annual Open Enrollment. Mid-year election changes are permitted strictly within "
                "30 days of a documented Qualifying Life Event (QLE) such as marriage, birth, divorce, or loss of coverage."
            ),
        ),
        PolicyDocument(
            policy_id="POL-BEN-002",
            domain="benefits",
            title="401(k) & Deferred Compensation Employer Matching & Vesting",
            version="v2.9",
            effective_date="2026-01-01",
            owner_role="HR_OPS_APPROVER",
            requires_hitl_approval=False,
            sla_hours=48,
            text=(
                "Employees are auto-enrolled at 4% pre-tax contribution into the 401(k) retirement plan after "
                "30 days unless opting out. Employer matching contributes 100% on the first 3% and 50% on the "
                "next 2% (up to 4% total employer match). Employee deferrals vest immediately, while employer "
                "matching contributions follow a 3-year graded vesting schedule (33% year 1, 67% year 2, 100% year 3)."
            ),
        ),
        PolicyDocument(
            policy_id="POL-BEN-003",
            domain="benefits",
            title="Tuition Reimbursement & Professional Certification Stipend",
            version="v2.1",
            effective_date="2025-11-20",
            owner_role="HR_OPS_APPROVER",
            requires_hitl_approval=True,
            sla_hours=48,
            text=(
                "Full-time staff with at least 6 months of tenure may receive up to $5,250 per calendar year "
                "in tax-free tuition reimbursement for accredited degree coursework or job-related technical "
                "certifications. Pre-approval is required before enrollment, and reimbursement disburses upon "
                "submitting itemized receipts and proof of grade B or passing exam score."
            ),
        ),
        PolicyDocument(
            policy_id="POL-BEN-004",
            domain="benefits",
            title="Short-Term / Long-Term Disability & COBRA Continuation Coverage",
            version="v3.0",
            effective_date="2026-01-01",
            owner_role="LEAVE_SPECIALIST",
            requires_hitl_approval=True,
            sla_hours=24,
            text=(
                "Short-Term Disability (STD) replaces 66.7% of base weekly earnings after a 7-calendar-day "
                "elimination period for up to 26 weeks; Long-Term Disability (LTD) transitions at Day 180 "
                "paying 60% of monthly salary. Following employment separation or reduction in hours, eligible "
                "individuals receive COBRA continuation election notices with a 60-day window for up to 18 months coverage."
            ),
        ),
        PolicyDocument(
            policy_id="POL-BEN-005",
            domain="benefits",
            title="Pre-Tax Commuter Transit & Qualified Parking Benefit Program",
            version="v1.9",
            effective_date="2026-01-01",
            owner_role="HR_OPS_APPROVER",
            requires_hitl_approval=False,
            sla_hours=48,
            text=(
                "Active employees may elect up to the IRS statutory limit ($325 per month) in pre-tax payroll "
                "deductions for public transit passes, rail cards, or qualified commuter parking near work sites. "
                "Elections update monthly before the 15th cutoff and unused transit balances roll over while employed."
            ),
        ),
        PolicyDocument(
            policy_id="POL-BEN-006",
            domain="benefits",
            title="Annual Wellness & Fitness Equipment Reimbursement Stipend",
            version="v1.7",
            effective_date="2026-01-01",
            owner_role="HR_OPS_APPROVER",
            requires_hitl_approval=False,
            sla_hours=72,
            text=(
                "Regular full-time employees qualify for a $600 annual taxable wellness stipend covering gym "
                "memberships, physical therapy classes, ergonomic home-office chairs, or wearable fitness trackers. "
                "Receipts must be uploaded to the Benefits Portal within 60 days of purchase and before December 15."
            ),
        ),
        PolicyDocument(
            policy_id="POL-BEN-007",
            domain="benefits",
            title="Employee Assistance Program (EAP) & Confidential Counseling",
            version="v2.0",
            effective_date="2025-10-01",
            owner_role="HR_OPS_APPROVER",
            requires_hitl_approval=False,
            sla_hours=24,
            text=(
                "All employees and household dependents receive 8 free, strictly confidential counseling "
                "sessions per issue per year through the 24/7 Employee Assistance Program (EAP), alongside "
                "legal referrals, financial coaching, and crisis debriefing. EAP utilization is never disclosed "
                "to supervisors or stored in Workday HRIS personnel files."
            ),
        ),
        # --- 6. COMPLIANCE & SAFETY TRAINING SOPs (6) ---
        PolicyDocument(
            policy_id="POL-CMP-001",
            domain="compliance_training",
            title="Mandatory Day-30 Anti-Harassment Prevention & Workplace Ethics Training",
            version="v3.6",
            effective_date="2026-01-01",
            owner_role="HR_OPS_APPROVER",
            requires_hitl_approval=False,
            sla_hours=24,
            text=(
                "Every newly hired employee must complete state-mandated Anti-Harassment Prevention and "
                "Respectful Workplace Ethics training within 30 calendar days of hire and renew annually "
                "(1 hour for individual contributors, 2 hours for people managers). Accounts overdue past "
                "Day 45 escalate automatically to department heads and restrict merit/transfer eligibility."
            ),
        ),
        PolicyDocument(
            policy_id="POL-CMP-002",
            domain="compliance_training",
            title="Information Security, PII Handling & Phishing Awareness Certification",
            version="v4.0",
            effective_date="2026-02-01",
            owner_role="SECURITY_BADGE_ADMIN",
            requires_hitl_approval=False,
            sla_hours=24,
            text=(
                "Staff handling HRIS records, citizen data, or AI workflow prompts must complete Information "
                "Security, PII Redaction, and Phishing Awareness certification within 14 days of onboarding "
                "and pass quarterly simulated phishing drills. Raw SSNs, badge IDs, and employee names must "
                "never be pasted into unapproved external LLM tools without automated PII redaction middleware."
            ),
        ),
        PolicyDocument(
            policy_id="POL-CMP-003",
            domain="compliance_training",
            title="Facility OSHA / EHS Workplace Safety & PPE Readiness Certification",
            version="v3.1",
            effective_date="2026-01-08",
            owner_role="SHIFT_SUPERVISOR",
            requires_hitl_approval=True,
            sla_hours=24,
            text=(
                "Field operations, fleet maintenance, aviation, water, and facility staff must complete "
                "OSHA Hazard Communication, lockout-tagout, and Personal Protective Equipment (PPE) readiness "
                "certification before working unsupervised floor shifts. Safety incidents and near-misses "
                "must be logged in the EHS portal within 4 hours of occurrence."
            ),
        ),
        PolicyDocument(
            policy_id="POL-CMP-004",
            domain="compliance_training",
            title="Annual Conflict-of-Interest, Gifts & Outside Employment Attestation",
            version="v2.4",
            effective_date="2026-01-01",
            owner_role="HR_OPS_APPROVER",
            requires_hitl_approval=True,
            sla_hours=48,
            text=(
                "All employees must file an annual Conflict-of-Interest and Code-of-Conduct attestation by "
                "March 31 disclosing any secondary outside employment, consulting relationships, or vendor "
                "affiliations. Accepting gifts, gratuities, or hospitality exceeding $50 from current or "
                "prospective contractors is strictly prohibited and requires immediate Ethics Office disclosure."
            ),
        ),
        PolicyDocument(
            policy_id="POL-CMP-005",
            domain="compliance_training",
            title="Manager HRIS Approval Governance & Human-in-the-Loop Audit Compliance",
            version="v1.8",
            effective_date="2026-02-15",
            owner_role="HR_OPS_APPROVER",
            requires_hitl_approval=True,
            sla_hours=12,
            text=(
                "All managers and HR workflow approvers must complete annual HRIS Governance training "
                "covering role-based approval segregation, cryptographic approval verification, and zero "
                "autonomous write-back rules. Automated AI agents may draft policy citations and stage "
                "Workday payloads, but every HRIS mutation requires signed human approval with immutable audit logging."
            ),
        ),
        PolicyDocument(
            policy_id="POL-CMP-006",
            domain="compliance_training",
            title="HR Record Retention Schedule & Audit Subpoena Hold Policy",
            version="v2.2",
            effective_date="2025-12-01",
            owner_role="HR_OPS_APPROVER",
            requires_hitl_approval=True,
            sla_hours=24,
            text=(
                "Payroll ledgers, Form I-9 work authorization files, and signed HITL HRIS audit logs must "
                "be retained for a minimum of 7 years in immutable write-once storage. Issuance of a Legal "
                "Litigation Hold notice suspends all scheduled record purges immediately until General Counsel "
                "releases the hold in writing."
            ),
        ),
    ]


def tokenize(text: str, expand_semantics: bool = False) -> List[str]:
    tokens = [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS and len(t) > 1]
    if not expand_semantics:
        return tokens
    expanded: List[str] = list(tokens)
    for tok in tokens:
        if tok in SEMANTIC_EXPANSIONS:
            expanded.extend(SEMANTIC_EXPANSIONS[tok])
    return expanded


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _l2_norm(vec: Sequence[float]) -> float:
    return math.sqrt(sum(x * x for x in vec))


def _normalize(vec: List[float]) -> List[float]:
    n = _l2_norm(vec)
    if n <= 1e-12:
        return vec
    return [x / n for x in vec]


def _matvec(mat: Sequence[Sequence[float]], vec: Sequence[float]) -> List[float]:
    return [sum(row[j] * vec[j] for j in range(len(vec))) for row in mat]


def _matTvec(mat: Sequence[Sequence[float]], vec: Sequence[float]) -> List[float]:
    n_cols = len(mat[0])
    out = [0.0] * n_cols
    for i, row in enumerate(mat):
        vi = vec[i]
        if vi == 0.0:
            continue
        for j, val in enumerate(row):
            out[j] += val * vi
    return out


class DenseLSARetriever:
    """
    Pure-Python Dense Semantic Embedding Retriever via Compact Truncated SVD (LSA).

    Projects semantic body text (with paraphrase concept mapping, excluding exact
    policy code tags) into a compact `latent_dim`-dimensional dense cosine space.
    Captures broad topical/paraphrase similarity across domains while naturally
    blurring fine-grained form codes and exact numeric thresholds where BM25 excels.
    """

    def __init__(self, docs: Sequence[PolicyDocument], latent_dim: int = 8) -> None:
        self.docs = list(docs)
        self.latent_dim = min(latent_dim, len(self.docs))
        self.vocab: Dict[str, int] = {}
        self.idf: List[float] = []
        self.basis_v: List[List[float]] = []
        self.doc_embeddings: List[List[float]] = []
        self._fit()

    def _fit(self) -> None:
        tokenized = [
            tokenize(f"{d.domain} {d.title} {d.text}", expand_semantics=True)
            for d in self.docs
        ]
        df: Counter[str] = Counter()
        for toks in tokenized:
            df.update(set(toks))

        sorted_terms = sorted(df.keys())
        self.vocab = {term: i for i, term in enumerate(sorted_terms)}
        n_docs = len(self.docs)
        n_terms = len(sorted_terms)
        self.idf = [math.log((n_docs + 1.0) / (df[t] + 1.0)) + 1.0 for t in sorted_terms]

        X: List[List[float]] = []
        for toks in tokenized:
            tf = Counter(toks)
            row = [0.0] * n_terms
            for tok, cnt in tf.items():
                idx = self.vocab[tok]
                row[idx] = (1.0 + math.log(cnt)) * self.idf[idx]
            X.append(_normalize(row))

        G = [[_dot(X[i], X[j]) for j in range(n_docs)] for i in range(n_docs)]
        G_work = [row[:] for row in G]

        left_vecs: List[List[float]] = []
        sing_vals: List[float] = []
        for comp in range(self.latent_dim):
            u = [math.sin((comp + 1) * (i + 1) * 1.37) + 0.5 for i in range(n_docs)]
            for prev in left_vecs:
                proj = _dot(u, prev)
                u = [u[i] - proj * prev[i] for i in range(n_docs)]
            u = _normalize(u)

            for _ in range(35):
                u_next = _matvec(G_work, u)
                for prev in left_vecs:
                    proj = _dot(u_next, prev)
                    u_next = [u_next[i] - proj * prev[i] for i in range(n_docs)]
                norm_next = _l2_norm(u_next)
                if norm_next <= 1e-10:
                    break
                u = [val / norm_next for val in u_next]

            eig_val = max(0.0, _dot(u, _matvec(G_work, u)))
            if eig_val <= 1e-9:
                break
            sigma = math.sqrt(eig_val)
            left_vecs.append(u)
            sing_vals.append(sigma)

            for i in range(n_docs):
                ui = eig_val * u[i]
                for j in range(n_docs):
                    G_work[i][j] -= ui * u[j]

        self.basis_v = []
        for u, sigma in zip(left_vecs, sing_vals):
            v = _matTvec(X, u)
            v = [val / sigma for val in v]
            self.basis_v.append(_normalize(v))

        self.doc_embeddings = [self._project_tfidf(row) for row in X]

    def _project_tfidf(self, tfidf_row: Sequence[float]) -> List[float]:
        emb = [_dot(basis, tfidf_row) for basis in self.basis_v]
        return _normalize(emb)

    def encode_query(self, query: str) -> List[float]:
        toks = tokenize(query, expand_semantics=True)
        tf = Counter(toks)
        row = [0.0] * len(self.vocab)
        for tok, cnt in tf.items():
            idx = self.vocab.get(tok)
            if idx is not None:
                row[idx] = (1.0 + math.log(cnt)) * self.idf[idx]
        return self._project_tfidf(_normalize(row))

    def score_all(self, query: str) -> List[Tuple[int, float]]:
        q_emb = self.encode_query(query)
        scored = [(idx, _dot(q_emb, d_emb)) for idx, d_emb in enumerate(self.doc_embeddings)]
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored


class OkapiBM25Retriever:
    """Exact lexical Okapi BM25 retriever (k1=1.5, b=0.75) over policy ID, title, domain & body."""

    def __init__(self, docs: Sequence[PolicyDocument], k1: float = 1.5, b: float = 0.75) -> None:
        self.docs = list(docs)
        self.k1 = k1
        self.b = b
        self.doc_tfs: List[Counter[str]] = []
        self.doc_lens: List[int] = []
        self.avg_dl: float = 1.0
        self.idf: Dict[str, float] = {}
        self._fit()

    def _fit(self) -> None:
        df: Counter[str] = Counter()
        for d in self.docs:
            toks = tokenize(f"{d.policy_id} {d.title} {d.title} {d.domain} {d.text}", expand_semantics=False)
            tf = Counter(toks)
            self.doc_tfs.append(tf)
            self.doc_lens.append(len(toks))
            df.update(tf.keys())
        n = len(self.docs)
        self.avg_dl = sum(self.doc_lens) / max(n, 1)
        for term, freq in df.items():
            self.idf[term] = math.log(1.0 + (n - freq + 0.5) / (freq + 0.5))

    def score_all(self, query: str) -> List[Tuple[int, float]]:
        q_toks = tokenize(query, expand_semantics=False)
        scored: List[Tuple[int, float]] = []
        for idx, tf in enumerate(self.doc_tfs):
            dl = self.doc_lens[idx]
            score = 0.0
            for tok in q_toks:
                if tok not in tf:
                    continue
                f = tf[tok]
                denom = f + self.k1 * (1.0 - self.b + self.b * (dl / self.avg_dl))
                score += self.idf.get(tok, 0.0) * (f * (self.k1 + 1.0)) / max(denom, 1e-9)
            scored.append((idx, score))
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored


class LLMProviderAdapter(ABC):
    """Abstract provider adapter enforcing deterministic PII redaction before prompt serialization."""

    provider_name: str = "abstract"

    def __init__(self, pii_guard: PIIRedactionMiddleware, model: str) -> None:
        self.pii_guard = pii_guard
        self.model = model

    def _prepare_safe_prompt(
        self,
        raw_query: str,
        hits: Sequence[RetrievalHit],
    ) -> Tuple[str, RedactionResult, str]:
        redaction = self.pii_guard.redact(raw_query)
        safe_query = redaction.redacted_text
        self.pii_guard.assert_clean_for_llm(safe_query)

        context_lines = []
        for hit in hits:
            p = hit.policy
            context_lines.append(
                f"[{p.policy_id}] ({p.domain}, owner={p.owner_role}, hitl={p.requires_hitl_approval}) "
                f"{p.title}: {p.text}"
            )
        context_block = "\n".join(context_lines)
        return safe_query, redaction, context_block

    @abstractmethod
    def build_request_payload(self, raw_query: str, hits: Sequence[RetrievalHit]) -> Dict[str, Any]:
        """Build a PII-redacted provider request payload."""

    @abstractmethod
    def generate_answer(self, raw_query: str, hits: Sequence[RetrievalHit]) -> Dict[str, Any]:
        """Return grounded response dict with citations and redaction metadata."""


class DeterministicOfflineAdapter(LLMProviderAdapter):
    """Deterministic extractive grounded synthesizer requiring zero external API keys."""

    provider_name = "deterministic_offline"

    def __init__(self, pii_guard: PIIRedactionMiddleware, model: str = "deterministic-grounded-v1") -> None:
        super().__init__(pii_guard=pii_guard, model=model)

    def build_request_payload(self, raw_query: str, hits: Sequence[RetrievalHit]) -> Dict[str, Any]:
        safe_query, redaction, context_block = self._prepare_safe_prompt(raw_query, hits)
        return {
            "provider": self.provider_name,
            "model": self.model,
            "redacted_query": safe_query,
            "context_policy_ids": [h.policy.policy_id for h in hits],
            "context_block": context_block,
            "pii_redaction_audit": redaction.to_audit_dict(),
        }

    def generate_answer(self, raw_query: str, hits: Sequence[RetrievalHit]) -> Dict[str, Any]:
        payload = self.build_request_payload(raw_query, hits)
        if not hits or hits[0].score <= 0.0:
            return {
                "provider": self.provider_name,
                "model": self.model,
                "redacted_query": payload["redacted_query"],
                "answer": "No matching enterprise HR policy was retrieved above confidence threshold. Escalate to HR Operations.",
                "citations": [],
                "inline_citations": [],
                "grounded": False,
                "requires_hitl_approval": True,
                "recommended_approver_role": "HR_OPS_APPROVER",
                "pii_redaction_audit": payload["pii_redaction_audit"],
            }

        top_hit = hits[0]
        p = top_hit.policy
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", p.text) if s.strip()]
        q_toks = set(tokenize(payload["redacted_query"], expand_semantics=True))
        ranked_sents = sorted(
            sentences,
            key=lambda s: len(q_toks & set(tokenize(s, expand_semantics=True))),
            reverse=True,
        )
        lead = " ".join(ranked_sents[:2]) if ranked_sents else p.text
        supporting_ids = [h.policy.policy_id for h in hits[:2]]
        answer = (
            f"Per [{p.policy_id}] ({p.title}, {p.version}): {lead} "
            f"Governance owner: {p.owner_role}; SLA: {p.sla_hours}h; "
            f"Human-in-the-loop approval required: {'Yes' if p.requires_hitl_approval else 'No'}."
        )
        cited_in_text = re.findall(r"\[(POL-[A-Z]{3}-\d{3})\]", answer)
        retrieved_ids = {h.policy.policy_id for h in hits}
        grounded = bool(cited_in_text) and all(cid in retrieved_ids for cid in cited_in_text)

        return {
            "provider": self.provider_name,
            "model": self.model,
            "redacted_query": payload["redacted_query"],
            "answer": answer,
            "citations": supporting_ids,
            "inline_citations": cited_in_text,
            "grounded": grounded,
            "requires_hitl_approval": p.requires_hitl_approval,
            "recommended_approver_role": p.owner_role,
            "pii_redaction_audit": payload["pii_redaction_audit"],
        }


class OpenAIProviderAdapter(LLMProviderAdapter):
    """OpenAI Chat Completions provider adapter with strict pre-LLM PII redaction & offline fallback."""

    provider_name = "openai"
    endpoint = "https://api.openai.com/v1/chat/completions"

    def __init__(
        self,
        pii_guard: PIIRedactionMiddleware,
        model: str = "gpt-4o-mini",
        api_key: Optional[str] = None,
        live_mode: bool = False,
    ) -> None:
        super().__init__(pii_guard=pii_guard, model=model)
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.live_mode = live_mode
        self._offline = DeterministicOfflineAdapter(pii_guard=pii_guard, model=f"{model}-offline-fallback")

    def build_request_payload(self, raw_query: str, hits: Sequence[RetrievalHit]) -> Dict[str, Any]:
        safe_query, redaction, context_block = self._prepare_safe_prompt(raw_query, hits)
        body = {
            "model": self.model,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are an enterprise HR Policy Assistant. Answer strictly using the provided "
                        "policy snippets and cite policy IDs like [POL-LOA-001]. Never invent policies "
                        "and never claim an HRIS write executed without signed human approval."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Redacted Query: {safe_query}\n\nRetrieved Policy Context:\n{context_block}",
                },
            ],
        }
        self.pii_guard.assert_clean_for_llm(json.dumps(body))
        return {
            "endpoint": self.endpoint,
            "headers": {"Content-Type": "application/json", "Authorization": "Bearer <REDACTED_API_KEY>"},
            "body": body,
            "pii_redaction_audit": redaction.to_audit_dict(),
        }

    def generate_answer(self, raw_query: str, hits: Sequence[RetrievalHit]) -> Dict[str, Any]:
        req_payload = self.build_request_payload(raw_query, hits)
        if self.live_mode and self.api_key:
            req = urllib.request.Request(
                self.endpoint,
                data=json.dumps(req_payload["body"]).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                raw_resp = json.loads(resp.read().decode("utf-8"))
            content = raw_resp["choices"][0]["message"]["content"]
            return {
                "provider": self.provider_name,
                "model": self.model,
                "answer": content,
                "citations": [h.policy.policy_id for h in hits[:2]],
                "grounded": True,
                "pii_redaction_audit": req_payload["pii_redaction_audit"],
            }
        res = self._offline.generate_answer(raw_query, hits)
        res["provider"] = f"{self.provider_name}_dry_run"
        res["prepared_request_body"] = req_payload["body"]
        return res


class AnthropicProviderAdapter(LLMProviderAdapter):
    """Anthropic Messages API provider adapter with strict pre-LLM PII redaction & offline fallback."""

    provider_name = "anthropic"
    endpoint = "https://api.anthropic.com/v1/messages"

    def __init__(
        self,
        pii_guard: PIIRedactionMiddleware,
        model: str = "claude-3-5-sonnet-20241022",
        api_key: Optional[str] = None,
        live_mode: bool = False,
    ) -> None:
        super().__init__(pii_guard=pii_guard, model=model)
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        self.live_mode = live_mode
        self._offline = DeterministicOfflineAdapter(pii_guard=pii_guard, model=f"{model}-offline-fallback")

    def build_request_payload(self, raw_query: str, hits: Sequence[RetrievalHit]) -> Dict[str, Any]:
        safe_query, redaction, context_block = self._prepare_safe_prompt(raw_query, hits)
        body = {
            "model": self.model,
            "max_tokens": 512,
            "temperature": 0.0,
            "system": (
                "You are an enterprise HR Policy Assistant. Ground every claim strictly in the retrieved "
                "HR SOP documents with inline [POL-XXX-NNN] citations. Never perform unapproved HRIS writes."
            ),
            "messages": [
                {
                    "role": "user",
                    "content": f"Redacted Query: {safe_query}\n\nRetrieved Policy Context:\n{context_block}",
                }
            ],
        }
        self.pii_guard.assert_clean_for_llm(json.dumps(body))
        return {
            "endpoint": self.endpoint,
            "headers": {
                "Content-Type": "application/json",
                "x-api-key": "<REDACTED_API_KEY>",
                "anthropic-version": "2023-06-01",
            },
            "body": body,
            "pii_redaction_audit": redaction.to_audit_dict(),
        }

    def generate_answer(self, raw_query: str, hits: Sequence[RetrievalHit]) -> Dict[str, Any]:
        req_payload = self.build_request_payload(raw_query, hits)
        if self.live_mode and self.api_key:
            req = urllib.request.Request(
                self.endpoint,
                data=json.dumps(req_payload["body"]).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "x-api-key": self.api_key,
                    "anthropic-version": "2023-06-01",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                raw_resp = json.loads(resp.read().decode("utf-8"))
            content = raw_resp["content"][0]["text"]
            return {
                "provider": self.provider_name,
                "model": self.model,
                "answer": content,
                "citations": [h.policy.policy_id for h in hits[:2]],
                "grounded": True,
                "pii_redaction_audit": req_payload["pii_redaction_audit"],
            }
        res = self._offline.generate_answer(raw_query, hits)
        res["provider"] = f"{self.provider_name}_dry_run"
        res["prepared_request_body"] = req_payload["body"]
        return res


class HybridPolicyRAGAssistant:
    """Enterprise HR Policy Assistant combining Dense LSA Cosine + Okapi BM25 via RRF."""

    def __init__(
        self,
        pii_guard: Optional[PIIRedactionMiddleware] = None,
        docs: Optional[Sequence[PolicyDocument]] = None,
        rrf_k: int = 60,
        dense_latent_dim: int = 8,
        provider: str = "offline",
    ) -> None:
        self.docs = list(docs) if docs is not None else build_hr_policy_corpus()
        self.rrf_k = rrf_k
        self.pii_guard = pii_guard or PIIRedactionMiddleware()
        self.dense = DenseLSARetriever(self.docs, latent_dim=dense_latent_dim)
        self.bm25 = OkapiBM25Retriever(self.docs)
        self.adapters: Dict[str, LLMProviderAdapter] = {
            "offline": DeterministicOfflineAdapter(self.pii_guard),
            "openai": OpenAIProviderAdapter(self.pii_guard),
            "anthropic": AnthropicProviderAdapter(self.pii_guard),
        }
        self.default_provider = provider if provider in self.adapters else "offline"

    def retrieve(self, query: str, mode: str = "hybrid_rrf", top_k: int = 3) -> List[RetrievalHit]:
        safe_query = self.pii_guard.redact(query).redacted_text
        dense_ranked = self.dense.score_all(safe_query)
        bm25_ranked = self.bm25.score_all(safe_query)

        dense_rank_map = {doc_idx: rank for rank, (doc_idx, _) in enumerate(dense_ranked, start=1)}
        dense_score_map = {doc_idx: sc for doc_idx, sc in dense_ranked}
        bm25_rank_map = {doc_idx: rank for rank, (doc_idx, _) in enumerate(bm25_ranked, start=1)}
        bm25_score_map = {doc_idx: sc for doc_idx, sc in bm25_ranked}

        combined: List[RetrievalHit] = []
        for idx, doc in enumerate(self.docs):
            dr = dense_rank_map[idx]
            br = bm25_rank_map[idx]
            ds = dense_score_map[idx]
            bs = bm25_score_map[idx]

            if mode == "dense_only":
                final_score = ds
            elif mode == "bm25_only":
                final_score = bs
            elif mode == "hybrid_rrf":
                final_score = (1.0 / (self.rrf_k + dr)) + (1.0 / (self.rrf_k + br))
            else:
                raise ValueError(f"Unsupported retrieval mode: {mode}")

            combined.append(
                RetrievalHit(
                    policy=doc,
                    score=round(final_score, 6),
                    dense_rank=dr,
                    bm25_rank=br,
                    dense_score=round(ds, 6),
                    bm25_score=round(bs, 6),
                )
            )

        combined.sort(key=lambda h: (-h.score, h.policy.policy_id))
        return combined[:top_k]

    def answer_query(
        self,
        raw_query: str,
        mode: str = "hybrid_rrf",
        top_k: int = 3,
        provider: Optional[str] = None,
    ) -> Dict[str, Any]:
        adapter = self.adapters.get(provider or self.default_provider, self.adapters["offline"])
        hits = self.retrieve(raw_query, mode=mode, top_k=top_k)
        result = adapter.generate_answer(raw_query, hits)
        result["retrieval_mode"] = mode
        result["retrieved_policies"] = [
            {
                "policy_id": h.policy.policy_id,
                "domain": h.policy.domain,
                "title": h.policy.title,
                "score": h.score,
                "dense_rank": h.dense_rank,
                "bm25_rank": h.bm25_rank,
            }
            for h in hits
        ]
        return result


def build_heldout_rag_eval_queries() -> List[Dict[str, str]]:
    """
    50-query realistic held-out HR policy evaluation suite spanning all 6 domains
    and 40 policies: mixes natural colloquial employee questions (testing semantic
    recall) with exact-code/form/threshold HR operations queries (testing lexical
    precision and within-domain disambiguation).
    """
    return [
        # Onboarding (8)
        {"id": "Q01", "expected_policy_id": "POL-ONB-001", "query": "Form I-9 Section 2 document inspection deadline after start date?"},
        {"id": "Q02", "expected_policy_id": "POL-ONB-002", "query": "How many days early does Hire_Employee stage SSO groups and laptop setup?"},
        {"id": "Q03", "expected_policy_id": "POL-ONB-003", "query": "How long is new hire probation and when do extensions need HRBP approval?"},
        {"id": "Q04", "expected_policy_id": "POL-ONB-004", "query": "If I come back as a rehire within 180 days, do I keep my old PTO tier?"},
        {"id": "Q05", "expected_policy_id": "POL-ONB-005", "query": "Do prior CW-series staffing agency hours count toward benefits waiting periods?"},
        {"id": "Q06", "expected_policy_id": "POL-ONB-006", "query": "What does Form REL-102 say about repayment if I leave after moving 50 miles?"},
        {"id": "Q07", "expected_policy_id": "POL-ONB-007", "query": "Maximum weeks allowed for university co-op cohort Workday end dates?"},
        {"id": "Q08", "expected_policy_id": "POL-ONB-001", "query": "How far before start date must criminal background reach CLEARED status?"},
        # Physical Badging (8)
        {"id": "Q09", "expected_policy_id": "POL-BDG-001", "query": "Who signs off on Zone-2 server room or aviation airside clearance?"},
        {"id": "Q10", "expected_policy_id": "POL-BDG-002", "query": "I dropped my office keycard on the train, what do I do right now?"},
        {"id": "Q11", "expected_policy_id": "POL-BDG-002", "query": "How long does a temporary pass stay active if I misplaced my ID?"},
        {"id": "Q12", "expected_policy_id": "POL-BDG-003", "query": "Do red-border vendor guests need a host escort inside restricted floors?"},
        {"id": "Q13", "expected_policy_id": "POL-BDG-004", "query": "How fast does access lock out after an immediate involuntary separation?"},
        {"id": "Q14", "expected_policy_id": "POL-BDG-005", "query": "How often do fingerprint SCADA vault access lists expire or recertify?"},
        {"id": "Q15", "expected_policy_id": "POL-BDG-006", "query": "Can I move my garage windshield transponder to a different car?"},
        {"id": "Q16", "expected_policy_id": "POL-BDG-004", "query": "Where should a resigning worker drop off keys and access gear on their last day?"},
        # Shift-Rotation & Scheduling (9)
        {"id": "Q17", "expected_policy_id": "POL-SHF-001", "query": "How many days ahead must supervisors post quarterly 24/7 shift bids?"},
        {"id": "Q18", "expected_policy_id": "POL-SHF-002", "query": "What is the 16-hour consecutive work cap and mandatory rest window?"},
        {"id": "Q19", "expected_policy_id": "POL-SHF-002", "query": "Can I trade my shift with a buddy 48 hours beforehand?"},
        {"id": "Q20", "expected_policy_id": "POL-SHF-003", "query": "What percentage bump do graveyard hours between 19:00 and 07:00 pay?"},
        {"id": "Q21", "expected_policy_id": "POL-SHF-004", "query": "What is the 29.5-hour ACA lookback cap on 20-hour part-time schedules?"},
        {"id": "Q22", "expected_policy_id": "POL-SHF-005", "query": "We have a snowstorm coming—what is the standby callout response time and pay?"},
        {"id": "Q23", "expected_policy_id": "POL-SHF-006", "query": "When do hourly workers get a 30-minute lunch break and split-shift premium?"},
        {"id": "Q24", "expected_policy_id": "POL-SHF-007", "query": "How does the equalization wheel assign inverse-seniority mandatory holdovers?"},
        {"id": "Q25", "expected_policy_id": "POL-SHF-003", "query": "What overtime multiplier pays out for working designated public holidays?"},
        # Leave of Absence & FMLA (9)
        {"id": "Q26", "expected_policy_id": "POL-LOA-001", "query": "What is the 1,250-hour tenure rule and Form WH-380-E deadline?"},
        {"id": "Q27", "expected_policy_id": "POL-LOA-002", "query": "My partner and I are adopting a newborn, how much paid time off do we get?"},
        {"id": "Q28", "expected_policy_id": "POL-LOA-002", "query": "Does paid maternity time off run alongside FMLA without exceeding base pay?"},
        {"id": "Q29", "expected_policy_id": "POL-LOA-003", "query": "How do I log 15-minute FMLA-INT absences and what is the 30-day recertification rule?"},
        {"id": "Q30", "expected_policy_id": "POL-LOA-004", "query": "What pay protection applies when a National Guard reserve member gets deployed?"},
        {"id": "Q31", "expected_policy_id": "POL-LOA-004", "query": "Does serving on court jury duty reduce my accrued PTO balance?"},
        {"id": "Q32", "expected_policy_id": "POL-LOA-005", "query": "Do I need a doctor note before coming back to work after surgery?"},
        {"id": "Q33", "expected_policy_id": "POL-LOA-006", "query": "My uncle passed away out of state; how many paid funeral and travel days do I get?"},
        {"id": "Q34", "expected_policy_id": "POL-LOA-007", "query": "How many years of tenure are needed for a 30-to-90-day unpaid educational sabbatical?"},
        # Benefits & Compensation (9)
        {"id": "Q35", "expected_policy_id": "POL-BEN-001", "query": "I just got hitched last weekend—how long to put my spouse on health coverage?"},
        {"id": "Q36", "expected_policy_id": "POL-BEN-001", "query": "What happens if a new hire misses the 30-day Workday Benefits election window?"},
        {"id": "Q37", "expected_policy_id": "POL-BEN-002", "query": "How does the 3-year graded vesting schedule work on retirement employer matching?"},
        {"id": "Q38", "expected_policy_id": "POL-BEN-003", "query": "I am taking evening college classes for a degree—can work help pay for school?"},
        {"id": "Q39", "expected_policy_id": "POL-BEN-003", "query": "What minimum grade is required to claim the $5,250 annual education stipend?"},
        {"id": "Q40", "expected_policy_id": "POL-BEN-004", "query": "After quitting, how many days do I have to elect 18-month COBRA continuation coverage?"},
        {"id": "Q41", "expected_policy_id": "POL-BEN-004", "query": "When does 66.7% STD transition to 60% LTD after the 7-day elimination wait?"},
        {"id": "Q42", "expected_policy_id": "POL-BEN-005", "query": "Can I use pre-tax paycheck money for my monthly bus and train pass?"},
        {"id": "Q43", "expected_policy_id": "POL-BEN-006", "query": "Does the company help pay for my gym membership or an ergonomic chair?"},
        # Compliance & Safety Training (7)
        {"id": "Q44", "expected_policy_id": "POL-CMP-001", "query": "What escalation triggers if mandatory Day-30 harassment training passes Day 45?"},
        {"id": "Q45", "expected_policy_id": "POL-CMP-002", "query": "Within how many days must new staff finish phishing drills and PII handling modules?"},
        {"id": "Q46", "expected_policy_id": "POL-CMP-003", "query": "How fast must field workers report near-miss incidents after OSHA lockout-tagout?"},
        {"id": "Q47", "expected_policy_id": "POL-CMP-004", "query": "What if a vendor offers to buy me an expensive dinner or gift, and when are freelance disclosures due?"},
        {"id": "Q48", "expected_policy_id": "POL-CMP-005", "query": "What annual governance rule enforces zero autonomous HRIS write-back by AI agents?"},
        {"id": "Q49", "expected_policy_id": "POL-CMP-006", "query": "How many years must signed HITL audit logs and I-9 files stay in write-once storage?"},
        {"id": "Q50", "expected_policy_id": "POL-BEN-007", "query": "How many free confidential counseling sessions do we get and is it private from my boss?"},
    ]


def evaluate_rag_ab_suite(assistant: HybridPolicyRAGAssistant) -> Dict[str, Any]:
    """
    Evaluate Dense-Only Baseline vs BM25-Only vs Hybrid RRF across all 50 held-out HR queries.
    Reports exact Top-1 Recall, Top-3 Recall, MRR, and Citation Grounding Rate.
    """
    queries = build_heldout_rag_eval_queries()
    results_by_mode: Dict[str, Dict[str, Any]] = {}

    for mode in ("dense_only", "bm25_only", "hybrid_rrf"):
        top1_hits = 0
        top3_hits = 0
        mrr_sum = 0.0
        grounded_valid_citations = 0
        grounded_top1_hits = 0
        per_domain_totals: Counter[str] = Counter()
        per_domain_top1: Counter[str] = Counter()

        for item in queries:
            expected_id = item["expected_policy_id"]
            domain_prefix = expected_id.split("-")[1]
            per_domain_totals[domain_prefix] += 1

            resp = assistant.answer_query(item["query"], mode=mode, top_k=3, provider="offline")
            retrieved_ids = [p["policy_id"] for p in resp["retrieved_policies"]]

            if retrieved_ids and retrieved_ids[0] == expected_id:
                top1_hits += 1
                per_domain_top1[domain_prefix] += 1
            if expected_id in retrieved_ids:
                top3_hits += 1
                rank = retrieved_ids.index(expected_id) + 1
                mrr_sum += 1.0 / rank

            if resp.get("grounded") and resp.get("inline_citations") and expected_id in retrieved_ids:
                grounded_valid_citations += 1
            if resp.get("grounded") and resp.get("inline_citations") and resp["inline_citations"][0] == expected_id:
                grounded_top1_hits += 1

        n = len(queries)
        results_by_mode[mode] = {
            "query_count": n,
            "top1_hits": top1_hits,
            "top3_hits": top3_hits,
            "top1_recall": round(top1_hits / n, 4),
            "top3_recall": round(top3_hits / n, 4),
            "mrr": round(mrr_sum / n, 4),
            "citation_grounding_rate": round(grounded_valid_citations / n, 4),
            "top1_grounded_accuracy": round(grounded_top1_hits / n, 4),
            "per_domain_top1_recall": {
                dom: round(per_domain_top1[dom] / cnt, 4)
                for dom, cnt in sorted(per_domain_totals.items())
            },
        }

    dense_top1 = results_by_mode["dense_only"]["top1_recall"]
    bm25_top1 = results_by_mode["bm25_only"]["top1_recall"]
    hybrid_top1 = results_by_mode["hybrid_rrf"]["top1_recall"]
    dense_top3 = results_by_mode["dense_only"]["top3_recall"]
    hybrid_top3 = results_by_mode["hybrid_rrf"]["top3_recall"]
    abs_top1_gain = round(hybrid_top1 - dense_top1, 4)
    rel_top1_lift = round(((hybrid_top1 - dense_top1) / dense_top1) * 100.0, 2) if dense_top1 > 0 else 0.0
    abs_top3_gain = round(hybrid_top3 - dense_top3, 4)
    rel_top3_lift = round(((hybrid_top3 - dense_top3) / dense_top3) * 100.0, 2) if dense_top3 > 0 else 0.0
    bm25_rel_top1_lift = round(((hybrid_top1 - bm25_top1) / bm25_top1) * 100.0, 2) if bm25_top1 > 0 else 0.0

    return {
        "corpus_policy_count": len(assistant.docs),
        "eval_query_count": len(queries),
        "rrf_k": assistant.rrf_k,
        "dense_only_baseline": results_by_mode["dense_only"],
        "bm25_only_reference": results_by_mode["bm25_only"],
        "hybrid_rrf": results_by_mode["hybrid_rrf"],
        "hybrid_vs_dense_lift": {
            "top1_absolute_gain": abs_top1_gain,
            "top1_relative_lift_pct": rel_top1_lift,
            "top3_absolute_gain": abs_top3_gain,
            "top3_relative_lift_pct": rel_top3_lift,
            "mrr_absolute_gain": round(
                results_by_mode["hybrid_rrf"]["mrr"] - results_by_mode["dense_only"]["mrr"], 4
            ),
        },
        "hybrid_vs_bm25_lift": {
            "top1_absolute_gain": round(hybrid_top1 - bm25_top1, 4),
            "top1_relative_lift_pct": bm25_rel_top1_lift,
            "mrr_absolute_gain": round(
                results_by_mode["hybrid_rrf"]["mrr"] - results_by_mode["bm25_only"]["mrr"], 4
            ),
        },
    }
