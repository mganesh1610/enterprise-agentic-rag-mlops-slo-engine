-- HR Operations HITL RAG & PII-Redacted Workflow Audit Schema (SQLite / PostgreSQL compatible)
-- Stores zero plaintext employee PII; all person identifiers are salted SHA-256 tokens.

CREATE TABLE IF NOT EXISTS workforce_profiles (
    employee_token TEXT PRIMARY KEY,
    department TEXT NOT NULL,
    job_title TEXT NOT NULL,
    full_or_part_time TEXT NOT NULL,
    salary_or_hourly TEXT NOT NULL,
    typical_hours INTEGER NOT NULL,
    shift_profile TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS hitl_approval_queue (
    approval_id TEXT PRIMARY KEY,
    trigger_id TEXT NOT NULL,
    workflow_type TEXT NOT NULL,
    employee_token TEXT NOT NULL,
    department TEXT NOT NULL,
    required_approver_role TEXT NOT NULL,
    policy_citations_json TEXT NOT NULL,
    payload_sha256 TEXT NOT NULL,
    webhook_channel TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at_epoch INTEGER NOT NULL,
    expires_at_epoch INTEGER NOT NULL,
    decided_at_epoch INTEGER,
    approver_id TEXT,
    decision TEXT
);

CREATE TABLE IF NOT EXISTS hris_commit_ledger (
    commit_id TEXT PRIMARY KEY,
    approval_id TEXT NOT NULL UNIQUE,
    workflow_type TEXT NOT NULL,
    employee_token TEXT NOT NULL,
    payload_sha256 TEXT NOT NULL,
    approver_id TEXT NOT NULL,
    approver_role TEXT NOT NULL,
    signature_prefix TEXT NOT NULL,
    committed_at_epoch INTEGER NOT NULL,
    FOREIGN KEY (approval_id) REFERENCES hitl_approval_queue(approval_id)
);

CREATE TABLE IF NOT EXISTS security_audit_events (
    event_id TEXT PRIMARY KEY,
    event_type TEXT NOT NULL,
    attack_vector TEXT,
    approval_id TEXT,
    reason TEXT NOT NULL,
    blocked INTEGER NOT NULL,
    created_at_epoch INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_hitl_status ON hitl_approval_queue(status, workflow_type);
CREATE INDEX IF NOT EXISTS idx_ledger_workflow ON hris_commit_ledger(workflow_type, committed_at_epoch);
CREATE INDEX IF NOT EXISTS idx_sec_events ON security_audit_events(event_type, blocked);

-- Analytical View: Workflow SLA, Approval Conversion & Zero-Unapproved-Write Invariant Audit
CREATE VIEW IF NOT EXISTS v_hr_hitl_workflow_summary AS
SELECT
    q.workflow_type,
    COUNT(*) AS total_staged_requests,
    SUM(CASE WHEN q.status = 'COMMITTED' THEN 1 ELSE 0 END) AS approved_commits,
    SUM(CASE WHEN q.status = 'REJECTED' THEN 1 ELSE 0 END) AS human_rejections,
    SUM(CASE WHEN q.status = 'PENDING_HUMAN_APPROVAL' THEN 1 ELSE 0 END) AS pending_requests,
    SUM(CASE WHEN l.commit_id IS NOT NULL AND q.decision != 'APPROVE' THEN 1 ELSE 0 END) AS unapproved_write_violations,
    ROUND(AVG(CASE WHEN q.decided_at_epoch IS NOT NULL THEN (q.decided_at_epoch - q.created_at_epoch) END), 2) AS avg_approval_latency_sec
FROM hitl_approval_queue q
LEFT JOIN hris_commit_ledger l ON q.approval_id = l.approval_id
GROUP BY q.workflow_type;
