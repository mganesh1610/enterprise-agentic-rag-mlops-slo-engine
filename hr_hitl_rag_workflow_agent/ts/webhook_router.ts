/**
 * TypeScript Webhook Client & Cryptographic HITL Approval Router
 *
 * Bridges staged HRIS approval requests from the Python FastAPI service to
 * Slack Block Kit and Microsoft Teams Adaptive Card webhooks, and signs/verifies
 * human approval callbacks using canonical HMAC-SHA256 matching `hitl_workflow.py`.
 *
 * Zero external npm dependencies (uses Node built-in `node:crypto` + `fetch`).
 * Executable directly under Node 22+:
 *   node hr_hitl_rag_workflow_agent/ts/webhook_router.ts --self-test
 */

import { createHash, createHmac, timingSafeEqual } from "node:crypto";

export type HRWorkflowType =
  | "ONBOARDING_PROVISION"
  | "BADGING_ACCESS_UPDATE"
  | "SHIFT_ROTATION_CHANGE"
  | "LEAVE_OF_ABSENCE_REQUEST";

export type ApprovalDecisionVerb = "APPROVE" | "REJECT";
export type ChatChannel = "slack" | "teams" | "both";

export interface RedactedApprovalCard {
  approval_id: string;
  workflow_type: HRWorkflowType;
  employee_token: string;
  department: string;
  required_approver_role: string;
  policy_citations: string[];
  redacted_summary: string;
  payload_sha256: string;
  expires_at_epoch: number;
}

export interface SignedHumanDecision {
  approval_id: string;
  decision: ApprovalDecisionVerb;
  approver_id: string;
  approver_role: string;
  payload_sha256: string;
  nonce: string;
  signed_at_epoch: number;
  signature_hmac_sha256: string;
  comment?: string;
}

export interface WebhookDispatchResult {
  channel: "slack" | "teams";
  mode: "live_http" | "dry_run";
  status_code: number;
  dispatched_payload_sha256: string;
  approval_id: string;
}

const RAW_PII_GUARD_PATTERNS: RegExp[] = [
  /\b\d{3}[-\s]\d{2}[-\s]\d{4}\b/, // SSN
  /\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b/, // Email
  /\b(?:BDG|EMP|WD)[-_]?\d{4,10}\b/i, // Badge / Employee ID
];

export function canonicalJson(value: unknown): string {
  if (value === null || typeof value !== "object") {
    return JSON.stringify(value);
  }
  if (Array.isArray(value)) {
    return `[${value.map((item) => canonicalJson(item)).join(",")}]`;
  }
  const obj = value as Record<string, unknown>;
  const sortedKeys = Object.keys(obj).sort();
  const entries = sortedKeys.map(
    (k) => `${JSON.stringify(k)}:${canonicalJson(obj[k])}`,
  );
  return `{${entries.join(",")}}`;
}

export function computePayloadSha256(payload: Record<string, unknown>): string {
  return createHash("sha256").update(canonicalJson(payload), "utf8").digest("hex");
}

export function canonicalSigningString(params: {
  approval_id: string;
  decision: ApprovalDecisionVerb;
  approver_id: string;
  approver_role: string;
  payload_sha256: string;
  nonce: string;
  signed_at_epoch: number;
}): string {
  return [
    params.approval_id,
    params.decision,
    params.approver_id,
    params.approver_role,
    params.payload_sha256,
    params.nonce,
    String(params.signed_at_epoch),
  ].join("|");
}

export function signApprovalDecision(
  secret: string,
  params: Omit<SignedHumanDecision, "signature_hmac_sha256">,
): SignedHumanDecision {
  const msg = canonicalSigningString(params);
  const sig = createHmac("sha256", secret).update(msg, "utf8").digest("hex");
  return { ...params, signature_hmac_sha256: sig };
}

export function verifyApprovalSignature(
  secret: string,
  decision: SignedHumanDecision,
): boolean {
  const expected = signApprovalDecision(secret, {
    approval_id: decision.approval_id,
    decision: decision.decision,
    approver_id: decision.approver_id,
    approver_role: decision.approver_role,
    payload_sha256: decision.payload_sha256,
    nonce: decision.nonce,
    signed_at_epoch: decision.signed_at_epoch,
  }).signature_hmac_sha256;

  const actualBuf = Buffer.from(decision.signature_hmac_sha256, "utf8");
  const expectedBuf = Buffer.from(expected, "utf8");
  if (actualBuf.length !== expectedBuf.length) {
    return false;
  }
  return timingSafeEqual(actualBuf, expectedBuf);
}

export function assertNoRawPIIInCard(card: RedactedApprovalCard): void {
  const serialized = JSON.stringify(card);
  for (const pat of RAW_PII_GUARD_PATTERNS) {
    if (pat.test(serialized)) {
      throw new Error(
        `Refusing webhook dispatch: unredacted PII pattern detected (${pat.source})`,
      );
    }
  }
}

export function buildSlackApprovalPayload(
  card: RedactedApprovalCard,
): Record<string, unknown> {
  assertNoRawPIIInCard(card);
  return {
    channel: `#hr-hitl-${card.workflow_type.toLowerCase().replaceAll("_", "-")}`,
    text: `[HITL Approval Required] ${card.workflow_type} (${card.approval_id})`,
    blocks: [
      {
        type: "header",
        text: {
          type: "plain_text",
          text: `HITL HRIS Approval Gate: ${card.workflow_type}`,
        },
      },
      {
        type: "section",
        fields: [
          { type: "mrkdwn", text: `*Approval ID:* \`${card.approval_id}\`` },
          { type: "mrkdwn", text: `*Employee Token:* \`${card.employee_token}\`` },
          { type: "mrkdwn", text: `*Department:* ${card.department}` },
          {
            type: "mrkdwn",
            text: `*Required Role:* \`${card.required_approver_role}\``,
          },
          {
            type: "mrkdwn",
            text: `*Policy Citations:* ${card.policy_citations.join(", ")}`,
          },
          {
            type: "mrkdwn",
            text: `*Payload SHA-256:* \`${card.payload_sha256.slice(0, 16)}\``,
          },
        ],
      },
      {
        type: "section",
        text: { type: "mrkdwn", text: `*Redacted Summary:* ${card.redacted_summary}` },
      },
      {
        type: "actions",
        elements: [
          {
            type: "button",
            style: "primary",
            text: { type: "plain_text", text: "Sign & Approve HRIS Write" },
            action_id: "hitl_approve",
            value: JSON.stringify({
              approval_id: card.approval_id,
              decision: "APPROVE",
              payload_sha256: card.payload_sha256,
            }),
          },
          {
            type: "button",
            style: "danger",
            text: { type: "plain_text", text: "Reject HRIS Write" },
            action_id: "hitl_reject",
            value: JSON.stringify({
              approval_id: card.approval_id,
              decision: "REJECT",
              payload_sha256: card.payload_sha256,
            }),
          },
        ],
      },
    ],
  };
}

export function buildTeamsApprovalPayload(
  card: RedactedApprovalCard,
): Record<string, unknown> {
  assertNoRawPIIInCard(card);
  return {
    type: "message",
    attachments: [
      {
        contentType: "application/vnd.microsoft.card.adaptive",
        content: {
          $schema: "http://adaptivecards.io/schemas/adaptive-card.json",
          type: "AdaptiveCard",
          version: "1.4",
          body: [
            {
              type: "TextBlock",
              size: "Medium",
              weight: "Bolder",
              text: `HITL HRIS Approval Required: ${card.workflow_type}`,
            },
            {
              type: "FactSet",
              facts: [
                { title: "Approval ID", value: card.approval_id },
                { title: "Employee Token", value: card.employee_token },
                { title: "Department", value: card.department },
                { title: "Required Role", value: card.required_approver_role },
                {
                  title: "Policy Citations",
                  value: card.policy_citations.join(", "),
                },
                {
                  title: "Payload SHA-256",
                  value: card.payload_sha256.slice(0, 16),
                },
              ],
            },
            { type: "TextBlock", wrap: true, text: card.redacted_summary },
          ],
          actions: [
            {
              type: "Action.Submit",
              title: "Sign & Approve",
              style: "positive",
              data: {
                approval_id: card.approval_id,
                decision: "APPROVE",
                payload_sha256: card.payload_sha256,
              },
            },
            {
              type: "Action.Submit",
              title: "Reject",
              style: "destructive",
              data: {
                approval_id: card.approval_id,
                decision: "REJECT",
                payload_sha256: card.payload_sha256,
              },
            },
          ],
        },
      },
    ],
  };
}

export async function dispatchApprovalWebhook(
  channel: "slack" | "teams",
  card: RedactedApprovalCard,
  webhookUrl?: string,
): Promise<WebhookDispatchResult> {
  const payload =
    channel === "slack"
      ? buildSlackApprovalPayload(card)
      : buildTeamsApprovalPayload(card);
  const digest = computePayloadSha256(payload);

  if (webhookUrl && /^https?:\/\//.test(webhookUrl)) {
    const resp = await fetch(webhookUrl, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    return {
      channel,
      mode: "live_http",
      status_code: resp.status,
      dispatched_payload_sha256: digest,
      approval_id: card.approval_id,
    };
  }

  return {
    channel,
    mode: "dry_run",
    status_code: 202,
    dispatched_payload_sha256: digest,
    approval_id: card.approval_id,
  };
}

async function runSelfTest(): Promise<void> {
  const secret = "hr-hitl-dev-signing-secret-v1";
  const mutation = {
    department: "CHICAGO DEPARTMENT OF AVIATION",
    provision_sso: true,
    workday_action: "Hire_Employee_Activate",
  };
  const payloadSha = computePayloadSha256(mutation);

  const card: RedactedApprovalCard = {
    approval_id: "APR-SELFTEST01",
    workflow_type: "ONBOARDING_PROVISION",
    employee_token: "TOK-A1B2C3D4E5F6",
    department: "CHICAGO DEPARTMENT OF AVIATION",
    required_approver_role: "HR_OPS_APPROVER",
    policy_citations: ["POL-ONB-002", "POL-ONB-001"],
    redacted_summary:
      "New hire provisioning for [REDACTED_NAME] awaiting signed HR approval.",
    payload_sha256: payloadSha,
    expires_at_epoch: 1767268800,
  };

  const slackResult = await dispatchApprovalWebhook("slack", card);
  const teamsResult = await dispatchApprovalWebhook("teams", card);

  const signed = signApprovalDecision(secret, {
    approval_id: card.approval_id,
    decision: "APPROVE",
    approver_id: "hr.ops.lead.01",
    approver_role: "HR_OPS_APPROVER",
    payload_sha256: payloadSha,
    nonce: "ts-nonce-001",
    signed_at_epoch: 1767226500,
  });

  const valid = verifyApprovalSignature(secret, signed);
  const forgedRejected = !verifyApprovalSignature(secret, {
    ...signed,
    signature_hmac_sha256: "0".repeat(64),
  });

  let piiBlocked = false;
  try {
    buildSlackApprovalPayload({
      ...card,
      redacted_summary: "Leaked email alice@example.org",
    });
  } catch {
    piiBlocked = true;
  }

  if (!valid || !forgedRejected || !piiBlocked) {
    console.error("TypeScript webhook_router self-test failed");
    process.exit(1);
  }

  console.log(
    JSON.stringify({
      status: "ok",
      payload_sha256: payloadSha,
      signature_hmac_sha256: signed.signature_hmac_sha256,
      signature_verified: valid,
      forged_signature_rejected: forgedRejected,
      raw_pii_blocked_in_card: piiBlocked,
      slack_dispatch: slackResult,
      teams_dispatch: teamsResult,
    }),
  );
}

if (process.argv.includes("--self-test")) {
  void runSelfTest();
}
