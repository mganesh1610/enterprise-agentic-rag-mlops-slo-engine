#!/usr/bin/env python3
"""Unit tests for deterministic workflow sequencing, approval gates, and rollback conservation."""
from __future__ import annotations

import unittest

from deterministic_workflow_governance.workflow_governance_engine import (
    SequencedWorkflowStep,
    WORKFLOW_DAG,
    run_deterministic_governance_audit,
    verify_topological_separation,
)


class TestDeterministicWorkflowGovernance(unittest.TestCase):
    def test_dag_enforces_decision_before_execution(self) -> None:
        self.assertTrue(verify_topological_separation(WORKFLOW_DAG))
        bad_dag = [
            SequencedWorkflowStep("exec_first", [], "execution", False),
            SequencedWorkflowStep("decision_after", ["exec_first"], "decision", False),
        ]
        self.assertFalse(verify_topological_separation(bad_dag))

    def test_governance_audit_conserves_rollback_state(self) -> None:
        summary = run_deterministic_governance_audit()
        self.assertTrue(summary["dag_decision_execution_separation_valid"])
        self.assertEqual(summary["workflows_executed"], 200)
        self.assertEqual(summary["rollback_state_conservation_pct"], 100.0)
        self.assertGreater(summary["rollback_events"], 0)
        self.assertGreater(summary["dead_letter_exceptions"], 0)


if __name__ == "__main__":
    unittest.main()
