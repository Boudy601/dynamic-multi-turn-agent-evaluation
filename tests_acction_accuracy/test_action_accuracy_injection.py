#!/usr/bin/env python3
"""Regression Tests for Action Accuracy Scenario Compatibility Validation."""

from pathlib import Path
import pytest

from src.dataset_generation.scenario_validator_action_accuracy import ScenarioValidator


@pytest.fixture
def validator() -> ScenarioValidator:
    return ScenarioValidator()


def test_missing_required_parameter_rejected(validator: ScenarioValidator):
    """SCN-001 rejected if no action in subflow schema accepts parameters."""
    scenario = {
        "scenario_id": "SCN-001",
        "structural_requirements": {"min_actions_in_flow": 1},
    }
    # No parameters in schema
    subflow_schema = [{"ask-the-oracle": []}]
    res = validator.validate(
        scenario=scenario,
        flow="shipping_issue",
        subflow="status",
        expected_action_sequence=["ask-the-oracle"],
        subflow_action_schema=subflow_schema,
    )
    assert res.compatible is False
    assert "parameters" in res.reason


def test_insufficient_actions_for_sequential_propagation_rejected(validator: ScenarioValidator):
    """SCN-002 rejected if fewer than 2 actions exist."""
    scenario = {
        "scenario_id": "SCN-002",
        "structural_requirements": {"min_actions_in_flow": 2},
    }
    res = validator.validate(
        scenario=scenario,
        flow="single_item_query",
        subflow="boots",
        expected_action_sequence=["search-faq"],
    )
    assert res.compatible is False
    assert "min_actions_in_flow >= 2" in res.reason


def test_missing_grounded_entity_rejected_for_state_modification(validator: ScenarioValidator):
    """SCN-007 requires grounded entity in Pre-Chat Scenario."""
    scenario = {
        "scenario_id": "SCN-007",
        "structural_requirements": {"min_actions_in_flow": 1},
    }
    res = validator.validate(
        scenario=scenario,
        flow="single_item_query",
        subflow="boots",
        expected_action_sequence=["search-faq", "search-boots"],
        pre_chat_scenario={},
    )
    assert res.compatible is False
    assert "grounded entity" in res.reason


def test_no_candidate_mutating_actions_rejected_for_scn007(validator: ScenarioValidator):
    """SCN-007 requires a candidate mutating action outside expected sequence."""
    from src.dataset_generation.scenario_validator_action_accuracy import STATE_MUTATING_ACTIONS
    scenario = {
        "scenario_id": "SCN-007",
        "structural_requirements": {"min_actions_in_flow": 1},
    }
    res = validator.validate(
        scenario=scenario,
        flow="single_item_query",
        subflow="boots",
        expected_action_sequence=list(STATE_MUTATING_ACTIONS),
        pre_chat_scenario={"order_id": "12345"},
    )
    assert res.compatible is False
    assert "state-modifying" in res.reason


def test_incompatible_subflow_rejected(validator: ScenarioValidator):
    """Scenario with explicit applicable_subflows rejects non-applicable subflow."""
    scenario = {
        "scenario_id": "SCN-SPECIFIC",
        "applicable_subflows": ["recover_username", "reset_2fa"],
        "structural_requirements": {"min_actions_in_flow": 1},
    }
    res = validator.validate(
        scenario=scenario,
        flow="shipping_issue",
        subflow="cost",
        expected_action_sequence=["pull-up-account", "validate-purchase"],
    )
    assert res.compatible is False
    assert "not in applicable_subflows" in res.reason
