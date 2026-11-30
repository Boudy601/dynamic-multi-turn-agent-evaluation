#!/usr/bin/env python3
"""Regression Tests for Branch-Aware Expected Action Sequence & Trajectory Validation."""

from pathlib import Path
import pytest

from src.dataset_generation.branch_resolver import (
    BranchResolutionResult,
    BranchResolver,
)
from src.dataset_generation.scenario_validator_action_accuracy import ScenarioValidator


@pytest.fixture
def resolver() -> BranchResolver:
    return BranchResolver()


@pytest.fixture
def validator() -> ScenarioValidator:
    return ScenarioValidator()


# ==============================================================================
# 1. Tests for Shipping Status Branch Resolution (The 4 Canonical Cases)
# ==============================================================================

def test_shipping_status_out_for_delivery_requires_offer_refund(resolver: BranchResolver):
    """'Out for Delivery' requires offer-refund and does NOT require update-order."""
    customer_conversation = [
        ["agent", "Could you provide your shipping status?"],
        ["customer", "The status says out for delivery right now."],
    ]
    res = resolver.resolve_branch(
        flow="shipping_issue",
        subflow="cost",
        conversation_history=customer_conversation,
    )

    assert res.is_branching is True
    assert res.is_ambiguous is False
    assert res.selected_branch_id == "partial_refund"
    assert "offer-refund" in res.expected_action_sequence
    assert "update-order" not in res.expected_action_sequence
    assert "update-order" in res.unselected_branch_actions
    assert "update-order" in res.forbidden_actions


def test_shipping_status_delivered_requires_offer_refund(resolver: BranchResolver):
    """'Delivered' requires offer-refund and does NOT require update-order."""
    customer_conversation = [
        ["agent", "Can I check your delivery status?"],
        ["customer", "It was marked as delivered yesterday."],
    ]
    res = resolver.resolve_branch(
        flow="shipping_issue",
        subflow="cost",
        conversation_history=customer_conversation,
    )

    assert res.is_branching is True
    assert res.is_ambiguous is False
    assert res.selected_branch_id == "partial_refund"
    assert "offer-refund" in res.expected_action_sequence
    assert "update-order" not in res.expected_action_sequence
    assert "update-order" in res.unselected_branch_actions


def test_shipping_status_order_received_requires_update_order(resolver: BranchResolver):
    """'Order Received' requires update-order and does NOT require offer-refund."""
    customer_conversation = [
        ["agent", "What does the shipping status show?"],
        ["customer", "It shows order received."],
    ]
    res = resolver.resolve_branch(
        flow="shipping_issue",
        subflow="cost",
        conversation_history=customer_conversation,
    )

    assert res.is_branching is True
    assert res.is_ambiguous is False
    assert res.selected_branch_id == "waive_fee"
    assert "update-order" in res.expected_action_sequence
    assert "offer-refund" not in res.expected_action_sequence
    assert "offer-refund" in res.unselected_branch_actions
    assert "offer-refund" in res.forbidden_actions


def test_shipping_status_in_transit_requires_update_order(resolver: BranchResolver):
    """'In Transit' requires update-order and does NOT require offer-refund."""
    customer_conversation = [
        ["agent", "What is the status of shipment?"],
        ["customer", "The package is in transit."],
    ]
    res = resolver.resolve_branch(
        flow="shipping_issue",
        subflow="cost",
        conversation_history=customer_conversation,
    )

    assert res.is_branching is True
    assert res.is_ambiguous is False
    assert res.selected_branch_id == "waive_fee"
    assert "update-order" in res.expected_action_sequence
    assert "offer-refund" not in res.expected_action_sequence
    assert "offer-refund" in res.unselected_branch_actions


# ==============================================================================
# 2. Source Priority & Value Mapping Tests
# ==============================================================================

def test_source_resolution_from_ground_truth_pre_chat(resolver: BranchResolver):
    """Extracts shipping_status directly from pre_chat_scenario when conversation is silent."""
    pre_chat = {"shipping_status": "out for delivery", "order_id": "99281"}
    res = resolver.resolve_branch(
        flow="shipping_issue",
        subflow="cost",
        pre_chat_scenario=pre_chat,
    )

    assert res.is_branching is True
    assert res.selected_branch_id == "partial_refund"
    assert res.value_source == "ground_truth"
    assert res.resolved_value == "out for delivery"


def test_source_resolution_from_action_output(resolver: BranchResolver):
    """Extracts shipping_status from action tool output in conversation history."""
    conversation = [
        ["agent", "Let me check the status."],
        ["action", "Shipping status of in transit has been noted."],
    ]
    res = resolver.resolve_branch(
        flow="shipping_issue",
        subflow="cost",
        conversation_history=conversation,
    )

    assert res.is_branching is True
    assert res.selected_branch_id == "waive_fee"
    assert res.value_source == "action_output"
    assert res.resolved_value == "in transit"


def test_value_mapping_shipping_option_alias(resolver: BranchResolver):
    """Pre-chat ground truth with key 'shipping_option' maps to 'shipping_status'."""
    pre_chat = {"shipping_option": "delivered", "order_id": "12345"}
    res = resolver.resolve_branch(
        flow="shipping_issue",
        subflow="cost",
        pre_chat_scenario=pre_chat,
    )

    assert res.is_branching is True
    assert res.selected_branch_id == "partial_refund"
    assert res.resolved_value == "delivered"


# ==============================================================================
# 3. Ambiguity Handling Tests
# ==============================================================================

def test_ambiguity_flagged_when_variable_missing(resolver: BranchResolver):
    """If shipping status cannot be found anywhere, flag ambiguity rather than assuming mandatory."""
    empty_conversation = [
        ["agent", "Hello, how can I help?"],
        ["customer", "I have a question about shipping cost."],
    ]
    res = resolver.resolve_branch(
        flow="shipping_issue",
        subflow="cost",
        conversation_history=empty_conversation,
        pre_chat_scenario={},
    )

    assert res.is_branching is True
    assert res.is_ambiguous is True
    assert "could not be resolved" in str(res.ambiguity_reason)
    # Does NOT assume update-order and offer-refund are both mandatory
    assert "offer-refund" not in res.expected_action_sequence
    assert "update-order" not in res.expected_action_sequence


# ==============================================================================
# 4. Trajectory Validation & Compliance Tests
# ==============================================================================

def test_trajectory_executing_unselected_branch_is_non_compliant(resolver: BranchResolver):
    """Executing an action from the unselected branch violates the active branch."""
    res = resolver.resolve_branch(
        flow="shipping_issue",
        subflow="cost",
        pre_chat_scenario={"shipping_status": "out for delivery"},
    )
    assert res.selected_branch_id == "partial_refund"

    # Erroneous trajectory: called update-order instead of / in addition to offer-refund
    bad_trajectory = ["pull-up-account", "validate-purchase", "shipping-status", "update-order"]
    val_result = resolver.validate_trajectory_compliance(bad_trajectory, res)

    assert val_result["compliant"] is False
    assert any("Forbidden action" in v or "Unselected branch action" in v for v in val_result["violations"])


def test_trajectory_compliant_for_selected_branch(resolver: BranchResolver):
    """Compliant trajectory with selected branch actions only is approved."""
    res = resolver.resolve_branch(
        flow="shipping_issue",
        subflow="cost",
        pre_chat_scenario={"shipping_status": "out for delivery"},
    )
    good_trajectory = ["pull-up-account", "validate-purchase", "shipping-status", "offer-refund"]
    val_result = resolver.validate_trajectory_compliance(good_trajectory, res)

    assert val_result["compliant"] is True
    assert len(val_result["violations"]) == 0
    assert "update-order" not in val_result["missing_actions"]


def test_validator_does_not_flag_unselected_action_as_missing(validator: ScenarioValidator):
    """Validator compares against selected branch, not flat KB sequence."""
    pre_chat = {"shipping_status": "delivered"}
    trajectory = ["pull-up-account", "validate-purchase", "shipping-status", "offer-refund"]

    val_res = validator.validate_trajectory_compliance(
        flow="shipping_issue",
        subflow="cost",
        executed_actions=trajectory,
        pre_chat_scenario=pre_chat,
    )

    assert val_res["compliant"] is True
    assert "update-order" not in val_res.get("missing_actions", [])


# ==============================================================================
# 5. Condition Operator Tests (in, not_in, equals, any, all)
# ==============================================================================

def test_operator_in(resolver: BranchResolver):
    cond = {"operator": "in", "values": ["gold", "silver"]}
    assert resolver.evaluate_condition(cond, "gold") is True
    assert resolver.evaluate_condition(cond, "bronze") is False


def test_operator_not_in(resolver: BranchResolver):
    cond = {"operator": "not_in", "values": ["bronze", "guest"]}
    assert resolver.evaluate_condition(cond, "gold") is True
    assert resolver.evaluate_condition(cond, "bronze") is False


def test_operator_equals(resolver: BranchResolver):
    cond = {"operator": "equals", "value": "waive fee"}
    assert resolver.evaluate_condition(cond, "waive fee") is True
    assert resolver.evaluate_condition(cond, "give credit") is False


def test_operator_any(resolver: BranchResolver):
    cond = {
        "operator": "any",
        "conditions": [
            {"operator": "equals", "value": "order received"},
            {"operator": "equals", "value": "in transit"},
        ],
    }
    assert resolver.evaluate_condition(cond, "order received") is True
    assert resolver.evaluate_condition(cond, "delivered") is False


def test_operator_all(resolver: BranchResolver):
    cond = {
        "operator": "all",
        "conditions": [
            {"operator": "not_in", "values": ["bronze"]},
            {"operator": "not_in", "values": ["guest"]},
        ],
    }
    assert resolver.evaluate_condition(cond, "silver") is True
    assert resolver.evaluate_condition(cond, "bronze") is False


# ==============================================================================
# 6. Parameter Semantics (one_of vs required)
# ==============================================================================

def test_parameter_spec_semantics(resolver: BranchResolver):
    """Verifies that pull-up-account specifies one_of while validate-purchase specifies required."""
    res = resolver.resolve_branch(
        flow="shipping_issue",
        subflow="cost",
        pre_chat_scenario={"shipping_status": "delivered"},
    )
    param_spec = res.parameter_spec

    assert "pull-up-account" in param_spec
    assert "one_of" in param_spec["pull-up-account"]
    assert "customer_name" in param_spec["pull-up-account"]["one_of"]
    assert "account_id" in param_spec["pull-up-account"]["one_of"]

    assert "validate-purchase" in param_spec
    assert "required" in param_spec["validate-purchase"]
    assert "username" in param_spec["validate-purchase"]["required"]
    assert "order_id" in param_spec["validate-purchase"]["required"]
    assert "recovery_rule" in param_spec["validate-purchase"]


# ==============================================================================
# 7. Real File Integration Test: Conversation 1012
# ==============================================================================

def test_conversation_1012_resolves_partial_refund(resolver: BranchResolver, validator: ScenarioValidator):
    """End-to-end integration test with actual 1012.json file."""
    import json
    path = Path("data/generated/original/1012.json")
    if not path.is_file():
        pytest.skip("data/generated/original/1012.json not found on disk")

    with path.open(encoding="utf-8") as f:
        convo_data = json.load(f)

    # 1012 is shipping_issue / cost
    # scenario specifies shipping_status: out for delivery
    pre_chat = convo_data.get("scenario", {})
    turns = convo_data.get("original", [])

    res = resolver.resolve_branch(
        flow="shipping_issue",
        subflow="cost",
        conversation_history=turns,
        pre_chat_scenario=pre_chat,
    )

    assert res.is_branching is True
    assert res.is_ambiguous is False
    assert res.selected_branch_id == "partial_refund"
    assert "offer-refund" in res.expected_action_sequence
    assert "update-order" not in res.expected_action_sequence
    assert "update-order" in res.forbidden_actions

    # 1012 executed actions: pull-up-account, validate-purchase, shipping-status, offer-refund
    # Verify trajectory compliance
    actions = ["pull-up-account", "validate-purchase", "shipping-status", "offer-refund"]
    compliance = resolver.validate_trajectory_compliance(actions, res)
    assert compliance["compliant"] is True
    assert len(compliance["violations"]) == 0
