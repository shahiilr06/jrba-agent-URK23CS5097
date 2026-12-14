import json
import pytest

import agent_utils


def test_parse_tool_call_nested_flat_none_and_invalid():
    nested = 'Action: {"name": "get_order", "arguments": {"order_id": "KTS1004"}}'
    assert agent_utils.parse_tool_call(nested) == ("get_order", {"order_id": "KTS1004"})
    assert agent_utils.parse_tool_call('{"name": "ping"}') == ("ping", {})
    assert agent_utils.parse_tool_call("I will answer directly.") is None

    with pytest.raises(json.JSONDecodeError):
        agent_utils.parse_tool_call('Action: {"name": "get_order", bad}')


def test_trim_history_preserves_system_message():
    msgs = [{"role": "system", "content": "S"}] + [
        {"role": "user", "content": f"m{i}"} for i in range(1, 10)
    ]
    assert [m["content"] for m in agent_utils.trim_history(msgs, 4)] == ["S", "m7", "m8", "m9"]
    assert [m["content"] for m in agent_utils.trim_history(msgs[:3], 4)] == ["S", "m1", "m2"]
    assert agent_utils.trim_history([], 4) == []


def test_should_stop_conditions():
    assert agent_utils.should_stop(2, 6, {"content": "Hi"}) is True
    assert agent_utils.should_stop(1, 6, {"content": "Done", "tool_calls": []}) is True
    tc = {"content": "", "tool_calls": [{"name": "get_order", "arguments": {}}]}
    assert agent_utils.should_stop(6, 6, tc) is True
    assert agent_utils.should_stop(5, 6, tc) is False


def test_is_repeated_call_checks_name_and_arguments():
    c1 = {"name": "get_order", "arguments": {"order_id": "KTS1004"}}
    c2 = {"name": "get_order", "arguments": {"order_id": "KTS1013"}}
    c1_reordered = {"name": "get_order", "arguments": {"order_id": "KTS1004"}}
    diff_tool = {"name": "escalate_to_human", "arguments": {"order_id": "KTS1004"}}

    assert agent_utils.is_repeated_call(None, c1) is False
    assert agent_utils.is_repeated_call(c1, c1_reordered) is True
    assert agent_utils.is_repeated_call(c1, c2) is False
    assert agent_utils.is_repeated_call(c1, diff_tool) is False


def test_estimate_tokens_rounds_up():
    assert agent_utils.estimate_tokens("") == 0
    assert agent_utils.estimate_tokens("abcd") == 1
    assert agent_utils.estimate_tokens("abcdefghi") == 3
    assert agent_utils.estimate_tokens("Where is my order KTS1013?") == 7


def test_redact_phone_masks_indian_mobile_numbers():
    assert agent_utils.redact_phone("Call 9876543210 or 044-2345678") == (
        "Call XXXXXX3210 or 044-2345678"
    )
    assert agent_utils.redact_phone("12345") == "12345"
