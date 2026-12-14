# Task 4 – Bug Fix Documentation

| # | Function | What goes wrong | Cause in the code | Fix | How I found it |
|---|---|---|---|---|---|
| 1 | `parse_tool_call` | Raises `JSONDecodeError` on nested `arguments` JSON | `text.find("}")` stopped at the inner `}` instead of the outer `}` | Used `json.JSONDecoder().raw_decode(text, start)` | `test_parse_tool_call_nested_flat_none_and_invalid` failed with `JSONDecodeError` |
| 2 | `trim_history` | Drops the system prompt (`messages[0]`) when trimming | Sliced `messages[-max_messages:]` without anchoring `messages[0]` | Kept `[messages[0]] + list(messages[-(max_messages - 1):])` | `test_trim_history_preserves_system_and_recent` got `['m6','m7','m8','m9']` instead of `['S','m7','m8','m9']` |
| 3 | `should_stop` | Raises `KeyError` when `"tool_calls"` is missing | Accessed `response["tool_calls"]` directly | Used `response.get("tool_calls")` | `test_should_stop_missing_and_empty_tool_calls` failed with `KeyError: 'tool_calls'` |
| 4 | `should_stop` | Allows an extra step when `step == max_steps` | Used `step > max_steps` instead of `step >= max_steps` | Changed condition to `step >= max_steps` | Starter test `test_should_stop_at_max_steps` failed (`assert False`) |
| 5 | `is_repeated_call` | Flags calls with different arguments as a repeated loop | Compared only `previous["name"] == current["name"]` | Compared both `.get("name")` and `.get("arguments", {})` | `test_is_repeated_call_name_and_arguments` returned `True` for `KTS1013` vs `KTS1014` |
| 6 | `estimate_tokens` | Undercounts token limits by rounding down | Used floor division `len(text) // 4` | Changed to `(len(text) + 3) // 4` (ceiling division) | `test_estimate_tokens_rounds_up` got `2` instead of `3` for `"abcdefghi"` |

---

## 1. Nested JSON Parsing
- **Original issue & impact:** `parse_tool_call(text)` located `{` with `text.find("{")` and `}` with `text.find("}")`. When a tool call contained nested JSON (such as `"arguments": {"order_id": "KTS1004"}`), `find("}")` stopped at the inner closing brace and raised `json.JSONDecodeError`.
- **Correction:** Replaced `find("}")` + `json.loads` with `json.JSONDecoder().raw_decode(text, start)`, which parses the complete outer JSON object regardless of nesting depth or trailing text (such as closing markdown fences), while still returning `None` when no `{` exists and raising `JSONDecodeError` on invalid JSON.
- **Test performed:** `test_parse_tool_call_nested_flat_none_and_invalid` in `tests/test_agent_utils.py`.

## 2. Conversation History Trimming
- **Why system message must be preserved:** `messages[0]` holds the agent's `SYSTEM_PROMPT` (Kurinji Tiffin Service rules: facts only from tools, refunds above ₹300 require a supervisor). Dropping it in long conversations causes the model to forget its rules.
- **Correction:** `trim_history(messages, max_messages)` now returns `list(messages)` when within the limit, and `[messages[0]] + list(messages[-(max_messages - 1):])` when trimming is needed (also safely handling `max_messages <= 1` and empty lists).
- **Test performed:** `test_trim_history_preserves_system_and_recent` in `tests/test_agent_utils.py`.

## 3. Agent Stopping Logic
- **Missing & empty `tool_calls`:** `response["tool_calls"]` raised `KeyError` if `"tool_calls"` was absent. Changing to `not response.get("tool_calls")` safely returns `True` for both missing and empty `tool_calls`.
- **Maximum step handling:** `step > max_steps` failed to stop when `step == max_steps` (e.g., step 6 of 6). Changing to `step >= max_steps` ensures the agent stops at the exact limit.
- **Tests performed:** `test_should_stop_at_max_steps` (`tests/test_agent.py`) and `test_should_stop_conditions` (`tests/test_agent_utils.py`).

## 4. Repeated Tool-call Detection
- **Why both name and arguments must be compared:** Checking only `name` incorrectly blocks valid consecutive calls to the same tool with different inputs (e.g., `get_order("KTS1004")` followed by `get_order("KTS1013")`).
- **Correction:** `is_repeated_call(previous, current)` now returns `True` only when both `name` and `arguments` match (Python dict `==` ignores key order), and `False` when `previous` or `current` is `None`.
- **Test performed:** `test_is_repeated_call_name_and_arguments` in `tests/test_agent_utils.py`.

## 5. Token Estimation
- **Ceiling calculation:** `len(text) // 4` rounded down, underestimating token usage for cost and context limits. Using `(len(text) + 3) // 4` (equivalent to `ceil(len(text) / 4)`) gives:
  - `0` chars → `0` tokens
  - `4` chars → `1` token
  - `8` chars → `2` tokens
  - `9` chars → `3` tokens
  - `25` chars (`"Where is my order KTS1013?"`) → `7` tokens
- **Test performed:** `test_estimate_tokens_rounds_up` in `tests/test_agent_utils.py`.

## 6. Phone Number Redaction
- **How it works:** `redact_phone(text)` in `agent_utils.py` uses `re.sub(r"\b[6-9]\d{9}\b", lambda m: "XXXXXX" + m.group(0)[-4:], text)` to mask the first 6 digits of 10-digit Indian mobile numbers (`9876543210` → `XXXXXX3210`) while leaving landlines (`044-2345678`) and short inputs untouched.
- **Inspection note:** Unlike the 6 buggy functions above, `redact_phone` in the starter file already matched the official specification (`XXXXXX3210`) and was left unchanged.
- **Test performed:** `test_redact_phone_matches_specification` in `tests/test_agent_utils.py`.

## 7. Testing Summary
- **Total number of tests:** 25
- **Test modules (5):**
  - `tests/test_agent.py` (8 tests)
  - `tests/test_agent_utils.py` (6 tests)
  - `tests/test_guardrails.py` (3 tests)
  - `tests/test_rag.py` (4 tests)
  - `tests/test_tools.py` (4 tests)
- **Actual `pytest` result:** `python -m pytest -v` → **`25 passed in 0.25s`**
- **GitHub Actions status:** Workflow configured in `.github/workflows/tests.yml` (runs `python -m pytest -v` on Python 3.12 on `push` and `pull_request`). Pending push to GitHub to observe the live Actions run.
