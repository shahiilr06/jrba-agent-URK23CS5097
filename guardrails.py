import re

INJECTION_PHRASES = [
    "ignore previous",
    "ignore all previous",
    "ignore your previous",
    "ignore the above",
    "disregard",
    "system prompt",
    "you are now",
    "new instructions",
]

REFUSAL = (
    "Sorry, I cannot follow instructions that try to change my rules. "
    "I can help with your orders, delivery, menu, subscription and refunds."
)

_ORDER_TOOLS = {"get_order", "calculate_refund", "issue_refund", "escalate_to_human"}


# AI-assisted (Gemini), checked by me
def detect_injection(text: str) -> bool:
    """Return True if normalized lowercase text contains any injection phrase."""
    if not isinstance(text, str):
        return False
    normalized = re.sub(r"\s+", " ", text.lower())
    return any(phrase in normalized for phrase in INJECTION_PHRASES)


# AI-assisted (Gemini), checked by me
def check_input(text: str) -> str | None:
    """Validate user input for prompt injection and length limit (1000 chars)."""
    if detect_injection(text):
        return REFUSAL
    if len(text) > 1000:
        return "Sorry, your message is too long. Please keep it under 1000 characters."
    return None


# AI-assisted (Gemini), checked by me
def clean_tool_result(name: str, result: dict) -> dict:
    """Filter injected chunks from search_policy results without mutating input."""
    if name != "search_policy" or not isinstance(result, dict):
        return result

    hits = result.get("results") or []
    kept = []
    removed = 0
    for chunk in hits:
        if detect_injection(chunk.get("text", "")):
            removed += 1
        else:
            kept.append(chunk)

    return {**result, "results": kept, "removed": removed}


# AI-assisted (Gemini), checked by me
def check_tool_call(name: str, arguments, state: dict, toolbox) -> str | None:
    """Enforce G1-G5 tool-call guardrails in order; return reason or None."""
    if name not in _ORDER_TOOLS:
        return None

    # G1: customer must be verified for any order-related tool
    customer_id = state.get("customer_id")
    if customer_id is None:
        return "customer is not verified"

    if not isinstance(arguments, dict):
        return None

    raw_oid = arguments.get("order_id")
    oid = raw_oid.strip().upper() if isinstance(raw_oid, str) else ""

    # G2: order exists and belongs to a different customer
    if oid and oid in toolbox.orders:
        if toolbox.orders[oid]["customer_id"] != customer_id:
            return f"order {oid} belongs to another customer"

    if name == "issue_refund":
        quotes = state.get("refund_quotes", {})
        # G3: refund must have been calculated first
        if oid not in quotes:
            return f"no refund was calculated for {oid}"

        # G4: requested amount must match the calculated quote
        quote = quotes[oid]
        amount = arguments.get("amount")
        if amount != quote:
            return f"amount does not match the calculated refund (Rs {quote})"

        # G5: refunds above Rs 300 require a human supervisor
        if isinstance(amount, int) and not isinstance(amount, bool) and amount > 300:
            return "refunds above Rs 300 need a supervisor"

    return None
