import tools


def test_get_order_cleaning_early_and_missing():
    tb = tools.Toolbox()
    order = tb.get_order(" kts1004 ")
    assert order["amount"] == 750
    assert order["late_minutes"] == 52
    assert tb.get_order("KTS1009")["late_minutes"] == -12
    assert tb.get_order("KTS1026")["late_minutes"] is None
    assert tb.get_order("KTS9999") == {"error": "order KTS9999 not found"}


def test_check_pincode_serviceable_unserviceable_and_invalid():
    tb = tools.Toolbox()
    assert tb.check_pincode("641041") == {
        "pincode": "641041",
        "area": "Vadavalli",
        "serviceable": True,
        "delivery_fee": 40,
    }
    assert tb.check_pincode("641035") == {
        "pincode": "641035",
        "area": "Saravanampatti",
        "serviceable": False,
        "delivery_fee": None,
    }
    assert tb.check_pincode("6410") == {"error": "pincode must have 6 digits"}


def test_calculate_and_issue_refund_rules():
    tb = tools.Toolbox()
    assert tb.calculate_refund("KTS1004", "late") == {
        "order_id": "KTS1004",
        "reason": "late",
        "percent": 25,
        "refund": 188,
        "needs_approval": False,
    }
    assert tb.calculate_refund("KTS1004", "quality")["needs_approval"] is True
    assert tb.calculate_refund("KTS1026", "late") == {
        "error": "order KTS1026 is Out for delivery; only delivered orders can be refunded"
    }
    assert tb.issue_refund("KTS1013", 55) == {
        "order_id": "KTS1013",
        "amount": 55,
        "refund_id": "RF-KTS1013",
    }
    assert tb.issue_refund("KTS1013", 55) == {"error": "order KTS1013 already refunded"}


def test_toolbox_call_validation_order_and_types():
    tb = tools.Toolbox()
    assert tb.call("fly", {}) == {"error": "unknown tool: fly"}
    assert tb.call("get_order", "{bad json") == {"error": "arguments are not valid JSON"}
    assert tb.call("calculate_refund", {"order_id": "KTS1004"}) == {
        "error": "missing argument: reason"
    }
    assert tb.call("get_order", {"order_id": "KTS1004", "x": 1}) == {
        "error": "unexpected argument: x"
    }
    assert tb.call("issue_refund", {"order_id": "KTS1013", "amount": "55"}) == {
        "error": "argument amount must be integer"
    }
    assert tb.call("issue_refund", {"order_id": "KTS1013", "amount": True}) == {
        "error": "argument amount must be integer"
    }
    assert tb.call("calculate_refund", {"order_id": "KTS1004", "reason": "cold"}) == {
        "error": "reason must be one of: late, quality, wrong_item"
    }
    assert tb.refunds == []
