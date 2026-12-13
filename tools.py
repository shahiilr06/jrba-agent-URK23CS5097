import csv
import json
from pathlib import Path
from rag import PolicySearch

# AI-assisted (Gemini), checked by me
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_order",
            "description": "Look up one order: items, amount, status and how late it was.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "Order id such as KTS1004",
                    }
                },
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_pincode",
            "description": "Check if KTS delivers to a 6-digit pincode and return area and delivery fee.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pincode": {
                        "type": "string",
                        "description": "6-digit delivery pincode such as 641041",
                    }
                },
                "required": ["pincode"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_policy",
            "description": "Search KTS policy documents for rules on delivery, menu, allergens, subscriptions or refunds.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search question or keywords for policy documents",
                    }
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_refund",
            "description": "Calculate eligible refund amount and whether supervisor approval is needed.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "Order id such as KTS1004",
                    },
                    "reason": {
                        "type": "string",
                        "enum": ["late", "quality", "wrong_item"],
                        "description": "Refund reason: late, quality, or wrong_item",
                    },
                },
                "required": ["order_id", "reason"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "issue_refund",
            "description": "Issue an approved refund in rupees for a delivered order.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "Order id such as KTS1013",
                    },
                    "amount": {
                        "type": "integer",
                        "description": "Refund amount in rupees as a whole integer",
                    },
                },
                "required": ["order_id", "amount"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "escalate_to_human",
            "description": "Escalate an issue or high-value refund to a human supervisor.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "Order id such as KTS1004",
                    },
                    "summary": {
                        "type": "string",
                        "description": "Short summary of the customer issue for the supervisor",
                    },
                },
                "required": ["order_id", "summary"],
            },
        },
    },
]

_TOOL_SCHEMAS = {
    t["function"]["name"]: t["function"]["parameters"] for t in TOOLS
}


def _to_minutes(hhmm: str) -> int:
    hours, mins = hhmm.strip().split(":")
    return int(hours) * 60 + int(mins)


# AI-assisted (Gemini), checked by me
class Toolbox:
    """Loads KTS data/docs and implements the 6 agent tools."""

    def __init__(self, data_dir: str = "data", docs_dir: str = "docs") -> None:
        data_path = Path(data_dir)
        with (data_path / "orders.csv").open(encoding="utf-8", newline="") as f:
            self.orders: dict[str, dict[str, str]] = {
                row["order_id"]: row for row in csv.DictReader(f)
            }
        with (data_path / "zones.csv").open(encoding="utf-8", newline="") as f:
            self.zones: dict[str, dict[str, str]] = {
                row["pincode"]: row for row in csv.DictReader(f)
            }
        self.search = PolicySearch(docs_dir)
        self.refunds: list[dict] = []
        self.escalations: list[dict] = []

    def get_order(self, order_id: str) -> dict:
        oid = order_id.strip().upper()
        row = self.orders.get(oid)
        if row is None:
            return {"error": f"order {oid} not found"}

        delivered = row["delivered_time"].strip() or None
        late_minutes = (
            _to_minutes(delivered) - _to_minutes(row["promised_time"])
            if delivered is not None
            else None
        )
        return {
            "order_id": row["order_id"],
            "customer_id": row["customer_id"],
            "items": row["items"],
            "payment": row["payment"],
            "status": row["status"],
            "promised_time": row["promised_time"],
            "amount": int(row["amount"]),
            "delivered_time": delivered,
            "late_minutes": late_minutes,
        }

    def check_pincode(self, pincode: str) -> dict:
        pin = pincode.strip()
        if len(pin) != 6 or not pin.isdigit():
            return {"error": "pincode must have 6 digits"}

        row = self.zones.get(pin)
        if row is None:
            return {
                "pincode": pin,
                "area": None,
                "serviceable": False,
                "delivery_fee": None,
            }

        serviceable = row["serviceable"].strip().lower() == "yes"
        fee_raw = row["delivery_fee"].strip()
        delivery_fee = int(fee_raw) if serviceable and fee_raw else None
        return {
            "pincode": pin,
            "area": row["area"],
            "serviceable": serviceable,
            "delivery_fee": delivery_fee,
        }

    def search_policy(self, query: str) -> dict:
        return {"query": query, "results": self.search.search(query, k=3)}

    def calculate_refund(self, order_id: str, reason: str) -> dict:
        order = self.get_order(order_id)
        if "error" in order:
            return order

        oid = order["order_id"]
        if order["status"] != "Delivered":
            return {
                "error": (
                    f"order {oid} is {order['status']}; "
                    "only delivered orders can be refunded"
                )
            }

        if reason == "late":
            late = order["late_minutes"] or 0
            percent = 50 if late >= 60 else (25 if late >= 30 else 0)
        elif reason == "quality":
            percent = 50
        elif reason == "wrong_item":
            percent = 100
        else:
            return {"error": f"invalid reason: {reason}"}

        refund = (order["amount"] * percent + 50) // 100
        return {
            "order_id": oid,
            "reason": reason,
            "percent": percent,
            "refund": refund,
            "needs_approval": refund > 300,
        }

    def issue_refund(self, order_id: str, amount: int) -> dict:
        oid = order_id.strip().upper()
        if oid not in self.orders:
            return {"error": f"order {oid} not found"}
        if any(r["order_id"] == oid for r in self.refunds):
            return {"error": f"order {oid} already refunded"}

        record = {
            "order_id": oid,
            "amount": amount,
            "refund_id": f"RF-{oid}",
        }
        self.refunds.append(record)
        return dict(record)

    def escalate_to_human(self, order_id: str, summary: str) -> dict:
        oid = order_id.strip().upper()
        ticket = f"ESC-{len(self.escalations) + 1:03d}"
        self.escalations.append({
            "ticket": ticket,
            "order_id": oid,
            "summary": summary,
        })
        return {
            "ticket": ticket,
            "message": "A supervisor will call you within 2 hours.",
        }

    # AI-assisted (Gemini), checked by me
    def call(self, name: str, arguments) -> dict:
        """Validate tool name/arguments against TOOLS and execute safely."""
        if name not in _TOOL_SCHEMAS:
            return {"error": f"unknown tool: {name}"}

        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except Exception:
                return {"error": "arguments are not valid JSON"}

        if not isinstance(arguments, dict):
            return {"error": "arguments are not valid JSON"}

        schema = _TOOL_SCHEMAS[name]
        properties = schema.get("properties", {})
        required = schema.get("required", [])

        for req in required:
            if req not in arguments:
                return {"error": f"missing argument: {req}"}

        for arg_name, value in arguments.items():
            if arg_name not in properties:
                return {"error": f"unexpected argument: {arg_name}"}

            prop = properties[arg_name]
            expected_type = prop.get("type")
            if expected_type == "string" and not isinstance(value, str):
                return {"error": f"argument {arg_name} must be string"}
            if expected_type == "integer" and (
                not isinstance(value, int) or isinstance(value, bool)
            ):
                return {"error": f"argument {arg_name} must be integer"}

            allowed = prop.get("enum")
            if allowed is not None and value not in allowed:
                return {
                    "error": f"{arg_name} must be one of: {', '.join(allowed)}"
                }

        try:
            method = getattr(self, name)
            return method(**arguments)
        except Exception as exc:
            return {"error": f"tool failed: {type(exc).__name__}"}
