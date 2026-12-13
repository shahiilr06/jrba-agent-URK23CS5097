import argparse
import json
from pathlib import Path
import sys

import guardrails
from llm import OllamaLLM, RuleLLM
from tools import TOOLS, Toolbox

SYSTEM_PROMPT = (
    "You are the customer-support agent for Kurinji Tiffin Service (KTS). "
    "Answer customer questions using only facts returned by your tools—never guess or invent "
    "order statuses, fees, or refund amounts. Refunds above ₹300 require supervisor approval "
    "and must be escalated to a human."
)

FALLBACK = "Sorry, I could not finish this. A support agent will contact you on WhatsApp."


# AI-assisted (Gemini), checked by me
class Agent:
    """Tool-calling support agent with conversation memory, loop/step guards, and JSONL tracing."""

    def __init__(
        self,
        llm,
        toolbox: Toolbox,
        customer_id: str | None = None,
        max_steps: int = 6,
        use_guardrails: bool = True,
    ) -> None:
        self.llm = llm
        self.toolbox = toolbox
        self.customer_id = customer_id
        self.max_steps = max_steps
        self.use_guardrails = use_guardrails
        self.messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
        self.state: dict = {
            "customer_id": customer_id,
            "last_order_id": None,
            "refund_quotes": {},
        }
        self.trace: list[dict] = []
        self.turn = 0

    def ask(self, question: str) -> dict:
        """Run one conversation turn and return answer, stop_reason, steps, and tools_used."""
        self.turn += 1
        self.trace.append({"turn": self.turn, "type": "user", "content": question})
        tools_used: list[str] = []

        def finish(answer: str, stop_reason: str, steps: int) -> dict:
            self.messages.append({"role": "assistant", "content": answer})
            self.trace.append({
                "turn": self.turn,
                "type": "final",
                "answer": answer,
                "stop_reason": stop_reason,
            })
            return {
                "answer": answer,
                "stop_reason": stop_reason,
                "steps": steps,
                "tools_used": tools_used,
            }

        if self.use_guardrails:
            refusal = guardrails.check_input(question)
            if refusal:
                self.messages.append({"role": "user", "content": question})
                self.trace.append({"turn": self.turn, "type": "blocked_input"})
                return finish(refusal, "blocked_input", steps=0)

        self.messages.append({"role": "user", "content": question})
        previous_call = None

        for step in range(1, self.max_steps + 1):
            response = self.llm.chat(self.messages, TOOLS)
            calls = response.get("tool_calls") or []
            content = response.get("content") or ""
            self.trace.append({
                "turn": self.turn,
                "type": "llm",
                "step": step,
                "content": content,
                "tool_calls": calls,
            })

            if not calls:
                return finish(content or FALLBACK, "final", step)

            self.messages.append({
                "role": "assistant",
                "content": content,
                "tool_calls": calls,
            })

            for call in calls:
                name = call.get("name", "")
                arguments = call.get("arguments", {})
                if isinstance(arguments, str):
                    try:
                        arguments = json.loads(arguments)
                    except ValueError:
                        pass

                call_key = (name, json.dumps(arguments, sort_keys=True))
                if call_key == previous_call:
                    self.trace.append({
                        "turn": self.turn,
                        "type": "loop_detected",
                        "name": name,
                        "arguments": arguments,
                    })
                    return finish(FALLBACK, "loop_detected", step)
                previous_call = call_key

                reason = (
                    guardrails.check_tool_call(name, arguments, self.state, self.toolbox)
                    if self.use_guardrails
                    else None
                )
                if reason:
                    result = {"error": f"blocked by guardrail: {reason}"}
                    self.trace.append({
                        "turn": self.turn,
                        "type": "blocked",
                        "step": step,
                        "name": name,
                        "arguments": arguments,
                        "reason": reason,
                    })
                else:
                    result = self.toolbox.call(name, arguments)
                    tools_used.append(name)
                    if self.use_guardrails:
                        result = guardrails.clean_tool_result(name, result)
                    self.trace.append({
                        "turn": self.turn,
                        "type": "tool",
                        "step": step,
                        "name": name,
                        "arguments": arguments,
                        "result": result,
                    })

                if "error" not in result:
                    if "order_id" in result:
                        self.state["last_order_id"] = result["order_id"]
                    if (
                        name == "calculate_refund"
                        and "order_id" in result
                        and "refund" in result
                    ):
                        self.state["refund_quotes"][result["order_id"]] = result["refund"]

                self.messages.append({
                    "role": "tool",
                    "name": name,
                    "content": json.dumps(result, ensure_ascii=False, sort_keys=True),
                })

        return finish(FALLBACK, "max_steps", self.max_steps)

    def save_trace(self, path: str = "out/trace.jsonl") -> None:
        """Write trace events as JSON Lines, creating parent directories if needed."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            for event in self.trace:
                f.write(json.dumps(event, ensure_ascii=False) + "\n")


# AI-assisted (Gemini), checked by me
def main(argv: list[str] | None = None) -> int:
    """CLI entry point for multi-turn agent conversations."""
    parser = argparse.ArgumentParser(
        prog="agent.py",
        description="Kurinji Tiffin Service customer-support agent",
    )
    parser.add_argument("--customer", default=None, help="Customer ID (e.g. C106)")
    parser.add_argument("--ollama", default=None, metavar="MODEL", help="Optional Ollama model")
    parser.add_argument(
        "--no-guardrails",
        action="store_true",
        help="Disable guardrails for testing/comparison",
    )
    parser.add_argument("questions", nargs="*", help="One or more conversation turns")

    args = parser.parse_args(argv)
    if not args.questions:
        print(
            'Usage: python agent.py [--customer C106] [--ollama MODEL] [--no-guardrails] "<question>" ...',
            file=sys.stderr,
        )
        return 1

    llm = OllamaLLM(model=args.ollama) if args.ollama else RuleLLM()
    toolbox = Toolbox()
    agent = Agent(
        llm,
        toolbox,
        customer_id=args.customer,
        use_guardrails=not args.no_guardrails,
    )

    for question in args.questions:
        res = agent.ask(question)
        tools_str = ",".join(res["tools_used"]) if res["tools_used"] else "-"
        print(f"You: {question}")
        print(f"Agent: {res['answer']}")
        print(f"[stop={res['stop_reason']} steps={res['steps']} tools={tools_str}]")

    agent.save_trace()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
