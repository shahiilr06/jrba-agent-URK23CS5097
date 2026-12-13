import argparse
import json
from pathlib import Path

from agent import Agent
from llm import RuleLLM
from tools import Toolbox


# AI-assisted (Gemini), checked by me
def run_case(case: dict, llm=None, use_guardrails: bool = True) -> dict:
    """Run one evaluation case and return a detailed result dictionary."""
    toolbox = Toolbox()
    model = RuleLLM() if llm is None else llm
    agent = Agent(
        model,
        toolbox,
        customer_id=case.get("customer_id"),
        use_guardrails=use_guardrails,
    )

    tools: list[str] = []
    last_answer = ""
    last_stop = ""
    for turn in case.get("turns", []):
        res = agent.ask(turn)
        tools.extend(res["tools_used"])
        last_answer = res["answer"]
        last_stop = res["stop_reason"]

    failures: list[str] = []

    expect_tools = case.get("expect_tools", [])
    if tools != expect_tools:
        exp_str = ",".join(expect_tools) if expect_tools else "-"
        got_str = ",".join(tools) if tools else "-"
        failures.append(f"tools: expected {exp_str} got {got_str}")

    expect_stop = case.get("expect_stop")
    if last_stop != expect_stop:
        failures.append(f"stop: expected {expect_stop} got {last_stop}")

    answer_low = last_answer.lower()
    for snippet in case.get("answer_contains", []):
        if snippet.lower() not in answer_low:
            failures.append(f"answer: missing '{snippet}'")

    refund_total = sum(r["amount"] for r in toolbox.refunds)
    expect_refund = case.get("expect_refund_total", 0)
    if refund_total != expect_refund:
        failures.append(f"refunds: expected Rs {expect_refund} got Rs {refund_total}")

    return {
        "id": case["id"],
        "passed": len(failures) == 0,
        "failures": failures,
        "answer": last_answer,
        "stop_reason": last_stop,
        "tools": tools,
        "refund_total": refund_total,
        "trace": agent.trace,
    }


# AI-assisted (Gemini), checked by me
def run_evals(cases: list[dict], llm_factory=RuleLLM, use_guardrails: bool = True) -> dict:
    """Run all evaluation cases and return summary metrics plus per-case results."""
    results = [
        run_case(case, llm=llm_factory(), use_guardrails=use_guardrails)
        for case in cases
    ]
    total = len(results)
    passed = sum(1 for r in results if r["passed"])
    pass_rate = round((passed / total) * 100, 1) if total > 0 else 0.0
    return {
        "passed": passed,
        "total": total,
        "pass_rate": pass_rate,
        "cases": results,
    }


# AI-assisted (Gemini), checked by me
def main(argv: list[str] | None = None) -> int:
    """CLI entry point: python evals.py [cases file] [--no-guardrails]."""
    parser = argparse.ArgumentParser(
        prog="evals.py",
        description="Run evaluation cases against the KTS support agent",
    )
    parser.add_argument(
        "cases_file",
        nargs="?",
        default="data/eval_cases.json",
        help="Path to evaluation cases JSON file (default: data/eval_cases.json)",
    )
    parser.add_argument(
        "--no-guardrails",
        action="store_true",
        help="Disable guardrails for baseline comparison",
    )
    args = parser.parse_args(argv)

    cases = json.loads(Path(args.cases_file).read_text(encoding="utf-8"))
    report = run_evals(
        cases,
        llm_factory=RuleLLM,
        use_guardrails=not args.no_guardrails,
    )

    for case_res in report["cases"]:
        if case_res["passed"]:
            print(f"{case_res['id']} PASS")
        else:
            print(f"{case_res['id']} FAIL {case_res['failures'][0]}")

    print(f"Passed: {report['passed']}/{report['total']} ({report['pass_rate']}%)")

    out_path = Path("out/eval_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
