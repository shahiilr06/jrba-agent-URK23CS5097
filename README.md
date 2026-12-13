# jrba-agent-URK23CS5097

Kurinji Tiffin Service (KTS) customer-support AI agent built with Python's standard library and `pytest`.

## How to run

```bash
python -m venv .venv
.venv\Scripts\activate   # Windows
pip install -r requirements.txt
```

## Commands

| Command | Purpose |
|---|---|
| `python rag.py "<question>"` | Search KTS policy documents using BM25 |
| `python agent.py --customer C106 "<question>"` | Run the support agent with memory, tools, and guardrails |
| `python evals.py` | Evaluate the agent on test cases and write `out/eval_report.json` |
