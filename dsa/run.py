"""Drive the library with any LLM: plan, fill arguments, run, explain, check.

    python -m dsa.run --question "Why did attach rise in Q3?" --data weeks=weekly.csv \\
        --provider openai --base-url https://your-gateway/v1 --model your-model

The model chooses recipes and writes JSON arguments. The library validates and runs
them, logs each result under a run ID in ./runs, and checks every number in the
model's write-up against the logged results. The report lands in ./runs/report-<id>.md.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import core
from .library import Library

RULES = (Path(__file__).resolve().parent.parent / "prompts" / "analyst_rules.md").read_text()


class Analyst:
    def __init__(self, call_llm, lib: Library | None = None, log_dir="runs", max_steps: int = 4,
                 max_retries: int = 2, samples: bool = True, rules: str = RULES):
        self.call, self.lib = call_llm, lib or core.default_library()
        self.log_dir, self.max_steps, self.max_retries = log_dir, max_steps, max_retries
        self.samples, self.rules = samples, rules
        self.transcript: list[dict] = []

    # ---- one model call that must return JSON, with retries that show the error
    def _ask_json(self, phase: str, prompt: str):
        last = None
        for attempt in range(self.max_retries + 1):
            p = prompt if last is None else f"{prompt}\n\nYour previous reply couldn't be used: {last}\nReply again with JSON only."
            reply = self.call(f"{self.rules}\n\nPHASE: {phase}\n\n{p}")
            self.transcript.append({"phase": phase, "prompt": p, "reply": reply})
            try:
                return core.extract_json(reply)
            except ValueError as e:
                last = str(e)
        raise RuntimeError(f"{phase}: no usable JSON after {self.max_retries + 1} tries")

    def ask(self, question: str, tables: dict, stage: int | None = None, context: str = "") -> dict:
        tables = core.load_tables(tables)
        prof = core.profile(tables, samples=self.samples)
        cat = core.catalog(self.lib, stages=[stage] if stage else None)
        plan = self._ask_json("plan", "\n".join([
            f"QUESTION: {question}", f"CONTEXT: {context or 'none given'}",
            "DATA: " + json.dumps(prof), "CATALOG: " + json.dumps(cat),
            f'Reply with {{"clarify": ["question", ...]}} if you must, or with '
            f'{{"hypotheses": [{{"name": "...", "held_by": "...", "would_embarrass_it": "..."}}], '
            f'"steps": [{{"recipe": "<id>", "why": "<which hypotheses its result separates>"}}]}} '
            f'with at least 3 hypotheses and 1 to {self.max_steps} recipes, in order.']))
        if plan.get("clarify"):
            return self._finish(question, plan=plan, records=[], answer=None, check=None, clarify=plan["clarify"])
        steps = [s for s in plan.get("steps", [])][: self.max_steps]
        records, results = [], {}
        for s in steps:
            rid = s.get("recipe")
            if rid not in self.lib.recipes:
                records.append({"run_id": None, "recipe": rid, "ok": False, "error": "not a recipe in the catalog", "why": s.get("why")})
                continue
            records.append(self._fill_and_run(question, rid, s.get("why", ""), tables, prof, results, records))
        answer = self._explain(question, context, records)
        check = core.grounding(answer.get("text", ""), records, allowed_text=question + " " + context)
        return self._finish(question, plan=plan, records=records, answer=answer, check=check)

    def _fill_and_run(self, question, rid, why, tables, prof, results, prior):
        brief = core.card_brief(self.lib, rid)
        done = [{"run_id": r["run_id"], "recipe": r["recipe"], "result": r.get("result")} for r in prior if r.get("ok")]
        base = "\n".join([
            f"QUESTION: {question}", f"RECIPE: {json.dumps(brief)}", "DATA: " + json.dumps(prof),
            "EARLIER RUNS: " + json.dumps(done)[:20000],
            'Arguments may reference {"$data": "<table>"}, {"$column": ["<table>", "<column>"]} or '
            '{"$result": ["<run_id>", "<key>"]}. Answer each precheck honestly: met, not met, or unknown.',
            'Reply with {"args": {...}, "prechecks": [{"check": "...", "status": "met|not met|unknown", "note": "..."}]}'])
        err = None
        for _ in range(self.max_retries + 1):
            prompt = base if err is None else f"{base}\n\nThat attempt failed: {err}\nFix the arguments."
            try:
                reply = self._ask_json(f"fill {rid}", prompt)
            except RuntimeError as e:
                return {"run_id": None, "recipe": rid, "ok": False, "error": str(e), "why": why}
            pre = reply.get("prechecks", [])
            if any(str(p.get("status", "")).lower() == "not met" for p in pre if isinstance(p, dict)):
                return {"run_id": None, "recipe": rid, "ok": False, "why": why, "prechecks": pre,
                        "error": "skipped: a precheck isn't met"}
            rec = core.execute(self.lib, rid, reply.get("args", {}), tables, results, self.log_dir)
            rec.update(why=why, prechecks=pre)
            if rec["ok"]:
                return rec
            err = rec["error"]
        return rec

    def _explain(self, question, context, records):
        runs = [{"run_id": r["run_id"], "recipe": r["recipe"], "ok": r["ok"], "error": r.get("error"),
                 "result": r.get("result"),
                 "read_it": core.card_section(self.lib, r["recipe"], "Read it") if r["recipe"] in self.lib.recipes else "",
                 "report_as": core.card_section(self.lib, r["recipe"], "Report as") if r["recipe"] in self.lib.recipes else ""}
                for r in records]
        return self._ask_json("explain", "\n".join([
            f"QUESTION: {question}", f"CONTEXT: {context or 'none given'}",
            "RESULTS_JSON: " + json.dumps(runs)[:60000],
            'Write the answer following the rules. Cite run IDs. Use only numbers from RESULTS_JSON or the question.',
            'Reply with {"text": "<markdown answer>", "not_proven": ["..."], "next_steps": ["..."]}']))

    def _finish(self, question, plan, records, answer, check, clarify=None):
        Path(self.log_dir).mkdir(parents=True, exist_ok=True)
        rid = (records[0]["run_id"] if records and records[0].get("run_id") else "session") + "-report"
        lines = [f"# {question}", ""]
        if clarify:
            lines += ["**The model needs answers before it can start:**", ""] + [f"- {q}" for q in clarify]
        else:
            hyps = (plan or {}).get("hypotheses") or []
            if hyps:
                lines += ["## Hypotheses on the table", "", "| Hypothesis | Held by | What would embarrass it |", "|---|---|---|"]
                lines += [f"| {h.get('name', '')} | {h.get('held_by', '')} | {h.get('would_embarrass_it', '')} |" for h in hyps if isinstance(h, dict)] + [""]
            else:
                lines += ["_The model named no rival hypotheses._", ""]
            lines += ["## Answer", "", answer.get("text", ""), ""]
            if answer.get("not_proven"):
                lines += ["## What this doesn't prove", ""] + [f"- {x}" for x in answer["not_proven"]] + [""]
            if answer.get("next_steps"):
                lines += ["## Next", ""] + [f"- {x}" for x in answer["next_steps"]] + [""]
            lines += ["## Number check", "",
                      f"{check['checked']} numbers checked against the run log; "
                      + ("all match." if check["ok"] else f"**not found in any result: {', '.join(check['unverified'])}**"), ""]
            lines += ["## Runs", "", "| Run ID | Recipe | Status | Why |", "|---|---|---|---|"]
            lines += [f"| {r.get('run_id') or '-'} | {r['recipe']} | {'ok' if r['ok'] else r.get('error')} | {r.get('why', '')} |" for r in records]
        path = Path(self.log_dir) / f"report-{rid}.md"
        path.write_text("\n".join(lines))
        (Path(self.log_dir) / f"transcript-{rid}.json").write_text(json.dumps(self.transcript, indent=1)[:2_000_000])
        return {"question": question, "plan": plan, "records": records, "answer": answer, "check": check,
                "clarify": clarify, "report_path": str(path)}


def main(argv=None):
    from .llm import make_call_llm
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--question", required=True)
    ap.add_argument("--data", action="append", default=[], help="name=path, repeatable")
    ap.add_argument("--context", default="", help="definitions, dates, the decision; or @file.md")
    ap.add_argument("--stage", type=int)
    ap.add_argument("--provider", default="openai", choices=["openai", "claude", "command", "manual"])
    ap.add_argument("--base-url"); ap.add_argument("--model"); ap.add_argument("--api-key-env", default="LLM_API_KEY")
    ap.add_argument("--command", help="for --provider command: the program to run, as one string")
    ap.add_argument("--no-samples", action="store_true", help="send column names and types only, no values")
    ap.add_argument("--log-dir", default="runs")
    a = ap.parse_args(argv)
    kw = {}
    if a.provider == "openai":
        kw = dict(base_url=a.base_url, model=a.model, api_key_env=a.api_key_env)
    elif a.provider == "command":
        kw = dict(command=a.command.split())
    elif a.provider == "claude" and a.model:
        kw = dict(model=a.model)
    call = make_call_llm(a.provider, **kw)
    ctx = Path(a.context[1:]).read_text() if a.context.startswith("@") else a.context
    tables = dict(x.split("=", 1) for x in a.data)
    out = Analyst(call, log_dir=a.log_dir, samples=not a.no_samples).ask(a.question, tables, stage=a.stage, context=ctx)
    print(Path(out["report_path"]).read_text())


if __name__ == "__main__":
    main()
