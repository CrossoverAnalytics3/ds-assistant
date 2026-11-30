"""The library as command-line tools, for coding agents (Devin and others) that reason for themselves.

    python -m dsa.tool list [--stage 9]           recipes: id, title, when to use
    python -m dsa.tool playbook 9                 the stage's questions, in order
    python -m dsa.tool show untied_numerator_check
    python -m dsa.tool profile --data weeks=weekly.csv
    python -m dsa.tool run untied_numerator_check --data weeks=weekly.csv --args '{"df": {"$data": "weeks"}, ...}'
    python -m dsa.tool check report.md            every number in the report against ./runs

Each run prints its record as JSON (run_id, ok, error, result) and saves it in ./runs.
{"$result": ["<run_id>", "<key>"]} in --args reads a value from an earlier logged run.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import core


def _runs(log_dir):
    recs = []
    for p in sorted(Path(log_dir).glob("*.json")):
        try:
            r = json.loads(p.read_text())
        except json.JSONDecodeError:
            continue
        if isinstance(r, dict) and "run_id" in r and "recipe" in r:
            recs.append(r)
    return recs


def main(argv=None, out=sys.stdout):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("list"); p.add_argument("--stage", type=int)
    p = sub.add_parser("playbook"); p.add_argument("stage", type=int)
    p = sub.add_parser("show"); p.add_argument("recipe")
    p = sub.add_parser("profile"); p.add_argument("--data", action="append", default=[]); p.add_argument("--no-samples", action="store_true")
    p = sub.add_parser("run"); p.add_argument("recipe"); p.add_argument("--data", action="append", default=[])
    p.add_argument("--args", required=True, help="JSON object, or @file.json"); p.add_argument("--log-dir", default="runs")
    p = sub.add_parser("check"); p.add_argument("report"); p.add_argument("--log-dir", default="runs")
    p.add_argument("--allow", default="", help="text whose numbers are allowed (the question)")
    a = ap.parse_args(argv)
    lib = core.default_library()

    if a.cmd == "list":
        for r in core.catalog(lib, stages=[a.stage] if a.stage else None):
            out.write(f"{r['id']:34} stage {r['stage']:>2}  {r['title']}\n    use when: {r['use_when']}\n")
    elif a.cmd == "playbook":
        pb = lib.playbooks.get(a.stage)
        if pb is None:
            out.write(f"no playbook for stage {a.stage}\n"); return 1
        out.write(pb.text)
    elif a.cmd == "show":
        if a.recipe not in lib.recipes:
            out.write(f"unknown recipe {a.recipe}\n"); return 1
        out.write(json.dumps(core.card_brief(lib, a.recipe), indent=1) + "\n\n" + lib.get(a.recipe).body)
    elif a.cmd == "profile":
        tables = core.load_tables(dict(x.split("=", 1) for x in a.data))
        out.write(json.dumps(core.profile(tables, samples=not a.no_samples), indent=1) + "\n")
    elif a.cmd == "run":
        raw = json.loads(Path(a.args[1:]).read_text() if a.args.startswith("@") else a.args)
        tables = core.load_tables(dict(x.split("=", 1) for x in a.data))
        prior = {r["run_id"]: r["result"] for r in _runs(a.log_dir) if r.get("ok") and isinstance(r.get("result"), dict)}
        rec = core.execute(lib, a.recipe, raw, tables, prior, a.log_dir)
        out.write(json.dumps(rec, indent=1) + "\n")
        return 0 if rec["ok"] else 2
    elif a.cmd == "check":
        res = core.grounding(Path(a.report).read_text(), _runs(a.log_dir), allowed_text=a.allow)
        out.write(json.dumps(res, indent=1) + "\n")
        return 0 if res["ok"] else 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
