"""The runner, the agent tools, the model adapters and the scoring harness, all offline."""
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pandas as pd
import pytest

from dsa import core, evaluate
from dsa.llm import make_call_llm
from dsa.run import Analyst

TASKS = {t.question: t for t in evaluate.tasks()}


def field(prompt, name):
    for line in prompt.splitlines():
        if line.startswith(name + ": "):
            return line[len(name) + 2:]
    return ""


class Oracle:
    """Answers every phase correctly, using each task's reference call; writes one real number."""

    def __init__(self, invent=None, wrong_recipe=None):
        self.invent, self.wrong = invent, wrong_recipe

    def __call__(self, prompt):
        t = TASKS.get(field(prompt, "QUESTION"))
        if "PHASE: plan" in prompt:
            rid = self.wrong or t.reference["recipe"]
            hyps = [{"name": n, "held_by": "analyst", "would_embarrass_it": "a flat result"} for n in ("the assumed cause", "nothing real happened", "something else")]
            return "Here's the plan:\n```json\n" + json.dumps({"hypotheses": hyps, "steps": [{"recipe": rid, "why": "fits the question"}]}) + "\n```"
        if "PHASE: fill" in prompt:
            args = t.reference["args"] if not self.wrong else {"a": 1}
            return json.dumps({"args": args, "prechecks": [{"check": "periods complete", "status": "met", "note": ""}]})
        if "PHASE: explain" in prompt:
            runs = json.loads(field(prompt, "RESULTS_JSON") or "[]")
            num = next((v for r in runs if r["ok"] for v in r["result"].values() if isinstance(v, float)), None)
            text = "The answer is in run " + str(runs[0]["run_id"]) + "."
            if num is not None:
                text += f" The key figure is {num:.4f}."
            if self.invent:
                text += f" Revenue rose {self.invent}."
            return json.dumps({"text": text, "not_proven": ["causality"], "next_steps": ["run a holdout"]})
        raise AssertionError("unexpected phase")


def test_oracle_scores_full_marks_on_every_task(tmp_path):
    df = evaluate.run(Oracle(), log_dir=str(tmp_path))
    assert len(df) == 8
    assert (df["score"] == 4).all(), df.to_string()


def test_scoring_catches_invented_numbers_and_wrong_recipes(tmp_path):
    invented = evaluate.run(Oracle(invent="38.2%"), log_dir=str(tmp_path / "a"), only={"mix_shift", "price_mix"})
    assert (invented["grounded"] == 0).all() and (invented["correct"] == 1).all()
    assert "38.2%" in invented.loc["mix_shift", "note"]
    wrong = evaluate.run(Oracle(wrong_recipe="welch_t_test"), log_dir=str(tmp_path / "b"), only={"untied_ratio"})
    assert wrong.loc["untied_ratio", "score"] <= 1 and wrong.loc["untied_ratio", "chose"] == 0


def test_runner_writes_a_report_with_run_ids_and_a_number_check(tmp_path):
    t = TASKS[next(q for q in TASKS if "Attach rate" in q)]
    out = Analyst(Oracle(), log_dir=str(tmp_path)).ask(t.question, t.tables)
    rec = out["records"][0]
    assert rec["ok"] and rec["recipe"] == "untied_numerator_check" and (tmp_path / f"{rec['run_id']}.json").exists()
    report = open(out["report_path"]).read()
    assert rec["run_id"] in report and "numbers checked" in report and "all match" in report
    assert "What this doesn't prove" in report and "## Hypotheses on the table" in report and "nothing real happened" in report


def test_runner_stops_to_ask_when_the_model_needs_context(tmp_path):
    ask = lambda p: json.dumps({"clarify": ["Which column is the outcome?"]})
    out = Analyst(ask, log_dir=str(tmp_path)).ask("Why did it move?", {"t": pd.DataFrame({"a": [1, 2]})})
    assert out["clarify"] == ["Which column is the outcome?"] and out["records"] == []
    assert "Which column is the outcome?" in open(out["report_path"]).read()


def test_runner_retries_bad_arguments_then_succeeds(tmp_path):
    t = TASKS[next(q for q in TASKS if "Average selling price" in q)]
    state = {"fills": 0}

    def flaky(prompt):
        if "PHASE: fill" in prompt:
            state["fills"] += 1
            if state["fills"] == 1:
                bad = dict(t.reference["args"], price_col="asp")      # a column that doesn't exist
                return json.dumps({"args": bad, "prechecks": []})
        return Oracle()(prompt)

    out = Analyst(flaky, log_dir=str(tmp_path)).ask(t.question, t.tables)
    assert state["fills"] == 2 and out["records"][0]["ok"]


def test_runner_skips_a_recipe_whose_precheck_fails(tmp_path):
    t = TASKS[next(q for q in TASKS if "Attach rate" in q)]

    def honest(prompt):
        if "PHASE: fill" in prompt:
            return json.dumps({"args": t.reference["args"], "prechecks": [{"check": "complete", "status": "not met", "note": "last week partial"}]})
        return Oracle()(prompt)

    out = Analyst(honest, log_dir=str(tmp_path)).ask(t.question, t.tables)
    assert out["records"][0]["ok"] is False and "precheck" in out["records"][0]["error"]


# ---------- core pieces

def test_resolve_args_explains_every_kind_of_mistake(lib):
    df = pd.DataFrame({"week": [1, 2], "x": [1.0, 2.0]})
    tables = {"t": df}
    with pytest.raises(core.ArgError, match="unknown recipe"):
        core.resolve_args(lib, "nope", {}, tables, {})
    with pytest.raises(core.ArgError, match="unknown argument"):
        core.resolve_args(lib, "before_after_placebo", {"bogus": 1}, tables, {})
    with pytest.raises(core.ArgError, match="missing required"):
        core.resolve_args(lib, "before_after_placebo", {"df": {"$data": "t"}}, tables, {})
    base = {"df": {"$data": "t"}, "period_col": "week", "numerator_col": "y", "denominator_col": None, "event_period": 2}
    with pytest.raises(core.ArgError, match="isn't in the data"):
        core.resolve_args(lib, "before_after_placebo", base, tables, {})
    with pytest.raises(core.ArgError, match="no table"):
        core.resolve_args(lib, "before_after_placebo", dict(base, df={"$data": "zz"}), tables, {})
    ok = core.resolve_args(lib, "before_after_placebo", dict(base, numerator_col="x"), tables, {"r1": {"k": 5}})
    assert ok["df"] is df


def test_numbers_and_grounding():
    toks = core.numbers_in("Attach rose 12.5% to $1,234 (+3.2 pts), about 4.8M a year, in W34 of FY27.")
    vals = [(v, u) for _, v, _, u in toks]
    assert core.numbers_in("see run 20261130-144313-70a61f") == []
    assert (12.5, "%") in vals and (1234.0, "") in vals and (3.2, "%") in vals and (4.8, "m") in vals
    assert all(v not in (34.0, 27.0) for v, _ in vals)          # labels like W34 and FY27 aren't numbers
    recs = [{"ok": True, "result": {"rate": 0.125, "rev": 1234.4, "pts": 0.032, "annual": 4_812_000}}]
    assert core.grounding("Attach rose 12.5% to $1,234 (+3.2 pts), about 4.8M a year.", recs)["ok"]
    bad = core.grounding("Attach rose 12.5% and margin hit 61%.", recs)
    assert not bad["ok"] and bad["unverified"] == ["61%"]
    assert core.grounding("We tested 3 ideas on 1,500 users.", recs, allowed_text="1,500 users")["ok"]


def test_extract_json_handles_fences_and_prose():
    assert core.extract_json('Sure!\n```json\n{"a": {"b": "x}y"}}\n```\nDone') == {"a": {"b": "x}y"}}
    with pytest.raises(ValueError):
        core.extract_json("no json here")


def test_summarize_keeps_tables_small_and_json_safe():
    df = pd.DataFrame({"a": range(100), "b": [float("nan")] * 100})
    s = core.summarize({"t": df, "x": float("inf"), "p": pd.Period("2027-01", "M")})
    assert s["t"]["rows"] == 100 and len(s["t"]["data"]) == 25 and s["t"]["data"][0][1] is None
    assert s["x"] is None and s["p"] == "2027-01"
    json.dumps(s)


# ---------- model adapters, offline

def test_openai_compatible_adapter_against_a_local_server(monkeypatch):
    seen = {}

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            seen["path"] = self.path
            seen["auth"] = self.headers.get("Authorization")
            seen["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            out = json.dumps({"choices": [{"message": {"content": "pong"}}]}).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out))); self.end_headers(); self.wfile.write(out)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.handle_request, daemon=True).start()
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost"); monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    monkeypatch.setenv("TEST_KEY", "abc")
    call = make_call_llm("openai", base_url=f"http://127.0.0.1:{srv.server_port}/v1", model="m1",
                         api_key_env="TEST_KEY", system="rules")
    assert call("ping") == "pong"
    assert seen["path"] == "/v1/chat/completions" and seen["auth"] == "Bearer abc"
    assert seen["body"]["model"] == "m1" and seen["body"]["messages"][0] == {"role": "system", "content": "rules"}
    srv.server_close()


def test_command_and_manual_adapters():
    import sys
    call = make_call_llm("command", command=[sys.executable, "-c", "import sys; print(len(sys.stdin.read()))"])
    assert call("hello").strip() == "5"
    out = io.StringIO()
    manual = make_call_llm("manual", stream_in=io.StringIO('{"x": 1}\nEND\nignored\n'), stream_out=out)
    assert manual("my prompt").strip() == '{"x": 1}' and "my prompt" in out.getvalue()
    with pytest.raises(ValueError):
        make_call_llm("nope")


# ---------- agent tools and agent grading

def test_tool_cli_runs_logs_and_checks(tmp_path):
    from dsa.tool import main
    t = TASKS[next(q for q in TASKS if "Average selling price" in q)]
    for name, df in t.tables.items():
        df.to_csv(tmp_path / f"{name}.csv", index=False)
    out = io.StringIO()
    rc = main(["run", "price_volume_mix", "--data", f"last_year={tmp_path/'last_year.csv'}", "--data", f"this_year={tmp_path/'this_year.csv'}",
               "--args", json.dumps(t.reference["args"]), "--log-dir", str(tmp_path / "runs")], out=out)
    rec = json.loads(out.getvalue())
    assert rc == 0 and rec["ok"] and rec["result"]["mix_effect"] > 0
    rep = tmp_path / "report.md"
    rep.write_text(f"Mix added {rec['result']['mix_effect']:,.0f}; price took {rec['result']['price_effect']:,.0f}.")
    out = io.StringIO()
    assert main(["check", str(rep), "--log-dir", str(tmp_path / "runs")], out=out) == 0
    rep.write_text("Mix added 99,999.")
    assert main(["check", str(rep), "--log-dir", str(tmp_path / "runs")], out=io.StringIO()) == 3
    out = io.StringIO(); main(["list", "--stage", "10"], out=out)
    assert "untied_numerator_check" in out.getvalue()
    assert main(["run", "price_volume_mix", "--args", "{}", "--log-dir", str(tmp_path / "runs")], out=io.StringIO()) == 2


def test_export_and_grade_for_agents(tmp_path):
    from dsa.tool import main
    evaluate.export(str(tmp_path))
    d = tmp_path / "price_mix"
    assert (d / "question.md").exists() and (d / "last_year.csv").exists()
    t = TASKS[next(q for q in TASKS if "Average selling price" in q)]
    out = io.StringIO()
    main(["run", "price_volume_mix", "--data", f"last_year={d/'last_year.csv'}", "--data", f"this_year={d/'this_year.csv'}",
          "--args", json.dumps(t.reference["args"]), "--log-dir", str(d / "runs")], out=out)
    rec = json.loads(out.getvalue())
    (d / "answer.json").write_text(json.dumps({"run_ids": [rec["run_id"]],
                                               "text": f"Mix added {rec['result']['mix_effect']:,.0f}."}))
    g = evaluate.grade(str(tmp_path))
    assert g.loc["price_mix", "score"] == 4 and g.loc["ab_test", "note"] == "no answer.json"
