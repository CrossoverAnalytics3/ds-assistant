"""Score any model on analysis tasks with known answers.

    python -m dsa.evaluate --provider openai --base-url https://your-gateway/v1 --model your-model
    python -m dsa.evaluate --provider manual            # a chat-only model, by copy and paste
    python -m dsa.evaluate --export tasks/               # for agents: data and questions, no answers
    python -m dsa.evaluate --grade tasks/                # grade the agent's answer.json files

Each task is built from synthetic data with a planted answer. A task scores 4 points:
  1. chose a recipe that fits the question
  2. the recipe ran with the model's arguments
  3. the result carries the planted answer
  4. every number in the write-up matches a logged result
Run it twice on any model before trusting it with real work, and again when the model changes.
"""
from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from . import core


@dataclass
class Task:
    id: str
    question: str
    tables: dict
    accept: set
    check: Callable[[dict], bool]          # takes the logged (summarized) result of an accepted recipe
    reference: dict = field(default_factory=dict)   # one correct recipe call, for docs and tests
    context: str = ""


def tasks(seed: int = 0) -> list[Task]:
    rng = np.random.default_rng(seed)
    out = []

    n = 13
    sysw = np.r_[np.full(7, 40000.0), np.full(6, 22000.0)] * rng.uniform(0.95, 1.05, n)
    weeks = pd.DataFrame({"week": [f"P{i + 1:02d}" for i in range(n)], "systems": sysw.round(),
                          "addon_units": rng.binomial(sysw.astype(int), 0.09),
                          "subscription_units": rng.normal(3000, 250, n).round()})
    out.append(Task(
        "untied_ratio",
        "Attach rate (add-on units plus subscription units, divided by systems) rose sharply after period P08. "
        "Subscriptions are sold at checkout without a system. Did shoppers' behavior change?",
        {"weeks": weeks}, {"untied_numerator_check"},
        lambda r: r["share_of_change_from_untied"] > 0.7 and abs(r["tied_ratio_change"]) < 0.01,
        {"recipe": "untied_numerator_check", "args": {"df": {"$data": "weeks"}, "period_col": "week",
         "tied_cols": ["addon_units"], "untied_cols": ["subscription_units"], "denominator_col": "systems", "split_period": "P08"}}))

    y = (50 + rng.normal(0, 1, 20)).round(3)
    # plant "no effect": the launch sits at the split whose change is the median of all splits
    ch = {k: abs(y[k:].mean() - y[:k].mean()) for k in range(3, 18)}
    event = sorted(ch, key=ch.get)[len(ch) // 2] + 1
    series = pd.DataFrame({"period": list(range(1, 21)), "metric": y})
    out.append(Task(
        "placebo",
        f"A site redesign launched in period {event}. The metric's average after is different from before. "
        "Is that evidence the redesign changed it? There is no control group.",
        {"series": series}, {"before_after_placebo"},
        lambda r: r["share_as_large"] is not None and r["share_as_large"] >= 1 / 3,
        {"recipe": "before_after_placebo", "args": {"df": {"$data": "series"}, "period_col": "period",
         "numerator_col": "metric", "denominator_col": None, "event_period": event}}))

    sizes = np.r_[np.full(4, 15000), np.full(12, 25)]
    groups = pd.DataFrame({"country": [f"C{i:02d}" for i in range(16)], "trials": sizes,
                           "successes": rng.binomial(sizes, np.r_[rng.uniform(0.1, 0.2, 4), np.full(12, 0.15)])})
    out.append(Task(
        "small_groups",
        "Which countries have the highest conversion rate, so we can copy the best one? Country sizes vary a lot.",
        {"countries": groups}, {"pooled_group_rates"},
        lambda r: r["prior_strength"] is not None and r["prior_strength"] > 0,
        {"recipe": "pooled_group_rates", "args": {"df": {"$data": "countries"}, "group_col": "country",
         "successes_col": "successes", "trials_col": "trials"}}))

    mix = pd.DataFrame({"month": ["Jan", "Jan", "Feb", "Feb"], "device": ["desktop", "mobile"] * 2,
                        "orders": [500, 100, 300, 300], "visits": [10000, 10000, 6000, 30000]})
    out.append(Task(
        "mix_shift",
        "Overall conversion (orders divided by visits) fell from January to February. Did each device convert worse, "
        "or did the traffic mix change?",
        {"visits": mix}, {"mix_rate_decomposition"},
        lambda r: abs(r["mix_effect"]) > abs(r["rate_effect"]),
        {"recipe": "mix_rate_decomposition", "args": {"df": {"$data": "visits"}, "period_col": "month", "base": "Jan",
         "current": "Feb", "segment_col": "device", "numerator_col": "orders", "denominator_col": "visits"}}))

    out.append(Task(
        "one_shot_bet",
        "A bet pays +50% or -40% with equal odds, staked with the whole budget, repeated yearly for 30 years. "
        "Expected value is positive. Should we take it at full stake?",
        {}, {"ensemble_vs_time_average"},
        lambda r: r["time_average_return"] < 0 < r["ensemble_return"],
        {"recipe": "ensemble_vs_time_average", "args": {"outcomes": [1.5, 0.6], "probs": [0.5, 0.5],
         "stake_share": 1.0, "n_rounds": 30}}))

    start = pd.DataFrame({"sku": ["basic", "pro"], "units": [1000, 1000], "price": [10.0, 20.0]})
    end = pd.DataFrame({"sku": ["basic", "pro"], "units": [400, 1600], "price": [9.5, 19.0]})
    out.append(Task(
        "price_mix",
        "Average selling price rose this year. Did we raise prices, or did customers buy a different mix?",
        {"last_year": start, "this_year": end}, {"price_volume_mix"},
        lambda r: r["mix_effect"] > 0 > r["price_effect"],
        {"recipe": "price_volume_mix", "args": {"start": {"$data": "last_year"}, "end": {"$data": "this_year"},
         "product_col": "sku", "quantity_col": "units", "price_col": "price"}}))

    out.append(Task(
        "market_vs_share",
        "Our sales grew from 100 to 106 while the whole market grew from 1000 to 1150. Did we win or lose ground?",
        {}, {"share_growth_decomposition"},
        lambda r: r["share_effect"] < 0 < r["market_effect"],
        {"recipe": "share_growth_decomposition", "args": {"own_start": 100, "own_end": 106,
         "market_start": 1000, "market_end": 1150}}))

    out.append(Task(
        "ab_test",
        "Control converted 1,000 of 20,000 users; the variant converted 1,120 of 20,000. Is the difference real?",
        {}, {"two_proportion_z_test", "ab_test_readout"},
        lambda r: r.get("p_value", 1) < 0.05 or r.get("decision") is not None,
        {"recipe": "two_proportion_z_test", "args": {"success_a": 1000, "n_a": 20000, "success_b": 1120, "n_b": 20000}}))
    return out


def run(call_llm, seed: int = 0, log_dir="runs/eval", only=None) -> pd.DataFrame:
    from .run import Analyst
    rows = []
    for t in tasks(seed):
        if only and t.id not in only:
            continue
        a = Analyst(call_llm, log_dir=f"{log_dir}/{t.id}")
        try:
            out = a.ask(t.question, t.tables, context=t.context)
            rows.append(score(t, out["records"], (out.get("answer") or {}).get("text", ""), out.get("check")))
        except Exception as e:
            rows.append({"task": t.id, "chose": 0, "ran": 0, "correct": 0, "grounded": 0, "note": f"{type(e).__name__}: {e}"[:120]})
    df = pd.DataFrame(rows).set_index("task")
    df["score"] = df[["chose", "ran", "correct", "grounded"]].sum(axis=1)
    return df


def score(t: Task, records: list[dict], text: str, check: dict | None) -> dict:
    chosen = [r for r in records if r.get("recipe") in t.accept]
    ran = [r for r in chosen if r.get("ok")]
    correct = 0
    for r in ran:
        try:
            if t.check(r["result"]):
                correct = 1
        except (KeyError, TypeError):
            pass
    if check is None:
        check = core.grounding(text, records, allowed_text=t.question + " " + t.context)
    grounded = int(bool(text.strip()) and check["ok"])
    return {"task": t.id, "chose": int(bool(chosen)), "ran": int(bool(ran)), "correct": correct, "grounded": grounded,
            "note": "" if check["ok"] else "unverified: " + ", ".join(check["unverified"][:5])}


def export(folder: str, seed: int = 0):
    """Write each task's question and data for an agent; answers stay here."""
    root = Path(folder)
    for t in tasks(seed):
        d = root / t.id
        d.mkdir(parents=True, exist_ok=True)
        for name, df in t.tables.items():
            df.to_csv(d / f"{name}.csv", index=False)
        (d / "question.md").write_text(
            f"{t.question}\n\nData: {', '.join(f'{n}.csv' for n in t.tables) or 'none (numbers are in the question)'}\n\n"
            "Use `python -m dsa.tool` to choose and run recipes, with `--log-dir` set to this folder's runs/. "
            "Then write answer.json here: {\"run_ids\": [...], \"text\": \"<your write-up>\"}.\n")


def grade(folder: str, seed: int = 0) -> pd.DataFrame:
    from .tool import _runs
    rows = []
    for t in tasks(seed):
        d = Path(folder) / t.id
        ans = d / "answer.json"
        if not ans.exists():
            rows.append({"task": t.id, "chose": 0, "ran": 0, "correct": 0, "grounded": 0, "note": "no answer.json"})
            continue
        a = json.loads(ans.read_text())
        recs = [r for r in _runs(d / "runs") if r["run_id"] in set(a.get("run_ids", []))]
        rows.append(score(t, recs, a.get("text", ""), None))
    df = pd.DataFrame(rows).set_index("task")
    df["score"] = df[["chose", "ran", "correct", "grounded"]].sum(axis=1)
    return df


def main(argv=None):
    from .llm import make_call_llm
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--provider", choices=["openai", "claude", "command", "manual"])
    ap.add_argument("--base-url"); ap.add_argument("--model"); ap.add_argument("--api-key-env", default="LLM_API_KEY")
    ap.add_argument("--command"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--export"); ap.add_argument("--grade"); ap.add_argument("--log-dir", default="runs/eval")
    a = ap.parse_args(argv)
    if a.export:
        export(a.export, a.seed); print(f"wrote {len(tasks(a.seed))} tasks to {a.export}"); return
    if a.grade:
        df = grade(a.grade, a.seed)
    else:
        kw = {}
        if a.provider == "openai":
            kw = dict(base_url=a.base_url, model=a.model, api_key_env=a.api_key_env)
        elif a.provider == "command":
            kw = dict(command=a.command.split())
        elif a.provider == "claude" and a.model:
            kw = dict(model=a.model)
        df = run(make_call_llm(a.provider, **kw), a.seed, a.log_dir)
    print(df.to_string())
    print(f"\nTotal: {int(df['score'].sum())} of {4 * len(df)}")


if __name__ == "__main__":
    main()
