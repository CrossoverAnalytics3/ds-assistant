"""Shared machinery for driving the library with an LLM or an agent.

The model (or agent) chooses a recipe and fills its arguments as JSON. Everything
else happens here, deterministically: arguments are checked against the card,
the recipe runs, the result is logged under a run ID, and any text written about
it can be checked number by number against the logged results.

Argument references in JSON:
    {"$data": "orders"}               a loaded table
    {"$column": ["orders", "price"]}  one column of a loaded table
    {"$result": ["<run_id>", "key"]}  a value from an earlier run in this session
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import inspect
import json
import math
import re
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

from .library import Library, load_library

# ---------------------------------------------------------------- data


def load_tables(specs: dict) -> dict[str, pd.DataFrame]:
    """specs: name -> DataFrame or path (.csv, .xlsx, .parquet, .json)."""
    out = {}
    for name, src in specs.items():
        if isinstance(src, pd.DataFrame):
            out[name] = src
            continue
        p = Path(src)
        suffix = p.suffix.lower()
        if suffix == ".csv":
            out[name] = pd.read_csv(p)
        elif suffix in (".xlsx", ".xls", ".xlsm"):
            out[name] = pd.read_excel(p)
        elif suffix == ".parquet":
            out[name] = pd.read_parquet(p)
        elif suffix == ".json":
            out[name] = pd.read_json(p)
        else:
            raise ValueError(f"{name}: unsupported file type {suffix}")
    return out


def profile(tables: dict[str, pd.DataFrame], samples: bool = True, max_values: int = 5) -> dict:
    """What the model is told about the data. samples=False sends names and types only."""
    prof = {}
    for name, df in tables.items():
        cols = []
        for c in df.columns:
            s = df[c]
            info = {"name": str(c), "dtype": str(s.dtype), "missing": int(s.isna().sum())}
            if samples:
                if pd.api.types.is_numeric_dtype(s):
                    info.update(min=_js(s.min()), max=_js(s.max()), mean=_js(s.mean()))
                else:
                    info.update(n_unique=int(s.nunique()),
                                examples=[str(v) for v in s.dropna().unique()[:max_values]])
            cols.append(info)
        prof[name] = {"rows": int(len(df)), "columns": cols}
    return prof


# ---------------------------------------------------------------- library views


def catalog(lib: Library, stages=None) -> list[dict]:
    rows = []
    for r in sorted(lib.recipes.values(), key=lambda r: (r.meta["stage"], r.id)):
        if stages and r.meta["stage"] not in stages:
            continue
        rows.append({"id": r.id, "stage": r.meta["stage"], "title": r.meta["title"],
                     "use_when": " ".join(str(r.meta["use_when"]).split()), "inputs": r.input_names})
    return rows


def card_brief(lib: Library, recipe_id: str) -> dict:
    r = lib.get(recipe_id)
    sig = inspect.signature(r.load())
    params = []
    for i in r.meta["inputs"]:
        name, desc = (next(iter(i.items())) if isinstance(i, dict) else (str(i), ""))
        p = sig.parameters.get(name)
        params.append({"name": name, "meaning": str(desc),
                       "required": p is not None and p.default is inspect.Parameter.empty,
                       "default": None if p is None or p.default is inspect.Parameter.empty else _js(p.default)})
    return {"id": r.id, "title": r.meta["title"], "use_when": " ".join(str(r.meta["use_when"]).split()),
            "params": params, "returns": str(r.meta["returns"]), "prechecks": list(r.meta.get("prechecks") or [])}


def card_section(lib: Library, recipe_id: str, heading: str) -> str:
    body = lib.get(recipe_id).body
    m = re.search(rf"^## {re.escape(heading)}\n(.*?)(?=^## |\Z)", body, re.S | re.M)
    return m.group(1).strip() if m else ""


def card_sha(lib: Library, recipe_id: str) -> str:
    return hashlib.sha256(lib.get(recipe_id).path.read_bytes()).hexdigest()[:12]


# ---------------------------------------------------------------- arguments


class ArgError(ValueError):
    pass


def resolve_args(lib: Library, recipe_id: str, raw: dict, tables: dict, results: dict) -> dict:
    """Turn the model's JSON arguments into Python values, or raise ArgError saying what's wrong."""
    if recipe_id not in lib.recipes:
        raise ArgError(f"unknown recipe '{recipe_id}'")
    if not isinstance(raw, dict):
        raise ArgError("args must be a JSON object")
    brief = card_brief(lib, recipe_id)
    names = {p["name"] for p in brief["params"]}
    unknown = sorted(set(raw) - names)
    if unknown:
        raise ArgError(f"unknown argument(s) {unknown}; allowed: {sorted(names)}")
    missing = [p["name"] for p in brief["params"] if p["required"] and p["name"] not in raw]
    if missing:
        raise ArgError(f"missing required argument(s) {missing}")
    args = {k: _resolve(v, tables, results) for k, v in raw.items()}
    frames = [v for v in args.values() if isinstance(v, pd.DataFrame)]
    if frames:
        cols = set().union(*[set(map(str, f.columns)) for f in frames])
        for k, v in args.items():
            if k.endswith("_col") and isinstance(v, str) and v not in cols:
                raise ArgError(f"{k}: column '{v}' isn't in the data; columns are {sorted(cols)}")
            if k.endswith("_cols") and isinstance(v, (list, tuple)):
                bad = [c for c in v if c not in cols]
                if bad:
                    raise ArgError(f"{k}: column(s) {bad} aren't in the data; columns are {sorted(cols)}")
    return args


def _resolve(v, tables, results):
    if isinstance(v, dict) and len(v) == 1:
        (key, ref), = v.items()
        if key == "$data":
            if ref not in tables:
                raise ArgError(f"no table named '{ref}'; tables are {sorted(tables)}")
            return tables[ref]
        if key == "$column":
            t, c = ref
            if t not in tables or c not in tables[t].columns:
                raise ArgError(f"no column {t}.{c}")
            return tables[t][c]
        if key == "$result":
            rid, k = ref
            if rid not in results or k not in results[rid]:
                raise ArgError(f"no result {rid}.{k}")
            return results[rid][k]
    if isinstance(v, dict):
        return {k: _resolve(x, tables, results) for k, x in v.items()}
    if isinstance(v, list):
        return [_resolve(x, tables, results) for x in v]
    return v


# ---------------------------------------------------------------- running and logging


def execute(lib: Library, recipe_id: str, raw_args: dict, tables: dict, results: dict,
            log_dir: str | Path | None = "runs") -> dict:
    """Run one recipe. Returns a run record; never raises for recipe errors (ok=False, error=...)."""
    run_id = _dt.datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    rec = {"run_id": run_id, "recipe": recipe_id, "card_sha": card_sha(lib, recipe_id) if recipe_id in lib.recipes else None,
           "args": _js(raw_args), "ok": False, "error": None, "result": None,
           "started": _dt.datetime.now().isoformat(timespec="seconds"), "seconds": None}
    t0 = time.time()
    try:
        args = resolve_args(lib, recipe_id, raw_args, tables, results)
        out = lib.load(recipe_id)(**args)
        results[run_id] = out if isinstance(out, dict) else {"value": out}
        rec.update(ok=True, result=summarize(out))
    except Exception as e:  # recipe errors go back to the model as text
        rec["error"] = f"{type(e).__name__}: {e}"
    rec["seconds"] = round(time.time() - t0, 3)
    if log_dir:
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        (Path(log_dir) / f"{run_id}.json").write_text(json.dumps(rec, indent=1))
    return rec


def summarize(obj, max_rows: int = 25, depth: int = 0):
    """A JSON-safe, size-limited view of a recipe's output."""
    if depth > 4:
        return str(obj)[:200]
    if isinstance(obj, pd.DataFrame):
        d = obj.head(max_rows)
        return {"_table": True, "rows": int(len(obj)), "columns": [str(c) for c in d.columns],
                "index": [_js(i) for i in d.index], "data": [[_js(v) for v in row] for row in d.itertuples(index=False)]}
    if isinstance(obj, pd.Series):
        return {str(k): _js(v) for k, v in list(obj.items())[:max_rows]}
    if isinstance(obj, dict):
        return {str(k): summarize(v, max_rows, depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [summarize(v, max_rows, depth + 1) for v in list(obj)[:max_rows]]
    if callable(obj):
        return f"<{type(obj).__name__}>"
    return _js(obj)


def _js(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        f = float(v)
        return None if math.isnan(f) or math.isinf(f) else f
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, (pd.Timestamp, _dt.date, _dt.datetime, pd.Period)):
        return str(v)
    if isinstance(v, pd.DataFrame):
        return f"<table {v.shape[0]}x{v.shape[1]}>"
    if isinstance(v, dict):
        return {str(k): _js(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_js(x) for x in v]
    if isinstance(v, (str, int, bool)) or v is None:
        return v
    return str(v)


# ---------------------------------------------------------------- checking text against results

_RUN_ID = re.compile(r"\b\d{8}-\d{6}-[0-9a-f]{6}\b")
_NUM = re.compile(r"(?<![A-Za-z0-9_.])[-+−]?\$?\d[\d,]*(?:\.\d+)?\s?(?:%|pts?\b|points?\b|[kKmMbB]\b)?")


def numbers_in(text: str) -> list[tuple[str, float, int, str]]:
    """(token, value, decimals, unit) for each number written in the text. Unit: '%', 'k', 'm', 'b' or ''."""
    out = []
    text = _RUN_ID.sub(" ", text)
    for m in _NUM.finditer(text):
        tok = m.group(0).strip()
        body = tok.replace("−", "-").replace("$", "").replace(",", "")
        unit = ""
        for u, key in (("%", "%"), ("points", "%"), ("point", "%"), ("pts", "%"), ("pt", "%")):
            if body.endswith(u):
                unit, body = key, body[: -len(u)].strip()
                break
        if not unit and body[-1:].lower() in ("k", "m", "b"):
            unit, body = body[-1].lower(), body[:-1].strip()
        try:
            val = float(body)
        except ValueError:
            continue
        dec = len(body.split(".")[1]) if "." in body else 0
        out.append((tok, val, dec, unit))
    return out


def _flatten(obj, acc):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k not in ("_table", "columns", "index"):
                _flatten(v, acc)
    elif isinstance(obj, list):
        for v in obj:
            _flatten(v, acc)
    elif isinstance(obj, bool) or obj is None:
        return
    elif isinstance(obj, (int, float)):
        acc.append(float(obj))
    return acc


def grounding(text: str, records: list[dict], allowed_text: str = "", ignore_small_integers: int = 12) -> dict:
    """Every number in `text` must match a value in the run results (allowing rounding, %, k/M),
    or appear in `allowed_text` (the question, for instance). Small integers are ignored."""
    vals = []
    for r in records:
        if r.get("ok"):
            _flatten(r.get("result"), vals)
    allowed = {round(v, 6) for _, v, _, _ in numbers_in(allowed_text)}
    checked, bad = 0, []
    for tok, v, dec, unit in numbers_in(text):
        if unit == "" and dec == 0 and abs(v) <= ignore_small_integers:
            continue
        checked += 1
        if round(v, 6) in allowed:
            continue
        tol = 0.5 * 10 ** (-dec) + 1e-9
        cands = []
        for x in vals:
            if unit == "%":
                cands += [x * 100, x]
            elif unit == "k":
                cands += [x / 1e3]
            elif unit == "m":
                cands += [x / 1e6]
            elif unit == "b":
                cands += [x / 1e9]
            else:
                cands += [x]
        if not any(abs(abs(v) - abs(c)) <= tol for c in cands):
            bad.append(tok)
    return {"checked": checked, "unverified": bad, "ok": not bad}


# ---------------------------------------------------------------- model replies


def extract_json(text: str):
    """The first JSON object in a reply, tolerating ```json fences and prose around it."""
    t = re.sub(r"```(?:json)?", "", text)
    start = t.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(t)):
            ch = t[i]
            if in_str:
                esc = (ch == "\\") and not esc
                if ch == '"' and not esc:
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(t[start:i + 1])
                    except json.JSONDecodeError:
                        break
        start = t.find("{", start + 1)
    raise ValueError("no JSON object found in the reply")


def default_library() -> Library:
    return load_library()
