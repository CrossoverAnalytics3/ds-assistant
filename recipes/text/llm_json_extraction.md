---
id: llm_json_extraction
title: Extract structured fields from text with an LLM
stage: 4
category: text
use_when: Free text has to become columns (ticket -> product, severity, refund_requested) and the fields need judgment a keyword model can't give.
entry: llm_json_extraction
inputs:
  - texts: list of input texts
  - schema: "JSON schema (object with properties, required, optional enum) for one record"
  - call_llm: "function (prompt: str) -> str that returns the model's text reply"
  - instructions: task description placed before the schema
  - max_retries: retries per text when the reply fails validation
returns: dict with records (parsed dicts or None), failures (index, last error), success_rate
prechecks:
  - schema reviewed with the business (field names, allowed values)
  - a labeled sample exists for llm_eval_harness
requires: [none beyond the LLM client]
source: [support tickets project, LangChain project]
---
## Read it
Every reply is parsed and checked against the schema: required keys, types and allowed values. A failed check is sent back to the model with the error, up to `max_retries`. Rows that still fail are listed, never silently dropped. If your provider supports schema-constrained output (Claude does; see `dsa/llm_claude.py`), pass the schema there too, and keep this check as the second line of defense.

A high success rate means the output is well-formed. Whether it's correct is llm_eval_harness's job.

## Report as
"Extracted fields from {n_ok} of {n} tickets ({success_rate:.0%}); {n_fail} need a human."

## Common mistakes
- Trusting parsed JSON without validating the values.
- Measuring "it ran" instead of field accuracy against labels.

## Code
```python
import json
import re

_TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool,
          "array": list, "object": dict}


def _validate(obj, schema):
    """Check the subset of JSON Schema that extraction needs: type (or list of types,
    including "null"), required, enum, additionalProperties: false."""
    if not isinstance(obj, dict):
        return "reply is not a JSON object"
    props = schema.get("properties", {})
    for k in schema.get("required", []):
        if k not in obj:
            return f"missing required field '{k}'"
    if schema.get("additionalProperties") is False:
        extra = sorted(set(obj) - set(props))
        if extra:
            return f"unexpected fields {extra}"
    for k, spec in props.items():
        if k not in obj:
            continue
        v = obj[k]
        types = spec.get("type")
        types = [types] if isinstance(types, str) else (types or [])
        if v is None:
            if types and "null" not in types:
                return f"field '{k}' must not be null"
            continue
        real = [t for t in types if t != "null"]
        if real:
            if isinstance(v, bool) and "boolean" not in real:
                return f"field '{k}' should be {real}"
            if not any(isinstance(v, _TYPES[t]) for t in real):
                return f"field '{k}' should be {real}"
        if "enum" in spec and v not in spec["enum"]:
            return f"field '{k}' must be one of {spec['enum']}"
    return None


def _parse(reply):
    m = re.search(r"\{.*\}", reply, re.S)
    if not m:
        raise ValueError("no JSON object found in reply")
    return json.loads(m.group(0))


def llm_json_extraction(texts, schema, call_llm, instructions="Extract the fields.",
                        max_retries=2):
    records, failures = [], []
    base = (f"{instructions}\nReturn only one JSON object matching this schema:\n"
            f"{json.dumps(schema, indent=2)}\n\nText:\n")
    for i, text in enumerate(texts):
        prompt, rec, err = base + text, None, None
        for _ in range(max_retries + 1):
            reply = call_llm(prompt)
            try:
                obj = _parse(reply)
                err = _validate(obj, schema)
            except (ValueError, json.JSONDecodeError) as e:
                err = str(e)
            if err is None:
                rec = obj
                break
            prompt = (base + text + f"\n\nYour previous reply was invalid: {err}. "
                      "Reply again with only the corrected JSON object.")
        records.append(rec)
        if rec is None:
            failures.append({"index": i, "error": err})
    return {"records": records, "failures": failures,
            "success_rate": 1 - len(failures) / max(len(texts), 1)}
```
