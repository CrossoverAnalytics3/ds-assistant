---
id: text_to_sql
title: Answer a plain-English question with SQL, read-only
stage: 4
category: text
use_when: Business users ask ad hoc questions of a database ("orders by region last quarter").
entry: text_to_sql
inputs:
  - question: the user's question
  - conn: sqlite3 connection (point other databases at a read-only user)
  - call_llm: "function (prompt: str) -> str"
  - max_rows: row cap on the result
  - max_retries: retries when the SQL fails to run
returns: dict with sql, result (DataFrame), error, attempts
prechecks:
  - the connection's database user can only read
requires: [pandas, sqlite3 (standard library)]
source: [LangChain project]
---
## Read it
Three guards run before any query executes: one statement only, it must start with SELECT or WITH, and no write keywords anywhere. SQLite also gets `PRAGMA query_only`. These guards are a backstop. The real protection is a read-only database user, because a keyword filter can't catch everything.

Show the SQL next to every answer so an analyst can check the logic. Wrong joins return plausible-looking numbers.

## Report as
"Here's the answer, and the query that produced it: {sql}"

## Common mistakes
- Running generated SQL with a user that can write.
- Showing the number without the query.

## Code
```python
import re
import sqlite3

import pandas as pd

_FORBIDDEN = re.compile(r"\b(insert|update|delete|drop|alter|create|replace|attach|detach|pragma|vacuum|grant|truncate)\b", re.I)


def _schema(conn):
    rows = conn.execute("SELECT sql FROM sqlite_master WHERE type IN ('table','view') AND sql IS NOT NULL").fetchall()
    return "\n".join(r[0] for r in rows)


def _check(sql):
    s = sql.strip().rstrip(";").strip()
    if ";" in s:
        return "only one statement is allowed"
    if not re.match(r"^(select|with)\b", s, re.I):
        return "query must start with SELECT or WITH"
    if _FORBIDDEN.search(s):
        return "query contains a write or admin keyword"
    return None


def text_to_sql(question, conn, call_llm, max_rows=1000, max_retries=1):
    conn.execute("PRAGMA query_only = ON")
    base = (f"SQLite schema:\n{_schema(conn)}\n\nWrite one SQLite SELECT query that answers: "
            f"{question}\nReturn only the SQL, no explanation.")
    prompt, sql, err = base, None, None
    for attempt in range(1, max_retries + 2):
        reply = call_llm(prompt)
        m = re.search(r"`{3}(?:sql)?\s*(.*?)`{3}", reply, re.S | re.I)
        sql = (m.group(1) if m else reply).strip().rstrip(";")
        err = _check(sql)
        if err is None:
            try:
                df = pd.read_sql_query(f"SELECT * FROM ({sql}) LIMIT {int(max_rows)}", conn)
                return {"sql": sql, "result": df, "error": None, "attempts": attempt}
            except Exception as e:
                err = str(e)
        if err.startswith(("only one", "query must", "query contains")):
            break
        prompt = base + f"\n\nYour previous query failed: {err}\nPrevious query:\n{sql}"
    return {"sql": sql, "result": None, "error": err, "attempts": attempt}
```
