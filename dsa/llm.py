"""Connect any model to the library. Every provider returns call_llm(prompt) -> str.

    from dsa.llm import make_call_llm
    call = make_call_llm("openai", base_url="https://your-gateway/v1", model="your-model")
    call = make_call_llm("claude")
    call = make_call_llm("command", command=["python", "my_gateway_client.py"])
    call = make_call_llm("manual")      # paste prompts into a chat window and the replies back

"openai" speaks the OpenAI-style chat completions format (POST {base_url}/chat/completions),
which many company LLM gateways accept. Check your gateway's documentation for the base URL,
model name and auth header; pass `headers=` if it isn't a bearer token. If your model uses
another format, write any function that takes a prompt string and returns the reply text.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import urllib.request


def make_call_llm(provider: str = "openai", system: str | None = None, **kw):
    if provider == "claude":
        from .llm_claude import make_call_llm as claude
        return claude(system=system, **kw)
    if provider == "openai":
        return _openai_compatible(system=system, **kw)
    if provider == "command":
        return _command(system=system, **kw)
    if provider == "manual":
        return _manual(system=system, **kw)
    raise ValueError(f"unknown provider '{provider}'; use claude, openai, command or manual")


def _openai_compatible(base_url: str | None = None, model: str | None = None, system: str | None = None,
                       api_key_env: str = "LLM_API_KEY", headers: dict | None = None,
                       temperature: float = 0.0, max_tokens: int | None = 4000, timeout: int = 180,
                       extra_body: dict | None = None):
    base_url = (base_url or os.environ.get("LLM_BASE_URL", "")).rstrip("/")
    model = model or os.environ.get("LLM_MODEL")
    if not base_url or not model:
        raise ValueError("set base_url and model (or LLM_BASE_URL and LLM_MODEL)")
    key = os.environ.get(api_key_env)
    hdrs = {"Content-Type": "application/json"}
    if key:
        hdrs["Authorization"] = f"Bearer {key}"
    hdrs.update(headers or {})

    def call_llm(prompt: str) -> str:
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        body = {"model": model, "messages": msgs, "temperature": temperature}
        if max_tokens:
            body["max_tokens"] = max_tokens
        body.update(extra_body or {})
        req = urllib.request.Request(f"{base_url}/chat/completions", data=json.dumps(body).encode(),
                                     headers=hdrs, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read())
        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            raise RuntimeError(f"unexpected reply shape: {str(data)[:300]}")

    return call_llm


def _command(command: list[str], system: str | None = None, timeout: int = 600):
    """Run an external program: the prompt goes to its stdin, its stdout is the reply."""
    def call_llm(prompt: str) -> str:
        text = (f"{system}\n\n{prompt}" if system else prompt)
        p = subprocess.run(command, input=text, capture_output=True, text=True, timeout=timeout)
        if p.returncode != 0:
            raise RuntimeError(f"command failed ({p.returncode}): {p.stderr[:300]}")
        return p.stdout

    return call_llm


def _manual(system: str | None = None, prompt_file: str | None = None, stream_in=None, stream_out=None):
    """For a chat-only model: prints each prompt (and saves it to prompt_file if given), then reads
    the reply you paste back, ending with a line that says END."""
    stream_in = stream_in or sys.stdin
    stream_out = stream_out or sys.stdout

    def call_llm(prompt: str) -> str:
        text = (f"{system}\n\n{prompt}" if system else prompt)
        if prompt_file:
            with open(prompt_file, "w") as f:
                f.write(text)
        stream_out.write("\n" + "=" * 30 + " PROMPT (copy into your model) " + "=" * 30 + "\n" + text +
                         "\n" + "=" * 30 + " paste the reply, then a line with END " + "=" * 30 + "\n")
        stream_out.flush()
        lines = []
        for line in stream_in:
            if line.strip() == "END":
                break
            lines.append(line)
        return "".join(lines)

    return call_llm
