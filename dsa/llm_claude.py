"""Claude adapter for the text recipes.

The text recipes take any `call_llm(prompt) -> str`. This module builds one
backed by Claude:

    from dsa.llm_claude import make_call_llm
    call_llm = make_call_llm()                      # plain text replies
    extract = make_call_llm(schema=ticket_schema)   # replies constrained to a JSON schema

Credentials come from the environment (ANTHROPIC_API_KEY, or an `ant auth login`
profile). Requests use server-side refusal fallbacks, so a policy decline on the
main model is retried on a fallback model inside the same call.

Not exercised against the live API in this repo's tests (they use a fake LLM).
"""
from __future__ import annotations

import anthropic

MODEL = "claude-opus-5-5"


def make_call_llm(system: str | None = None, schema: dict | None = None, model: str = MODEL,
                  effort: str = "low", max_tokens: int = 16000, client=None):
    """Return call_llm(prompt) -> str.

    effort: low suits extraction and classification; raise it for harder reasoning.
    schema: a JSON schema for structured output. Object schemas need
    "additionalProperties": false and a "required" list.
    """
    client = client or anthropic.Anthropic()
    output_config: dict = {"effort": effort}
    if schema is not None:
        output_config["format"] = {"type": "json_schema", "schema": schema}

    def call_llm(prompt: str) -> str:
        kwargs = dict(
            model=model,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
            output_config=output_config,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if system:
            kwargs["system"] = system
        resp = client.beta.messages.create(**kwargs)
        if resp.stop_reason == "refusal":
            raise RuntimeError("the model declined this request")
        if resp.stop_reason == "max_tokens":
            raise RuntimeError("reply hit max_tokens; raise max_tokens or shorten the input")
        return "".join(b.text for b in resp.content if b.type == "text")

    return call_llm
