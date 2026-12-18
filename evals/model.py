"""Thin wrapper around the Claude API used for both the model under test and the judge."""

from __future__ import annotations

from dataclasses import dataclass

import anthropic

DEFAULT_MODEL = "claude-opus-5-5"

_client: anthropic.Anthropic | None = None


def client() -> anthropic.Anthropic:
    # Credentials resolve from ANTHROPIC_API_KEY or an `ant auth login` profile.
    global _client
    if _client is None:
        _client = anthropic.Anthropic()
    return _client


@dataclass
class Completion:
    text: str
    stop_reason: str | None
    input_tokens: int
    output_tokens: int
    model: str


def complete(
    prompt: str,
    *,
    system: str | None = None,
    model: str = DEFAULT_MODEL,
    effort: str = "medium",
    max_tokens: int = 16000,
    output_schema: dict | None = None,
) -> Completion:
    """Send one prompt and return the text answer.

    Uses adaptive thinking (the default on Opus 5.5) and an explicit effort level.
    Server-side refusal fallbacks are enabled so a safety decline is retried on
    another model instead of silently producing an empty answer.
    """
    kwargs: dict = {
        "model": model,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
        "output_config": {"effort": effort},
        "betas": ["server-side-fallback-2026-07-01"],
        "fallbacks": "default",
    }
    if system:
        kwargs["system"] = system
    if output_schema:
        kwargs["output_config"]["format"] = {"type": "json_schema", "schema": output_schema}

    resp = client().beta.messages.create(**kwargs)
    text = "".join(b.text for b in resp.content if b.type == "text")
    return Completion(
        text=text,
        stop_reason=resp.stop_reason,
        input_tokens=resp.usage.input_tokens,
        output_tokens=resp.usage.output_tokens,
        model=resp.model,
    )
