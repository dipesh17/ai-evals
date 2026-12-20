"""
Reusable LLM adapter. Calls the Claude Code and Codex CLIs, so the calls
run on your Claude / ChatGPT subscriptions instead of API credits.

Use it from any file in this folder:

    from llm_adapter import ask_model

    ask_model("Hello", provider="claude")
    ask_model("Hello", provider="codex")
    ask_model("Hello", provider="claude", model="opus 5.5")
    ask_model("Latest news?", provider="claude", web_search=True)

Defaults come from .env: ANTHROPIC_MODEL for claude, OPEN_AI_MODEL for codex.
"""

import re
import shutil
import subprocess
from pathlib import Path

from dotenv import dotenv_values

config = dotenv_values(Path(__file__).with_name(".env"))

PROVIDERS = ("claude", "codex")
TIMEOUT_SECONDS = 180
CLAUDE_FAMILIES = ("opus", "sonnet", "haiku")


def normalize_claude_model(model):
    # "opus 5.5", "Opus-5.5" and "claude-opus-5-5" all become "claude-opus-5-5".
    name = re.sub(r"[\s._]+", "-", model.strip().lower())
    if name in CLAUDE_FAMILIES or name.startswith("claude-"):
        return name
    if name.split("-")[0] in CLAUDE_FAMILIES:
        return f"claude-{name}"
    return name


def run(cmd):
    # stdin=DEVNULL: codex exec otherwise waits for extra input on stdin and hangs in the IDE.
    result = subprocess.run(
        cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=TIMEOUT_SECONDS
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip())
    return result.stdout.strip()


def ask_claude(prompt, model, web_search):
    cmd = ["claude", "-p", prompt]
    if model:
        cmd += ["--model", normalize_claude_model(model)]
    if web_search:
        cmd += ["--tools", "WebSearch,WebFetch", "--allowedTools", "WebSearch,WebFetch"]
    else:
        cmd += ["--tools", ""]
    return run(cmd)


def ask_codex(prompt, model, web_search):
    if not shutil.which("codex"):
        raise RuntimeError("Codex CLI not installed. Run: brew install codex && codex login")
    web_mode = "live" if web_search else "disabled"
    cmd = ["codex", "exec", "--model", model, "-c", f'web_search="{web_mode}"', prompt]
    return run(cmd)


def ask_model(prompt, provider="claude", model=None, web_search=False):
    """Send prompt to a model through its CLI and return the reply as text.

    provider: "claude" or "codex".
    model: optional, e.g. "opus 5.5" or "gpt-6-luna". Defaults to the .env model.
    web_search: let the model search the web. Off by default.
    """
    if provider == "claude":
        return ask_claude(prompt, model or config.get("ANTHROPIC_MODEL"), web_search)
    if provider == "codex":
        return ask_codex(prompt, model or config.get("OPEN_AI_MODEL") or "gpt-6-luna", web_search)
    raise ValueError(f"Unknown provider {provider!r}. Choose one of: {', '.join(PROVIDERS)}")
