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
HIGHLIGHT = "\033[1;36m"  # bold cyan
RESET = "\033[0m"


def normalize_claude_model(model: str) -> str:
    # "opus 5.5", "Opus-5.5" and "claude-opus-5-5" all become "claude-opus-5-5".
    name = re.sub(r"[\s._]+", "-", model.strip().lower())
    if name in CLAUDE_FAMILIES or name.startswith("claude-"):
        return name
    if name.split("-")[0] in CLAUDE_FAMILIES:
        return f"claude-{name}"
    return name


def run(cmd: list[str], *, input_text: str | None = None) -> str:
    # Close stdin when no input is supplied so the CLI never waits on the IDE.
    result = subprocess.run(
        cmd, stdin=subprocess.DEVNULL if input_text is None else None,
        input=input_text, capture_output=True, text=True, encoding="utf-8", timeout=TIMEOUT_SECONDS
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip())
    return result.stdout.strip()


def ask_claude(prompt: str, model: str | None, web_search: bool, system_prompt: str | None = None) -> str:
    cmd = ["claude", "-p", prompt]
    if system_prompt:
        # Replaces Claude Code's default system prompt, so the model answers only in the role given.
        cmd += ["--system-prompt", system_prompt]
    if model:
        cmd += ["--model", normalize_claude_model(model)]
    if web_search:
        cmd += ["--tools", "WebSearch,WebFetch", "--allowedTools", "WebSearch,WebFetch"]
    else:
        cmd += ["--tools", ""]
    return run(cmd)


def ask_codex(prompt: str, model: str, web_search: bool) -> str:
    codex_path = shutil.which("codex")
    if not codex_path:
        raise RuntimeError("Codex CLI not found. Install Codex or add it to PATH.")
    web_mode = "live" if web_search else "disabled"
    # Pass multiline prompts through stdin to keep them out of Windows .cmd parsing.
    cmd = [codex_path, "exec", "--model", model, "-c", f"web_search={web_mode}", "-"]
    return run(cmd, input_text=prompt)


def resolve_model(provider: str, model: str | None = None) -> str | None:
    # The model that will actually answer: the one you passed, else the .env default.
    if provider == "claude":
        return normalize_claude_model(model) if model else config.get("ANTHROPIC_MODEL")
    if provider == "codex":
        return model or config.get("OPEN_AI_MODEL") or "gpt-6-luna"
    raise ValueError(f"Unknown provider {provider!r}. Choose one of: {', '.join(PROVIDERS)}")


def announce(provider: str, model: str | None) -> None:
    # Prints which provider and model are answering, in bold cyan so it stands out.
    print(f"{HIGHLIGHT}[{provider} | {model or 'CLI default'}]{RESET}")


def ask_model(
    prompt: str,
    provider: str = "claude",
    model: str | None = None,
    web_search: bool = False,
    system_prompt: str | None = None,
) -> str:
    """Send a prompt to an LLM through its CLI and return the reply as text.

    Runs on your Claude / ChatGPT subscription, not API credits.

    Args:
        prompt: The full text to send. This is the only message the model sees.
        provider: Which CLI to call: "claude" (Claude Code) or "codex" (Codex CLI).
        model: Optional model name, e.g. "opus 5.5" or "gpt-6-luna". If omitted,
            uses ANTHROPIC_MODEL (claude) or OPEN_AI_MODEL (codex) from .env.
        web_search: If True, the model may search and fetch web pages. Off by default.
        system_prompt: Optional role instructions. For claude, it replaces Claude Code's
            default system prompt, so project context is not applied. For codex, it is
            placed in front of the prompt.

    Returns:
        The model's reply, with surrounding whitespace removed.

    Raises:
        ValueError: If provider is not "claude" or "codex".
        RuntimeError: If the CLI fails, is not installed, or is not logged in.
            The message holds the CLI's error output.
        subprocess.TimeoutExpired: If the CLI takes longer than TIMEOUT_SECONDS.

    Examples:
        ask_model("Hello")                                  # Claude, model from .env
        ask_model("Hello", provider="codex")                # Codex, model from .env
        ask_model("Hello", provider="claude", model="opus 5.5")
        ask_model("Latest AI news?", web_search=True)
    """
    model = resolve_model(provider, model)
    announce(provider, model)
    if provider == "claude":
        return ask_claude(prompt, model, web_search, system_prompt)
    if system_prompt:
        prompt = f"{system_prompt}\n\n{prompt}"
    return ask_codex(prompt, model, web_search)
