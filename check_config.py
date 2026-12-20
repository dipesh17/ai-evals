import shutil
import subprocess

from dotenv import dotenv_values

# Uses the Claude Code and Codex CLIs, which run on your Claude / ChatGPT
# subscriptions instead of pay-as-you-go API credits.
config = dotenv_values()

MESSAGE = "What is the weather in Harrow, United Kingdom?"

# USE_TOOLS=true lets both models search the web; false tests model knowledge only.
USE_TOOLS = (config.get("USE_TOOLS") or "false").lower() == "true"


def run(cmd):
    # stdin=DEVNULL: codex exec otherwise waits for extra input on stdin and hangs in the IDE.
    result = subprocess.run(
        cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=180
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip())
    return result.stdout.strip()


def check_claude():
    cmd = ["claude", "-p", MESSAGE]
    if config.get("ANTHROPIC_MODEL"):
        cmd += ["--model", config["ANTHROPIC_MODEL"]]
    if USE_TOOLS:
        cmd += ["--tools", "WebSearch,WebFetch", "--allowedTools", "WebSearch,WebFetch"]
    else:
        cmd += ["--tools", ""]
    print("Claude:", run(cmd))


def check_openai():
    if not shutil.which("codex"):
        raise RuntimeError("Codex CLI not installed. Run: brew install codex && codex login")
    model = config.get("OPEN_AI_MODEL") or "gpt-6-luna"
    web_search = "live" if USE_TOOLS else "disabled"
    cmd = ["codex", "exec", "--model", model, "-c", f'web_search="{web_search}"', MESSAGE]
    print("OpenAI:", run(cmd))


if __name__ == "__main__":
    for check in (check_claude, check_openai):
        try:
            check()
        except Exception as e:
            print(f"{check.__name__} failed: {e}")
