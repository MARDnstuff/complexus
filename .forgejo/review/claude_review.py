"""Review a pull request with Claude Code and post the result to Forgejo.

Runs inside the "Claude review" workflow and uses only the standard library.
"""

import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
DIFF_FILE = Path(".claude-review/changes.diff")
SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "findings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "line": {"type": "integer"},
                    "severity": {"type": "string", "enum": ["high", "medium", "low"]},
                    "problem": {"type": "string"},
                },
                "required": ["path", "line", "severity", "problem"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["summary", "findings"],
    "additionalProperties": False,
}


def make_diff(base, head):
    """Return the changes that the pull request adds on top of its base."""
    return subprocess.run(
        ["git", "-c", "core.quotePath=false", "diff", "--no-ext-diff", f"{base}...{head}"],
        check=True, capture_output=True, text=True, errors="replace",
    ).stdout


def lines_in_diff(diff):
    """Map each changed file to the new-version line numbers its diff shows."""
    shown, path, line, old_left, new_left = {}, None, 0, 0, 0
    for text in diff.splitlines():
        if old_left > 0 or new_left > 0:
            if text.startswith("\\"):
                continue
            if text.startswith("-"):
                old_left -= 1
                continue
            if not text.startswith("+"):
                old_left -= 1
            new_left -= 1
            if path:
                shown[path].add(line)
            line += 1
        elif text.startswith("+++ "):
            name = text[4:].rstrip("\t")
            path = name[2:] if name.startswith("b/") else None
            if path:
                shown.setdefault(path, set())
        elif match := re.match(r"@@ -\d+(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", text):
            old_left = int(match[1] or 1)
            line = int(match[2])
            new_left = int(match[3] or 1)
    return shown


def hide_secrets(review):
    """Mask the job's tokens, in case text in the diff tricked Claude into quoting one."""
    text = json.dumps(review)
    for name in ("CLAUDE_CODE_OAUTH_TOKEN", "REVIEW_POST_TOKEN"):
        if secret := os.environ.get(name):
            text = text.replace(secret, "[hidden]")
    return json.loads(text)


def ask_claude(title):
    """Run Claude Code with read-only tools and return its structured review."""
    prompt = (
        (HERE / "instructions.md").read_text(encoding="utf-8")
        + f"\nPull request title: {title}\nThe diff is in {DIFF_FILE}.\n"
    )
    env = {k: v for k, v in os.environ.items() if k != "REVIEW_POST_TOKEN"}
    run = subprocess.run(
        [
            "claude", "-p", "--restricted", "--strict-mcp-config",
            "--tools", "Read,Grep,Glob",
            "--model", os.environ.get("REVIEW_MODEL", "sonnet"),
            "--effort", os.environ.get("REVIEW_EFFORT", "medium"),
            "--no-session-persistence", "--output-format", "json",
            "--json-schema", json.dumps(SCHEMA),
        ],
        input=prompt, capture_output=True, text=True, env=env, check=False,
    )
    try:
        answer = json.loads(run.stdout)
    except json.JSONDecodeError:
        sys.exit(f"Claude Code gave no readable answer.\n{run.stdout}\n{run.stderr}")
    if answer.get("is_error") or not answer.get("structured_output"):
        sys.exit(f"The review did not finish: {answer.get('result')}\n{run.stderr}")
    return hide_secrets(answer["structured_output"])


def post(path, payload):
    """Send one request to the Forgejo API."""
    request = urllib.request.Request(
        f"{os.environ['SERVER_URL'].rstrip('/')}/api/v1/repos/{os.environ['REPOSITORY']}{path}",
        data=json.dumps(payload).encode(),
        headers={
            "Authorization": f"token {os.environ['REVIEW_POST_TOKEN']}",
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def publish(review, shown, head):
    """Post findings on their lines, and in the summary when a line isn't in the diff."""
    number = os.environ["PR_NUMBER"]
    comments, others = [], []
    for item in review["findings"]:
        text = f"**{item['severity'].capitalize()}:** {item['problem']}"
        if item["line"] in shown.get(item["path"], ()):
            comments.append({"path": item["path"], "new_position": item["line"], "body": text})
        else:
            others.append(f"- `{item['path']}`, line {item['line']}. {text}")
    count = len(review["findings"])
    found = "No problems found." if count == 0 else f"Problems found: {count}."
    body = "\n\n".join(["## Claude review", f"{found} {review['summary']}", *others])
    try:
        post(f"/pulls/{number}/reviews",
             {"event": "COMMENT", "commit_id": head, "body": body, "comments": comments})
    except urllib.error.HTTPError as error:
        print(f"Posting a review failed ({error.code}: {error.read().decode(errors='replace')}). "
              "Posting one comment instead.")
        listed = [f"- `{c['path']}`, line {c['new_position']}. {c['body']}" for c in comments]
        post(f"/issues/{number}/comments", {"body": "\n\n".join([body, *listed])})


def main():
    head = os.environ["HEAD_SHA"]
    diff = make_diff(os.environ["BASE_SHA"], head)
    if not diff.strip():
        print("The pull request has no changes to review.")
        return
    DIFF_FILE.parent.mkdir(exist_ok=True)
    DIFF_FILE.write_text(diff, encoding="utf-8")
    review = ask_claude(os.environ.get("PR_TITLE", ""))
    publish(review, lines_in_diff(diff), head)
    high = sum(item["severity"] == "high" for item in review["findings"])
    print(f"Review posted: {len(review['findings'])} findings, {high} high.")
    if high and os.environ.get("FAIL_ON_HIGH") == "true":
        sys.exit("Failing the check because of high-severity findings.")


if __name__ == "__main__":
    main()
