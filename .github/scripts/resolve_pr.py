"""Resolve a label request without consuming code or artifacts from the PR."""

import json
import os
import subprocess
from pathlib import Path
from urllib.parse import urlencode


def resolve(run: dict, repo: str, repo_id: int) -> int | None:
    source = run.get("head_repository")
    branch = run.get("head_branch")
    sha = run.get("head_sha")
    if not source or not branch or not sha or run["repository"]["id"] != repo_id:
        return None

    # Fork runs often have no linked PRs. Include closed PRs and compare
    # repository IDs as well as branch and SHA, even for same-repo runs.
    query = urlencode(
        {
            "state": "all",
            "head": f"{source['owner']['login']}:{branch}",
            "per_page": 100,
        }
    )
    pages = json.loads(
        subprocess.check_output(
            ["gh", "api", "--paginate", "--slurp", f"repos/{repo}/pulls?{query}"]
        )
    )
    matches = [
        pr["number"]
        for page in pages
        for pr in page
        if pr["base"]["repo"]["id"] == repo_id
        and (pr["head"]["repo"] or {}).get("id") == source["id"]
        and pr["head"]["ref"] == branch
        and pr["head"]["sha"] == sha
    ]
    if len(matches) != 1:
        return None

    number = matches[0]
    if type(number) is not int or number <= 0:
        return None
    linked = run.get("pull_requests") or []
    if linked and not any(pr["number"] == number for pr in linked):
        return None
    # A PR can change the notification's run name. It may veto a stale
    # match but must never select the target or disambiguate candidates.
    if run.get("display_title") not in (None, f"Label PR {number}", "Label PR unknown"):
        return None
    return number


if __name__ == "__main__":
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    number = resolve(
        event["workflow_run"],
        os.environ["GITHUB_REPOSITORY"],
        int(os.environ["GITHUB_REPOSITORY_ID"]),
    )
    if number is None:
        print("::notice::No unique matching pull request. Skipping policy.")
    else:
        with open(os.environ["GITHUB_OUTPUT"], "a") as output:
            print(f"number={number}", file=output)
