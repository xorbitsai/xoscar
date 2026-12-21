"""Resolve a label request without consuming code or artifacts from the PR."""

import json
import os
import re
import subprocess
from pathlib import Path
from urllib.parse import urlencode


def resolve(run: dict, repo: str, repo_id: int) -> int | None:
    source = run.get("head_repository")
    branch = run.get("head_branch")
    sha = run.get("head_sha")
    if not source or not branch or not sha or run["repository"]["id"] != repo_id:
        return None
    full_name = source.get("full_name")
    if not isinstance(full_name, str):
        return None
    parts = full_name.split("/")
    if len(parts) != 2 or not all(parts):
        return None
    owner = parts[0]

    # Fork runs often have no linked PRs. Include closed PRs and compare
    # repository IDs as well as branch and SHA, even for same-repo runs.
    query = urlencode(
        {
            "state": "all",
            "head": f"{owner}:{branch}",
            "per_page": 100,
        }
    )
    pages = json.loads(
        subprocess.check_output(
            ["gh", "api", "--paginate", "--slurp", f"repos/{repo}/pulls?{query}"]
        )
    )
    matches = [
        pr
        for page in pages
        for pr in page
        if pr["base"]["repo"]["id"] == repo_id
        and (pr["head"]["repo"] or {}).get("id") == source["id"]
        and pr["head"]["ref"] == branch
        and pr["head"]["sha"] == sha
    ]
    if len(matches) != 1:
        return None

    pr = matches[0]
    number = pr.get("number")
    if type(number) is not int or number <= 0:
        return None
    # A PR can change the notification's run name. It may veto a stale
    # match but must never select the target or disambiguate candidates.
    title = run.get("display_title")
    if title not in (None, "Label PR unknown", f"Label PR {number}"):
        return None
    associations = [p for p in (run.get("pull_requests") or []) if p]
    if associations and not any(p.get("number") == number for p in associations):
        # A unique match with an exact run title must not be vetoed by
        # unrelated open PR associations. Skip any other inconsistency.
        if not (pr.get("state") == "closed" and title == f"Label PR {number}"):
            return None
    return number


def resolve_manual(raw: object, repo: str, repo_id: int) -> int:
    if (
        not isinstance(raw, str)
        or re.fullmatch(r"[1-9][0-9]{0,9}", raw, flags=re.ASCII) is None
    ):
        raise ValueError("invalid pull request number")
    number = int(raw)
    try:
        body = json.loads(
            subprocess.check_output(["gh", "api", f"repos/{repo}/pulls/{number}"])
        )
    except subprocess.CalledProcessError as exc:
        raise RuntimeError("failed to fetch pull request") from exc
    except (TypeError, json.JSONDecodeError) as exc:
        raise RuntimeError("invalid pull request response") from exc
    if (
        not isinstance(body, dict)
        or type(body.get("number")) is not int
        or body["number"] != number
        or not isinstance(body.get("base"), dict)
        or not isinstance(body["base"].get("repo"), dict)
        or body["base"]["repo"].get("id") != repo_id
        or body["base"]["repo"].get("full_name") != repo
    ):
        raise RuntimeError("unexpected pull request metadata")
    return number


if __name__ == "__main__":
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    repo = os.environ["GITHUB_REPOSITORY"]
    repo_id = int(os.environ["GITHUB_REPOSITORY_ID"])
    name = os.environ["GITHUB_EVENT_NAME"]
    if name == "workflow_run":
        number = resolve(event["workflow_run"], repo, repo_id)
    elif name == "workflow_dispatch":
        number = resolve_manual(event["inputs"]["pr_number"], repo, repo_id)
    else:
        raise RuntimeError("unsupported event")
    if number is None:
        print("::notice::No unique matching pull request. Skipping policy.")
    else:
        with open(os.environ["GITHUB_OUTPUT"], "a") as output:
            print(f"number={number}", file=output)
