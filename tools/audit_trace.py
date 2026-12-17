"""Verify the published invariants of a summarized H3 experiment trace."""

import argparse
import json
from pathlib import Path


def audit_case(case):
    commits = case["commits"]
    if not commits or [row["chunk"] for row in commits] != list(range(len(commits))):
        raise ValueError("commit indices must be contiguous and start at zero")
    versions = [row["version"] for row in commits]
    if versions != sorted(versions) or versions[-1] <= versions[0]:
        raise ValueError("expected an increasing control version without rollback")
    if any(row["history_unchanged"] is not True for row in commits):
        raise ValueError("the trace reports a history change")
    if case["history_immutable"] is not True or case["latest_wins"] is not True:
        raise ValueError("the recorded case did not pass the protocol invariants")
    print(f'{case["name"]}: {len(commits)} commits, versions {versions[0]} through {versions[-1]}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    cases = json.loads(args.trace.read_text(encoding="utf-8"))["cases"]
    if not cases:
        parser.error("trace contains no cases")
    for case in cases:
        try:
            audit_case(case)
        except (KeyError, TypeError, ValueError) as error:
            parser.exit(1, f'{case.get("name", "case")}: {error}\n')


if __name__ == "__main__":
    main()
