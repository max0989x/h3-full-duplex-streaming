"""Submit one versioned text event to a running H3 research prototype."""

import argparse
import json
import os
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_file", type=Path, help="existing raw-events.jsonl")
    parser.add_argument("--version", required=True, type=int)
    parser.add_argument("--event-id", required=True)
    parser.add_argument("prompt")
    args = parser.parse_args()

    if args.version < 1 or not args.event_id.strip() or not args.prompt.strip():
        parser.error("provide a positive version, a nonempty event ID and a nonempty prompt")
    if not args.input_file.is_file():
        parser.error("the runner has not created the input file")

    with args.input_file.open("r+", encoding="utf-8") as handle:
        previous = [json.loads(line)["version"] for line in handle if line.strip()]
        if previous and args.version <= max(previous):
            parser.error("the event version must exceed all submitted versions")
        row = {
            "version": args.version,
            "event_id": args.event_id,
            "prompt": args.prompt,
            "submitted_monotonic_ns": time.monotonic_ns(),
        }
        handle.write(json.dumps(row) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    print(f"Submitted {args.event_id} at version {args.version}")


if __name__ == "__main__":
    main()
