"""Upload subprocess entry point. The parent enforces its deadline and stop requests."""

from __future__ import annotations

import argparse
import ctypes
import os
import sys
from pathlib import Path

from huggingface_hub.utils import HfHubHTTPError

from audiossl.config.run import HubConfig
from audiotrainer.hub.format import HubError
from audiotrainer.hub.publish import HubRefused, HubRepositoryRefused, publish
from audiotrainer.hub.queue import file_key
from audiotrainer.hub.transport import open_hub
from audiotrainer.runs.ddp import _bind_to_parent
from audiotrainer.runs.files import write_json_atomic


def _lower_priority() -> None:
    try:
        os.nice(3)
    except OSError:
        pass
    if sys.platform == "linux":
        # Best-effort class, lowest I/O priority. Some containers block ioprio_set.
        libc = ctypes.CDLL(None)
        if hasattr(libc, "ioprio_set"):
            libc.ioprio_set(1, 0, (2 << 13) | 7)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("step")
    parser.add_argument("parent", type=int)
    parser.add_argument("repo_id")
    parser.add_argument("--allow-public", action="store_true")
    parser.add_argument("--snapshot")
    parser.add_argument("--trained-attempt")
    parser.add_argument("--file-key", type=int, nargs=4)
    parser.add_argument("--background", action="store_true")
    args = parser.parse_args()
    _bind_to_parent(args.parent)
    if args.background:
        _lower_priority()
    state = "failed"

    def record_size(bytes_total: int) -> None:
        try:
            write_json_atomic(args.work / "progress.json", {"bytes_total": bytes_total})
        except OSError:
            pass

    try:
        if args.file_key is not None and file_key(args.checkpoint) != args.file_key:
            raise HubRefused("the saved file changed before it could be read")
        cfg = HubConfig(repo_id=args.repo_id, private=not args.allow_public)
        publish(
            open_hub(), cfg, args.run, args.checkpoint, args.work, args.step,
            snapshot=args.snapshot, trained_attempt=args.trained_attempt, expected_file=args.file_key,
            on_prepared=record_size,
        )
    except HubRepositoryRefused as exc:
        state, error = "repo_refused", str(exc)
    except HubRefused as exc:
        state, error = "refused", str(exc)
    except HubError as exc:
        error = str(exc)
    except HfHubHTTPError as exc:
        status = exc.response.status_code if exc.response is not None else None
        if status in {401, 403}:
            state = "repo_refused"
        error = f"Hub request failed (HTTP {status})" if status else "Hub request failed"
    except Exception as exc:
        # Exception messages from the client can contain credentials, local paths or URLs.
        error = f"checkpoint upload failed ({type(exc).__name__})"
    else:
        state, error = "completed", None
    write_json_atomic(args.work / "outcome.json", {"state": state, "error": error})


if __name__ == "__main__":
    main()
