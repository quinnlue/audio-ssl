"""Upload subprocess entry point. The parent enforces its deadline and stop requests."""

from __future__ import annotations

import argparse
from pathlib import Path

from audiossl.config.json_loader import _build_dataclass
from audiossl.config.run import HubConfig
from audiotrainer.hub.format import CONFIG, HubError, json_object
from audiotrainer.hub.publish import publish
from audiotrainer.hub.transport import open_hub
from audiotrainer.runs.ddp import _bind_to_parent
from audiotrainer.runs.files import write_json_atomic


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("step")
    parser.add_argument("parent", type=int)
    args = parser.parse_args()
    _bind_to_parent(args.parent)
    try:
        raw = json_object(args.run / CONFIG)["run"]["hub"]
        cfg = _build_dataclass(HubConfig, raw, "run.hub", strict_scalars=True)
        publish(open_hub(), cfg, args.run, args.checkpoint, args.work, args.step)
    except HubError as exc:
        error = str(exc)
    except Exception as exc:
        # Exception messages from the client can contain credentials, local paths or URLs.
        error = f"checkpoint upload failed ({type(exc).__name__})"
    else:
        error = None
    write_json_atomic(args.work / "outcome.json", {"error": error})


if __name__ == "__main__":
    main()
