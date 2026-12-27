"""Run the guide pages as written.

For each page, in a fresh folder: write its ``file`` blocks, execute its ``run``
blocks on the CPU, compare its ``output`` blocks, then load every run config and
``fragment`` alternative.
"""

from __future__ import annotations

import copy
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from testkit.docs import (
    REPO,
    code_blocks,
    fragment_target,
    guide_pages,
    json_values,
    missing_output_line,
)

TIMEOUT_SECONDS = 600

VALIDATE = """
import json, sys
from audiotrainer.runs.spec import RunSpecValidationError, load_run_spec_from_mapping
failed = []
for label, config in json.load(open(sys.argv[1])):
    try:
        load_run_spec_from_mapping(config, ".", source_label=label)
    except RunSpecValidationError as exc:
        failed.extend(exc.messages)
print("\\n".join(failed))
sys.exit(1 if failed else 0)
"""


def _environment(tmp_path: Path) -> dict[str, str]:
    """``realssl`` and ``python`` from this interpreter and this source tree, no GPU."""

    shims = tmp_path / "bin"
    shims.mkdir()
    python = shlex.quote(sys.executable)
    for name, command in (
        ("realssl", f"{python} -m audiotrainer.runs.cli"),
        ("python", python),
    ):
        shim = shims / name
        shim.write_text(f'#!/bin/sh\nexec {command} "$@"\n')
        shim.chmod(0o755)
    (tmp_path / "tmp").mkdir()
    env = dict(os.environ)
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env.update(
        PATH=f"{shims}{os.pathsep}{env['PATH']}",
        PYTHONPATH=str(REPO / "src"),
        TMPDIR=str(tmp_path / "tmp"),
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="1",
    )
    return env


def _run(command: list[str], *, cwd: Path, env: dict[str, str]) -> tuple[int, str]:
    log = cwd.parent / "command.log"
    with log.open("wb") as sink:
        process = subprocess.Popen(
            command,
            cwd=cwd,
            env=env,
            stdout=sink,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            code = process.wait(timeout=TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            # The queue stops its workers on SIGTERM and kills them on a second one.
            for sig in (signal.SIGTERM, signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(process.pid, sig)
                except ProcessLookupError:
                    break
                time.sleep(5)
            process.wait()
            code = -1
    return code, log.read_text(encoding="utf-8", errors="replace")


@pytest.mark.slow
@pytest.mark.parametrize("page", guide_pages(), ids=lambda page: page.name)
def test_guide_page_runs_as_written(page, tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    env = _environment(tmp_path)
    configs: list[tuple[str, object]] = []
    last_output = ""

    for block in code_blocks(page):
        if block.marker == "file":
            target = work / block.argument
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(block.text, encoding="utf-8")
            if target.suffix == ".json":
                values = json_values(block)
                assert len(values) == 1, f"{block.where}: a file holds one JSON value"
                if isinstance(values[0], dict) and "train" in values[0]:
                    configs.append((block.where, values[0]))
        elif block.marker == "fragment":
            base_name, keys = fragment_target(block)
            base = json.loads((work / base_name).read_text(encoding="utf-8"))
            for value in json_values(block):
                config = copy.deepcopy(base)
                section = config
                for key in keys[:-1]:
                    section = section[key]
                section[keys[-1]] = value
                configs.append((f"{block.where} {json.dumps(value)[:80]}", config))
        elif block.marker == "run":
            expected = int(block.argument.removeprefix("exit=")) if block.argument else 0
            code, last_output = _run(
                ["bash", "-euo", "pipefail", "-c", block.text], cwd=work, env=env
            )
            assert code == expected, (
                f"{block.where}: exit {code}, expected {expected}\n{last_output[-4000:]}"
            )
        elif block.marker == "output":
            line = missing_output_line(block.text, last_output)
            assert line is None, (
                f"{block.where}: line not in the output: {line!r}\n{last_output[-4000:]}"
            )

    if configs:
        jobs = work / "_validate.json"
        jobs.write_text(json.dumps(configs), encoding="utf-8")
        code, output = _run([sys.executable, "-c", VALIDATE, str(jobs)], cwd=work, env=env)
        assert code == 0, output[-4000:]
