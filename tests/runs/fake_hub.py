"""A file-backed Hub with immutable revisions and atomic visibility of commits."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import socket
import tempfile
import time
from pathlib import Path

from audiotrainer.hub.transport import Revision


def prohibit_network(set_attribute=setattr) -> None:
    def refuse():
        Path(os.environ["FAKE_HUB_ROOT"], "network-attempt").touch()
        raise AssertionError("network access is forbidden in Hub tests")

    for method in ("connect", "connect_ex"):
        original = getattr(socket.socket, method)

        def guarded(self, address, original=original):
            if self.family in {socket.AF_INET, socket.AF_INET6}:
                refuse()
            return original(self, address)

        set_attribute(socket.socket, method, guarded)

    def no_dns(*args, **kwargs):
        refuse()

    set_attribute(socket, "getaddrinfo", no_dns)


class FakeHub:
    def __init__(self, root: Path) -> None:
        self.root = root

    def _repo(self, repo: str) -> Path:
        return self.root / repo

    def _commit(self, repo: str, commit: str) -> Path:
        return self._repo(repo) / "commits" / commit

    def revision(self, repo: str, revision: str | None = None) -> Revision | None:
        path = self._repo(repo)
        if not path.is_dir():
            return None
        self.log("revision", revision)
        head = (path / "HEAD").read_text()
        visibility = json.loads((path / "private").read_text())
        if (self.root / "flip-visibility").exists():
            remaining = int((self.root / "flip-visibility").read_text())
            (self.root / "flip-visibility").write_text(str(remaining - 1))
            if remaining <= 0:
                visibility = False
        if revision is None or revision in {"main", "refs/heads/main"}:
            return Revision(head, visibility)
        return Revision(revision, visibility) if self._commit(repo, revision).is_dir() else None

    def log(self, action: str, *args) -> None:
        with (self.root / "calls.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps([action, *args]) + "\n")

    def create(self, repo: str, *, private: bool) -> None:
        path = self._repo(repo)
        if path.exists():
            return
        self.log("create", private)
        initial = "0" * 40
        (path / "commits" / initial).mkdir(parents=True)
        (path / "HEAD").write_text(initial)
        (path / "private").write_text(json.dumps(private))

    def files(self, repo: str, commit: str, folder: str) -> set[str]:
        self.log("files", commit, folder)
        base = self._commit(repo, commit)
        return {(folder + "/" + str(path.relative_to(base / folder)))
                for path in (base / folder).rglob("*") if path.is_file()}

    def download(self, repo: str, commit: str, name: str) -> Path:
        self.log("download", commit, name)
        path = self._commit(repo, commit) / name
        if not path.is_file():
            raise FileNotFoundError(name)
        return path

    def publish(
        self, repo: str, parent: str, step: str, files: dict[str, Path], delete: set[str],
    ) -> None:
        self.log("publish", parent, step)
        if (self.root / f"fail-{step}").exists():
            raise OSError("fake upload failure")
        if (self.root / f"block-{step}").exists():
            (self.root / "uploading").write_text(str(os.getpid()))
            while (self.root / f"block-{step}").exists():
                time.sleep(0.05)
        path = self._repo(repo)
        if parent != (path / "HEAD").read_text():
            raise RuntimeError("fake commit parent mismatch")
        commit = hashlib.sha1((parent + step).encode()).hexdigest()
        dest = self._commit(repo, commit)
        with tempfile.TemporaryDirectory(dir=path) as work:
            staging = Path(work) / "commit"
            shutil.copytree(self._commit(repo, parent), staging)
            for stale in delete:
                (staging / stale).unlink()
            for name, source in files.items():
                final = staging / step / name
                final.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, final)
            staging.rename(dest)
        next_head = path / "next-head"
        next_head.write_text(commit)
        next_head.replace(path / "HEAD")
