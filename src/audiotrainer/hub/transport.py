"""The Hub operations used by checkpoint publishing and evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi, hf_hub_download
from huggingface_hub.utils import EntryNotFoundError, RepositoryNotFoundError


@dataclass(frozen=True)
class Revision:
    commit: str
    private: bool | None


class Hub(Protocol):
    def revision(self, repo: str, revision: str | None = None) -> Revision | None: ...
    def create(self, repo: str, *, private: bool) -> None: ...
    def files(self, repo: str, commit: str, folder: str) -> set[str]: ...
    def download(self, repo: str, commit: str, name: str) -> Path: ...
    def publish(
        self, repo: str, parent: str, step: str, files: dict[str, Path], delete: set[str]
    ) -> None: ...


class HuggingFaceHub:
    def __init__(self) -> None:
        self.api = HfApi()

    def revision(self, repo: str, revision: str | None = None) -> Revision | None:
        try:
            info = self.api.model_info(repo, revision=revision, timeout=15)
        except RepositoryNotFoundError:
            return None
        return Revision(info.sha or "", info.private)

    def create(self, repo: str, *, private: bool) -> None:
        self.api.create_repo(repo, private=private, exist_ok=True)

    def files(self, repo: str, commit: str, folder: str) -> set[str]:
        from huggingface_hub.hf_api import RepoFile

        try:
            return {
                entry.path for entry in self.api.list_repo_tree(
                    repo, path_in_repo=folder, revision=commit, recursive=True
                )
                if isinstance(entry, RepoFile)
            }
        except EntryNotFoundError:
            return set()

    def download(self, repo: str, commit: str, name: str) -> Path:
        return Path(hf_hub_download(repo, name, revision=commit, etag_timeout=15))

    def publish(
        self, repo: str, parent: str, step: str, files: dict[str, Path], delete: set[str]
    ) -> None:
        operations = [
            CommitOperationAdd(path_in_repo=f"{step}/{name}", path_or_fileobj=str(path))
            for name, path in sorted(files.items())
        ]
        operations.extend(CommitOperationDelete(path_in_repo=name) for name in sorted(delete))
        self.api.create_commit(
            repo, operations, parent_commit=parent, commit_message=f"Publish {step}"
        )


def open_hub() -> Hub:
    # The HF client resolves authentication from the environment or login cache.
    return HuggingFaceHub()
