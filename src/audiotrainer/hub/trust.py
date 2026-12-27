"""Which downloaded checkpoint folders this process may import code from.

Kept free of other imports: ``load_plugins`` calls it before every plugin import.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

MARKER = "hub-source.json"
_TRUSTED: set[Path] = set()


def trust_folder(folder: str | Path) -> None:
    _TRUSTED.add(Path(folder).resolve())


def trusted_folders() -> list[str]:
    """For a child process, which has to import the same code."""
    return sorted(map(str, _TRUSTED))


def is_trusted(folder: Path) -> bool:
    return folder.resolve() in _TRUSTED


def check_code_origin(paths: Iterable[Path]) -> None:
    """Refuse when code from, or a config in, an untrusted download would be imported.

    ``paths`` are the folder of the config and its plugin files, all resolved.
    """
    folders = {
        folder for path in paths for folder in (path, *path.parents)
        if (folder / MARKER).is_file()
    }
    for folder in sorted(folders):
        if not is_trusted(folder):
            from audiotrainer.hub.download import verify_downloaded_run

            verify_downloaded_run(folder, trust_code=False)  # Raises if it holds code.
