"""Find what must not leave this machine: home paths, names, host names and credentials.

Findings are a kind and a place, never the text that was found.
"""

from __future__ import annotations

import ast
import getpass
import io
import platform
import re
import tokenize
from collections.abc import Iterator
from pathlib import Path
from typing import Any

HOME = "a home directory path"
USER = "this user's name"
HOST = "this machine's host name"
TOKEN = "an access token"
CREDENTIAL = "a credential: a literal for a name with token, secret, password or api_key"
URL_PASSWORD = "a password in a URL"

_SECRET_LENGTH = 8
#: Stands in a published config for a local path whose last part may not be shown either.
REMOVED = "local-path/removed"
_SECRET_NAME = re.compile(r"secret|password|passwd|api[_-]?key", re.I)
# "tokenizer" is everywhere in model code and names no token. So are special tokens such as
# ``pad_token``: a name with only "token" needs a value that looks like a secret one.
_TOKEN_NAME = re.compile(r"token(?!i[sz])", re.I)
_TOKEN_VALUE = re.compile(r"(?=[A-Za-z0-9_-]*[0-9])[A-Za-z0-9_-]{16,}")
_ENV_NAME = re.compile(r"[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+")
_HEX40 = re.compile(r"[0-9a-f]{40}")
_HOME_PATHS = (
    r"/(?:home|Users)/[\w.-]*\w",
    r"/root/(?=[\w.{$*~-])",
    r"(?i:\b[a-z]:[\\/]+users[\\/]+)(?=[\w.])",
)
_TOKENS = (
    r"(?<![A-Za-z0-9])(?:hf_[A-Za-z0-9]{20,}|gh[po]_[A-Za-z0-9]{20,}"
    r"|github_pat_[A-Za-z0-9_]{20,}|xox[abp]-[A-Za-z0-9-]{10,}|AKIA[0-9A-Z]{16}(?![0-9A-Z]))",
    r"(?<![\w-])sk-(?=[A-Za-z0-9_-]*[0-9])[A-Za-z0-9_-]{20,}",
    r"(?:wandb\.login\([^)\n]*?|(?<![A-Za-z0-9])(?i:(?:api[_-]?)?key)[\"']?\s*=\s*[\"']?)"
    r"(?<![0-9a-f])[0-9a-f]{40}(?![0-9a-f])",
    r"(?<![A-Za-z0-9])(?i:bearer)[ \t]+(?=[A-Za-z0-9._~+/=-]*[0-9])[A-Za-z0-9._~+/=-]{20,}",
)
# ``scheme://user:password@host``, but not a template with ``{...}``, ``$...`` or ``<...>``.
_URL = (
    r"(?<![\w+.-])[A-Za-z][\w+.-]*://[^\s/:@\"'{}$<>]*:[^\s/@\"'{}$<>]+@[\w\[]"
)


class Scanner:
    """The rules for this machine."""

    def __init__(self) -> None:
        rules = [(pattern, HOME) for pattern in _HOME_PATHS]
        try:
            home = str(Path.home()).rstrip("/\\")
        except (KeyError, OSError, RuntimeError):
            home = ""
        self.home = home
        self.user = self.host = ""
        if home:
            rules.append((re.escape(home) + r"(?![\w-]|\.\w)", HOME))
        try:
            user = getpass.getuser()
        except Exception:  # noqa: BLE001 — no passwd entry: there is no name to leave out
            user = ""
        self.user = user
        if user:
            name = re.escape(user)
            rules.append((rf"(?<![\w.-]){name}(?=@[\w\[{{$])@", USER))
            rules.append((rf"~{name}(?![\w-])", USER))
        host = self.host = platform.node()
        if len(host) >= 6 and re.search(r"[.0-9]", host):
            rules.append((rf"(?i:(?<![\w-]){re.escape(host)}(?![\w-]))", HOST))
        rules += [(pattern, TOKEN) for pattern in _TOKENS]
        rules.append((_URL, URL_PASSWORD))
        self._rules = [(re.compile(pattern), kind) for pattern, kind in rules]

    def text(self, text: str, operators: frozenset[int] = frozenset()) -> Iterator[tuple[int, str]]:
        """``(offset, kind)`` of each finding. ``operators`` are offsets of Python's ``~`` and ``@``."""
        for pattern, kind in self._rules:
            for match in pattern.finditer(text):
                if kind == USER:
                    sign = match.start() if match[0].startswith("~") else match.end() - 1
                    if sign in operators:
                        continue  # ``~data`` and ``data@weights`` are code, not a user.
                yield match.start(), kind

    def refused(self, text: str) -> bool:
        return next(self.text(text), None) is not None

    def source(self, content: bytes) -> tuple[int, str] | None:
        """``(line, kind)`` of the first finding in a Python file.

        Raises ``SyntaxError``, ``UnicodeError`` or ``ValueError`` if it cannot be read.
        """
        tree = ast.parse(content)
        encoding, _ = tokenize.detect_encoding(io.BytesIO(content).readline)
        text = content.decode(encoding).replace("\r\n", "\n").replace("\r", "\n")
        found = [
            (text.count("\n", 0, offset) + 1, kind)
            for offset, kind in self.text(text, _operators(text))
        ]
        for name, value in _assigned(tree):
            if _is_credential(name, _literal(value)):
                found.append((value.lineno, CREDENTIAL))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            # ``setdefault("API_KEY", "...")``: a name and its value as two arguments.
            for name, value in zip(node.args, node.args[1:]):
                text = _literal(value)
                if text and not text.startswith("-") and _is_credential(_literal(name) or "", text):
                    found.append((value.lineno, CREDENTIAL))
            if _is_login(node.func):
                for value in [*node.args, *(keyword.value for keyword in node.keywords)]:
                    if _HEX40.fullmatch(_literal(value) or ""):
                        found.append((value.lineno, TOKEN))
        return min(found, default=None)

    def config(self, value: Any, field: str = "") -> tuple[str, str] | None:
        """``(field, kind)`` of the first finding in the keys and values of a config."""
        if isinstance(value, dict):
            for key, item in value.items():
                if (kind := next((kind for _, kind in self.text(key)), None)) is not None:
                    return f"a key in {field or 'the top level'}", kind
                path = f"{field}.{key}" if field else key
                if isinstance(item, str) and _is_credential(key, item):
                    return path, CREDENTIAL
                if (found := self.config(item, path)) is not None:
                    return found
        elif isinstance(value, list):
            for index, item in enumerate(value):
                if (found := self.config(item, f"{field}[{index}]")) is not None:
                    return found
        elif isinstance(value, str):
            if (kind := next((kind for _, kind in self.text(value)), None)) is not None:
                return field, kind
        return None


def is_secret_name(name: str) -> bool:
    return _SECRET_NAME.search(name) is not None or _TOKEN_NAME.search(name) is not None


def _is_credential(name: str, value: str | None) -> bool:
    if value is None or value == REMOVED:
        return False
    if name.lower() == "key":
        return _HEX40.fullmatch(value) is not None
    if _SECRET_NAME.search(name):
        return len(value) >= _SECRET_LENGTH and _ENV_NAME.fullmatch(value) is None
    return _TOKEN_NAME.search(name) is not None and _TOKEN_VALUE.fullmatch(value) is not None


def _operators(text: str) -> frozenset[int]:
    starts = [0]
    for line in text.split("\n"):
        starts.append(starts[-1] + len(line) + 1)
    return frozenset(
        starts[token.start[0] - 1] + token.start[1]
        for token in tokenize.generate_tokens(io.StringIO(text).readline)
        if token.type == tokenize.OP and token.string in {"~", "@"}
    )


def _literal(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str | bytes):
        value = node.value
        return value.decode("latin-1") if isinstance(value, bytes) else value
    return None


def _target(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Subscript):
        node = node.slice
    return _literal(node) or ""


def _pairs(target: ast.AST, value: ast.AST) -> Iterator[tuple[str, ast.AST]]:
    sequence = ast.Tuple | ast.List
    if isinstance(target, sequence) and isinstance(value, sequence) and len(target.elts) == len(value.elts):
        for item, part in zip(target.elts, value.elts):
            yield from _pairs(item, part)
    else:
        yield _target(target), value


def _assigned(tree: ast.AST) -> Iterator[tuple[str, ast.AST]]:
    """Every place a name is given a value: ``=``, ``:``, keyword arguments and defaults."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                yield from _pairs(target, node.value)
        elif isinstance(node, ast.AnnAssign | ast.AugAssign | ast.NamedExpr) and node.value:
            yield from _pairs(node.target, node.value)
        elif isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values):
                if key is not None:
                    yield _target(key), value
        elif isinstance(node, ast.keyword) and node.arg:
            yield node.arg, node.value
        elif isinstance(node, ast.arguments):
            positional = [*node.posonlyargs, *node.args]
            for arg, value in zip(positional[len(positional) - len(node.defaults):], node.defaults):
                yield arg.arg, value
            for arg, value in zip(node.kwonlyargs, node.kw_defaults):
                if value is not None:
                    yield arg.arg, value


def _is_login(func: ast.AST) -> bool:
    """``wandb.login`` or a bare ``login``, as after ``from wandb import login``."""
    if isinstance(func, ast.Name):
        return func.id == "login"
    return (
        isinstance(func, ast.Attribute) and func.attr == "login"
        and isinstance(func.value, ast.Name) and func.value.id == "wandb"
    )
