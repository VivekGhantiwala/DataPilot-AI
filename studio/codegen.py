"""A static gate for model-written pandas snippets.

The worker already withholds dangerous builtins, but that check happens inside
the process that runs the code. Parse first and walk the tree instead: string
blocking is defeated by `getattr(__builtins__, 'ev' + 'al')`, an AST is not.
A rejection here is a normal failure, so `studio.ask` feeds the reason back
into its one repair attempt.
"""

import ast

MAX_CHARS = 4000
MAX_LINES = 40

# Names the worker hides; refusing them up front gives the repair loop a
# sentence it can act on instead of a NameError from a half-run snippet.
BLOCKED_NAMES = frozenset({
    "open", "eval", "exec", "compile", "__import__", "input", "breakpoint",
    "globals", "locals", "vars", "getattr", "setattr", "delattr",
    "exit", "quit", "help", "memoryview", "super", "type", "object",
})

BLOCKED_ROOTS = frozenset({
    "os", "sys", "subprocess", "socket", "requests", "urllib", "pathlib",
    "shutil", "importlib", "builtins", "ctypes", "pickle",
})


class CodeRejected(ValueError):
    """The snippet may not run."""


def check(code):
    """Parse the snippet and refuse anything that could reach outside pandas."""
    if not isinstance(code, str) or not code.strip():
        raise CodeRejected("The snippet was empty.")
    if len(code) > MAX_CHARS:
        raise CodeRejected(f"The snippet was longer than {MAX_CHARS} characters.")
    if len(code.splitlines()) > MAX_LINES:
        raise CodeRejected(f"The snippet was longer than {MAX_LINES} lines.")
    try:
        tree = ast.parse(code, filename="<ask>", mode="exec")
    except SyntaxError as exc:
        raise CodeRejected(f"The snippet was not valid Python ({exc.msg}, line {exc.lineno}).")
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if isinstance(node, ast.ImportFrom):
                name = (node.module or "<relative>").split(".")[0]
            else:
                name = node.names[0].name.split(".")[0] if node.names else "<module>"
            raise CodeRejected(
                f"The snippet tried to import {name!r}. pandas (pd), numpy (np) and "
                "matplotlib.pyplot (plt) are already imported, so no import line is needed.")
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            raise CodeRejected("The snippet tried to change scope.")
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise CodeRejected("The snippet reached for a private attribute.")
        if isinstance(node, ast.Name):
            if node.id in BLOCKED_NAMES:
                raise CodeRejected(f"The snippet used a blocked name: {node.id}.")
            if node.id in BLOCKED_ROOTS:
                raise CodeRejected(f"The snippet used a blocked module: {node.id}.")
    return tree
