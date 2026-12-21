"""Lint the SQL inside Alembic migrations with sqlfluff (P5.11).

    uv run python scripts/lint_migrations.py                    # every migration
    uv run python scripts/lint_migrations.py migrations/versions/0004_*.py

Every string literal passed to `op.execute(...)` is parsed as PostgreSQL and linted with the
rules in `.sqlfluff`. SQL built at run time (an f-string or a helper call, such as the role
statements in 0003) cannot be linted statically and is listed as skipped.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import sqlfluff

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / ".sqlfluff"


def statements(path: Path) -> tuple[list[tuple[int, str]], list[int]]:
    """(line, SQL) for each literal `op.execute` argument, and lines of dynamic ones."""
    literal, dynamic = [], []
    for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "execute"
            and node.args
        ):
            continue
        arg = node.args[0]
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
            literal.append((node.lineno, arg.value))
        else:
            dynamic.append(node.lineno)
    return literal, dynamic


def main(paths: list[Path]) -> int:
    problems = 0
    for path in paths:
        literal, dynamic = statements(path)
        for line, sql in literal:
            for v in sqlfluff.lint(sql, config_path=str(CONFIG)):
                problems += 1
                print(
                    f"{path.relative_to(ROOT)}:{line + v['start_line_no'] - 1}: "
                    f"{v['code']} {v['description']}"
                )
        if dynamic:
            print(f"{path.relative_to(ROOT)}: skipped dynamic SQL at lines {dynamic}")
    print(f"{len(paths)} migration(s), {problems} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    args = [Path(a).resolve() for a in sys.argv[1:]]
    sys.exit(main(args or sorted((ROOT / "migrations" / "versions").glob("*.py"))))
