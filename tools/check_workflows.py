#!/usr/bin/env python3
"""Guard GitHub Actions workflow supply-chain hygiene.

Every workflow under .github/workflows/ must:
1. Declare a top-level permissions block that does not grant write access
   (individual jobs may opt in to narrower write scopes as needed).
2. Pin every remote action reference (uses:) to a full 40-char commit SHA
   rather than a mutable tag or branch name.
3. Pass persist-credentials: false to actions/checkout so the job token is
   not left in .git/config during subsequent build or install steps.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"

SHA_PIN = re.compile(r"@[0-9a-f]{40}$")
USES_LINE = re.compile(r"^\s*(?:-\s*)?uses\s*:\s*(.+)$")
TOP_PERMS = re.compile(r"^permissions\s*:(.*)$")
LIST_ITEM = re.compile(r"^(\s*)-\s+(.*)$")
PERSIST_FALSE = re.compile(r"^\s*persist-credentials\s*:\s*false\s*$")


def _strip_comment(line: str) -> str:
    in_single = False
    in_double = False
    for i, ch in enumerate(line):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if i == 0 or line[i - 1].isspace():
                return line[:i].rstrip()
    return line.rstrip()


def _unquote(value: str) -> str:
    val = value.strip()
    if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
        return val[1:-1].strip()
    return val


def _check_top_permissions(name: str, lines: list[str]) -> list[str]:
    failures: list[str] = []
    idx = None
    inline = ""
    for i, raw in enumerate(lines):
        line = _strip_comment(raw)
        m = TOP_PERMS.match(line)
        if m:
            idx = i
            inline = m.group(1).strip()
            break
    if idx is None:
        return [f"{name}: missing top-level permissions block"]

    if inline:
        val = _unquote(inline)
        if val == "write-all":
            return [f"{name}: top-level permissions must not be write-all"]
        if val == "{}":
            return [f"{name}: top-level permissions block is empty"]
        if re.search(r"\bwrite\b", val):
            return [f"{name}: top-level permissions grants write ({val})"]
        return []

    entries = 0
    for raw in lines[idx + 1 :]:
        line = _strip_comment(raw)
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip())
        if indent == 0:
            break
        entries += 1
        if re.search(r":\s*write\b", line):
            failures.append(f"{name}: top-level permissions grants write ({line.strip()})")
    if entries == 0:
        failures.append(f"{name}: top-level permissions block is empty")
    return failures


def _check_uses_and_checkout(name: str, lines: list[str]) -> list[str]:
    failures: list[str] = []
    cleaned = [_strip_comment(raw) for raw in lines]

    for line in cleaned:
        m = USES_LINE.match(line)
        if not m:
            continue
        ref = _unquote(m.group(1))
        if ref.startswith("./") or ref.startswith("docker://"):
            continue
        if not SHA_PIN.search(ref):
            failures.append(f"{name}: action is not pinned to a 40-char commit SHA ({ref})")

    i = 0
    while i < len(cleaned):
        line = cleaned[i]
        m = LIST_ITEM.match(line)
        if not m:
            i += 1
            continue
        item_indent = len(m.group(1))
        step_lines = [line]
        j = i + 1
        while j < len(cleaned):
            nxt = cleaned[j]
            if not nxt.strip():
                j += 1
                continue
            nxt_indent = len(nxt) - len(nxt.lstrip())
            if nxt_indent <= item_indent:
                break
            step_lines.append(nxt)
            j += 1

        is_checkout = False
        for sline in step_lines:
            um = USES_LINE.match(sline)
            if um and _unquote(um.group(1)).startswith("actions/checkout@"):
                is_checkout = True
                break
        if is_checkout and not any(PERSIST_FALSE.match(sline) for sline in step_lines):
            failures.append(f"{name}: actions/checkout step must set persist-credentials: false")
        i = j

    return failures


def check_workflow(name: str, text: str) -> list[str]:
    lines = text.splitlines()
    return [
        *_check_top_permissions(name, lines),
        *_check_uses_and_checkout(name, lines),
    ]


def self_test() -> list[str]:
    sha = "11d5960a326750d5838078e36cf38b85af677262"
    valid = f"""\
name: ok
permissions:
  contents: read
jobs:
  build:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@{sha} # v4
        with:
          persist-credentials: false
      - uses: ./local-action
  attest:
    runs-on: ubuntu-latest
    permissions:
      contents: read
      attestations: write
    steps:
      - run: echo ok
"""
    missing_perms = f"""\
name: bad
jobs:
  build:
    steps:
      - uses: actions/checkout@{sha}
        with:
          persist-credentials: false
"""
    top_write = f"""\
name: bad
permissions:
  contents: write
jobs:
  build:
    steps:
      - uses: actions/checkout@{sha}
        with:
          persist-credentials: false
"""
    unpinned = """\
name: bad
permissions:
  contents: read
jobs:
  build:
    steps:
      - uses: actions/checkout@v4
        with:
          persist-credentials: false
"""
    no_persist = f"""\
name: bad
permissions:
  contents: read
jobs:
  build:
    steps:
      - uses: actions/checkout@{sha}
"""
    write_all = f"""\
name: bad
permissions: write-all
jobs:
  build:
    steps:
      - uses: actions/checkout@{sha}
        with:
          persist-credentials: false
"""
    empty_perms = f"""\
name: bad
permissions:
jobs:
  build:
    steps:
      - uses: actions/checkout@{sha}
        with:
          persist-credentials: false
"""
    failures: list[str] = []
    if check_workflow("valid.yml", valid):
        failures.append(f"self_test: valid fixture failed: {check_workflow('valid.yml', valid)}")
    for label, text, expected in [
        ("missing_perms", missing_perms, "missing top-level permissions"),
        ("top_write", top_write, "grants write"),
        ("write_all", write_all, "write-all"),
        ("empty_perms", empty_perms, "empty"),
        ("unpinned", unpinned, "40-char commit SHA"),
        ("no_persist", no_persist, "persist-credentials: false"),
    ]:
        got = check_workflow(f"{label}.yml", text)
        if not any(expected in msg for msg in got):
            failures.append(f"self_test: {label} did not report {expected!r}: {got}")
    return failures


def main() -> int:
    failed = self_test()
    workflows = sorted(WORKFLOWS.glob("*.yml")) + sorted(WORKFLOWS.glob("*.yaml"))
    if not workflows:
        print(f"FAIL: no workflow files found in {WORKFLOWS}")
        return 1

    for path in workflows:
        failed.extend(check_workflow(path.name, path.read_text(encoding="utf-8")))

    if failed:
        for item in failed:
            print(f"FAIL: {item}")
        return 1
    print(f"OK: {len(workflows)} workflow(s) declare minimal permissions and pin actions by commit SHA")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
