#!/usr/bin/env python3
"""Run the offline tools/check_*.py scripts and summarize the results.

Usage:
    python tools/run_checks.py [--list] [--verbose] [--timeout SECONDS]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"

# Scripts that cannot run on a clean checkout. They stay available to run by hand.
SKIP = {
    "check_chat_render.py": "needs Playwright and a running Studio server",
    "check_cpu_draft.py": "needs Playwright and a running Studio server",
    "check_muse_pairs.py": "needs a visible CUDA GPU and the built Muse runtime",
    "check_pack_index.py": "needs a GGUF path argument",
    "check_quality.py": "runs against a live server or saved results",
}


def discover() -> list[Path]:
    return sorted(TOOLS.glob("check_*.py"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--list", action="store_true", help="list checks and exit")
    parser.add_argument("--verbose", action="store_true", help="show output for passing checks too")
    parser.add_argument("--timeout", type=float, default=300, help="per-check timeout in seconds (default 300)")
    args = parser.parse_args()

    scripts = discover()
    selected = [p for p in scripts if p.name not in SKIP]
    skipped = [p for p in scripts if p.name in SKIP]

    if args.list:
        for path in selected:
            print(f"RUN   {path.name}")
        for path in skipped:
            print(f"SKIP  {path.name}: {SKIP[path.name]}")
        return 0

    failed: list[str] = []
    started = time.perf_counter()
    for path in selected:
        t0 = time.perf_counter()
        try:
            result = subprocess.run(
                [sys.executable, str(path)],
                cwd=ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=args.timeout,
            )
        except subprocess.TimeoutExpired:
            elapsed = time.perf_counter() - t0
            print(f"FAIL  {path.name}  ({elapsed:.1f}s, timeout after {args.timeout:g}s)")
            failed.append(path.name)
            continue
        elapsed = time.perf_counter() - t0
        output = (result.stdout + result.stderr).strip()
        if result.returncode == 0:
            print(f"PASS  {path.name}  ({elapsed:.1f}s)")
            if args.verbose and output:
                print(output)
        else:
            print(f"FAIL  {path.name}  ({elapsed:.1f}s, exit {result.returncode})")
            if output:
                print(output)
            failed.append(path.name)

    for path in skipped:
        print(f"SKIP  {path.name}: {SKIP[path.name]}")

    total = time.perf_counter() - started
    print(f"\n{len(selected) - len(failed)} passed, {len(failed)} failed, {len(skipped)} skipped in {total:.1f}s")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
