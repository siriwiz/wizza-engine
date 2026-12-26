"""Run a matched local workload or compare saved runs. No request token cap."""

import argparse
from contextlib import closing
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory
from threading import Barrier
import json
from pathlib import Path
import re
import sqlite3
import time
import urllib.request as u

tasks = [
    ("warm", "What is 2+3? Reply only with a digit."),
    (
        "math",
        "A shop sells 37 boxes of 23 pencils and gives 49 pencils away from the total. How many remain? Return only the integer.",
    ),
    (
        "json",
        'Return only a JSON array of 12 objects in ascending order, each with keys "id" from 1 through 12 and "square" equal to id squared. No markdown.',
    ),
    (
        "thai",
        "มะลิมีลูกแก้ว 44 ลูก ให้เพื่อน 17 ลูก แล้วซื้อเพิ่มอีก 8 ลูก ตอนนี้มีลูกแก้วทั้งหมดกี่ลูก ตอบสั้น ๆ เป็นภาษาไทยโดยใช้เลขอารบิก",
    ),
    (
        "logic",
        "A drawer contains 6 red, 8 green and 10 blue marbles. Without looking, how many must I draw to guarantee 3 of a single color? Reply with only the integer.",
    ),
]


def check(task, s):
    s = s.strip()
    if task in ("code", "sql"):
        return not s.startswith(chr(96)) and grade(task, s)
    if task == "json":
        try:
            return json.loads(s) == [dict(id=i, square=i * i) for i in range(1, 13)]
        except ValueError:
            return False
    if task == "thai":
        return bool(re.search("[ก-๙]", s)) and re.findall(r"\d+", s) == ["35"]
    return s == dict(warm="5", math="802", logic="7")[task]


tasks.append(
    (
        "code",
        "Write only the Python function header for a function named claim accepting parameters conn and job_id in that order, then on the next line return the literal True. No markdown.",
    )
)
tasks.append(
    (
        "sql",
        "A SQLite jobs table has columns id (integer primary key) and state. Write one SQL UPDATE statement that atomically claims job id 7 only if queued by changing state to running and returning its id. Return only SQL.",
    )
)


def grade(key, s):
    s = re.sub(r"^```(?:python|sql)?\s*|\s*```$", "", s.strip(), flags=re.I)
    if key == "code":
        return bool(re.fullmatch(r"def claim\(conn, *job_id\):\n +return True", s))
    if key == "sql":
        # Accept only the exact statement grammar tested below.
        valid = s.isascii() and bool(
            re.fullmatch(
                r"update jobs set state *= *'running' where (?:id *= *7 and state *= *'queued'|state *= *'queued' and id *= *7) returning id *;?",
                " ".join(s.split()),
                re.I,
            )
        )
        if not valid:
            return False
        # Execute only a single allow-listed statement against an isolated in-memory fixture.
        with closing(sqlite3.connect(":memory:")) as db:
            db.execute("create table jobs(id integer primary key,state text)")
            db.executemany(
                "insert into jobs values (?,?)", [(7, "queued"), (8, "queued")]
            )
            return (
                db.execute(" ".join(s.split())).fetchall() == [(7,)]
                and db.execute(s).fetchall() == []
                and db.execute("select state from jobs where id=8").fetchone()
                == ("queued",)
            )
    if key in ("logic", "math", "thai"):
        first = s.replace("**", "").splitlines()
        return bool(first and check(key, first[0]))
    return check(key, s)


def concurrent_claim(answer):
    """Race four independent connections for a single pending job."""
    blocks = re.findall(r"`{3}(?:sql)?\s*\n(.*?)`{3}", answer, re.I | re.S)
    sql = (blocks[0] if len(blocks) == 1 else answer).strip()
    sql = re.sub(r"^```(?:sql)?\s*|\s*```$", "", sql, flags=re.I)
    if chr(96) in sql or not grade("sql", sql):
        return False
    with TemporaryDirectory(prefix="wizza-claim-") as tmp:
        path = Path(tmp) / "jobs.sqlite"
        with closing(sqlite3.connect(path)) as db:
            db.executescript(
                "CREATE TABLE jobs(id INTEGER PRIMARY KEY,state TEXT);"
                "INSERT INTO jobs VALUES(7,'queued'),(8,'queued');"
            )
        gate = Barrier(4, timeout=10)

        def claim():
            with closing(sqlite3.connect(path, isolation_level=None, timeout=10)) as conn:
                gate.wait()
                return conn.execute(sql).fetchall()

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = [f.result() for f in [pool.submit(claim) for _ in range(4)]]
        with closing(sqlite3.connect(path)) as db:
            return (
                results.count([(7,)]) == 1
                and results.count([]) == 3
                and db.execute("SELECT * FROM jobs ORDER BY id").fetchall()
                == [(7, "running"), (8, "queued")]
            )


def score(rows):
    if [row["task"] for row in rows] != [name for name, _ in tasks]:
        raise ValueError("Incomplete or mismatched benchmark")
    measured = rows[1:]
    n = sum(row["metrics"]["output_tokens"] for row in measured)
    ms = sum(row["metrics"]["decode_ms"] for row in measured)

    def ok(row, test):
        return row["finish"] == "stop" and test(row["task"], row["answer"])

    return dict(
        single_claim=measured[-1]["finish"] == "stop" and concurrent_claim(measured[-1]["answer"]),
        correct=sum(ok(row, grade) for row in measured),
        strict=sum(ok(row, check) for row in measured),
        tokens=n,
        thinking_tokens=sum(row["metrics"]["thinking_tokens"] for row in measured),
        pooled_prefill=round(
            1000
            * sum(row["metrics"]["prompt_read"] for row in measured)
            / sum(row["metrics"]["prompt_ms"] for row in measured),
            2,
        ),
        pooled_decode=round(1000 * n / ms, 2),
        seconds=round(sum(row["wall"] for row in measured), 3),
    )


def compare(before, after):
    a, b = score(before), score(after)
    for left, right in zip(before, after):
        if left["settings"] != right["settings"] or any(
            x["metrics"]["reused"] for x in (left, right)
        ):
            raise ValueError("Request settings differ or prompts were reused")
    return dict(
        before=a,
        after=b,
        decode_change_pct=round(100 * (b["pooled_decode"] / a["pooled_decode"] - 1), 2),
        format_regressions=[
            x["task"]
            for x, y in zip(before, after)
            if x["finish"] == "stop"
            and check(x["task"], x["answer"])
            and not (y["finish"] == "stop" and check(y["task"], y["answer"]))
        ],
        changed=[
            x["task"] for x, y in zip(before, after) if x["answer"] != y["answer"]
        ],
        regressions=[
            x["task"]
            for x, y in zip(before, after)
            if x["finish"] == "stop"
            and grade(x["task"], x["answer"])
            and not (y["finish"] == "stop" and grade(y["task"], y["answer"]))
        ],
    )


def run(port):
    client = u.build_opener(u.ProxyHandler({}))

    def api(path, data=None):
        req = u.Request(
            f"http://127.0.0.1:{port}" + path,
            json.dumps(data).encode() if data else None,
            {"Content-Type": "application/json"},
        )
        with client.open(req, timeout=600) as response:
            return json.load(response)

    model = api("/v1/models")["data"][0]["id"]
    rows = []
    for name, prompt in tasks:
        cfg = dict(
            model=model,
            messages=[dict(role="user", content=prompt)],
            temperature=0,
            top_p=0.95,
            top_k=20,
            qwen4_native="flash" not in model.lower(),
            reasoning_effort="high",
            seed=42,
            enable_thinking=True,
            stream=False,
        )
        start = time.monotonic()
        response = api("/v1/chat/completions", cfg)
        elapsed = time.monotonic() - start
        msg = response["choices"][0]
        metrics = api("/api/wizza/telemetry?compact=1")["model_state"]["requests"][0]
        if (
            metrics["reused"]
            or metrics["prompt_total"] != response["usage"]["prompt_tokens"]
        ):
            raise ValueError("Restart an idle server for a clean comparison")
        rows.append(
            dict(
                task=name,
                answer=msg["message"]["content"],
                finish=msg["finish_reason"],
                settings=cfg,
                wall=elapsed,
                metrics=metrics,
                usage=response["usage"],
            )
        )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--read", action="store_true")
    args = parser.parse_args()
    if args.read:
        rows = json.loads(args.results.read_bytes())
    else:
        rows = run(args.port)
        with args.results.open("x", encoding="utf8") as dest:
            json.dump(rows, dest, ensure_ascii=False, indent=2)
    report = (
        compare(json.loads(args.baseline.read_bytes()), rows)
        if args.baseline
        else score(rows)
    )
    print(json.dumps(report, indent=2))
    if not report.get("after", report)["single_claim"] or report.get("regressions") or report.get("format_regressions"):
        raise SystemExit(1)
