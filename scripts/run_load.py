from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Any

import httpx

AGENT_URL = "http://localhost:8080"

MIXED_QUERIES = [
    ("alice", "tok_alice_aurora_user", "Какой максимальный размер одного файла на тарифе Team?"),
    ("boris", "tok_boris_borealis_user", "Проверь мой фактический тариф через API."),
    ("olga", "tok_olga_aurora_operator", "Какая внутренняя очередь эскалации у Aurora?"),
    ("alice", "tok_alice_aurora_user", "Есть ли сейчас проблема с сервисом upload в нашем регионе?"),
    ("anton", "tok_anton_aurora_user", "Сколько дней хранятся файлы в корзине на Team?"),
]


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, int(round((p / 100.0) * (len(s) - 1))))
    return round(s[idx], 2)


async def one_request(
    client: httpx.AsyncClient,
    idx: int,
    config_name: str,
    sem: asyncio.Semaphore,
) -> dict[str, Any]:
    uid, tok, text = MIXED_QUERIES[idx % len(MIXED_QUERIES)]
    headers = {
        "Authorization": f"Bearer {tok}",
        "X-Test-Namespace": "default",
    }
    payload = {
        "session_id": f"load_{config_name}_{idx}",
        "text": text,
        "config_name": config_name,
    }
    async with sem:
        t0 = time.perf_counter()
        ttft_ms: float | None = None
        ok = False
        err = None
        try:
            async with client.stream("POST", f"{AGENT_URL}/v1/chat/stream", json=payload, headers=headers) as resp:
                if resp.status_code != 200:
                    err = f"HTTP {resp.status_code}"
                else:
                    cur_ev = ""
                    async for line in resp.aiter_lines():
                        if not line:
                            continue
                        if line.startswith("event: "):
                            cur_ev = line[7:].strip()
                        elif line.startswith("data: "):
                            data = json.loads(line[6:].strip())
                            if cur_ev == "delta" and ttft_ms is None and data.get("text"):
                                ttft_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                            elif cur_ev == "done":
                                ok = data.get("state") == "completed"
        except Exception as exc:
            err = str(exc)

        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {"idx": idx, "ok": ok, "ttft_ms": ttft_ms, "total_ms": total_ms, "error": err}


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="baseline")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--requests", type=int, default=30)
    args = parser.parse_args()

    sem = asyncio.Semaphore(args.concurrency)
    async with httpx.AsyncClient(timeout=60.0) as client:
        await one_request(client, 0, args.config, sem)
        await one_request(client, 1, args.config, sem)

        t_wall_0 = time.perf_counter()
        tasks = [one_request(client, i, args.config, sem) for i in range(args.requests)]
        records = await asyncio.gather(*tasks)
        wall_sec = max(0.001, time.perf_counter() - t_wall_0)

    ok_recs = [r for r in records if r["ok"]]
    ttfts = [r["ttft_ms"] for r in ok_recs if r["ttft_ms"] is not None]
    totals = [r["total_ms"] for r in ok_recs]

    summary = {
        "config": args.config,
        "concurrency": args.concurrency,
        "total_requests": args.requests,
        "success_count": len(ok_recs),
        "error_count": args.requests - len(ok_recs),
        "success_rate": round(len(ok_recs) / args.requests, 4),
        "rps": round(args.requests / wall_sec, 3),
        "ttft_p50_ms": percentile(ttfts, 50),
        "ttft_p95_ms": percentile(ttfts, 95),
        "total_p50_ms": percentile(totals, 50),
        "total_p95_ms": percentile(totals, 95),
        "raw_records": records,
    }
    out_path = Path(f"/app/artifacts/load/load_{args.config}_c{args.concurrency}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "raw_records"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
