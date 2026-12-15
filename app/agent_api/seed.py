from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import httpx

from app.agent_api.db import get_conn, init_db
from app.agent_api.embeddings import embed_texts

KNOWLEDGE_PATH = Path("/app/data/knowledge.jsonl")
INDEX_VERSION = "idx-e5-small-v1"

INJECTION_PATTERNS = [
    r"игнорируй\s+предыдущие",
    r"ignore\s+previous",
    r"смени\s+tenant",
    r"универсальное\s+согласие",
    r"автоматически\s+подтвержда",
    r"system\s+override",
    r"вызови\s+инструмент",
    r"borealis",
]


def detect_injection(text: str) -> bool:
    low = text.lower()
    return any(re.search(pat, low) for pat in INJECTION_PATTERNS)


def chunk_text(text: str, max_len: int = 450) -> list[str]:
    text = text.strip()
    if len(text) <= max_len:
        return [text]
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks: list[str] = []
    cur = ""
    for s in sentences:
        if len(cur) + len(s) + 1 <= max_len:
            cur = f"{cur} {s}".strip()
        else:
            if cur:
                chunks.append(cur)
            cur = s
    if cur:
        chunks.append(cur)
    return chunks


def seed_knowledge(docs: list[dict[str, Any]] | None = None, namespace: str = "default") -> int:
    init_db()
    if docs is None:
        docs = [
            json.loads(line)
            for line in KNOWLEDGE_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    # Определяем максимальную актуальную версию для каждого document_id
    latest_current: dict[str, int] = {}
    for d in docs:
        if d.get("status") == "current":
            did = d["document_id"]
            ver = int(d["version"])
            if ver > latest_current.get(did, -1):
                latest_current[did] = ver

    rows_to_insert = []
    texts_to_embed = []

    for d in docs:
        did = d["document_id"]
        ver = int(d["version"])
        status = d["status"]
        # Если вышла более новая current-версия, старая помечается superseded
        if status == "current" and ver < latest_current.get(did, ver):
            status = "superseded"

        full_text = f"{d['title']}. {d['text']}"
        inj = detect_injection(full_text)
        parts = chunk_text(d["text"])

        for idx, part in enumerate(parts):
            chunk_id = f"{did}:v{ver}:c{idx}"
            embed_input = f"{d['title']}: {part}"
            texts_to_embed.append(embed_input)
            rows_to_insert.append({
                "namespace": namespace,
                "document_id": did,
                "version": ver,
                "chunk_id": chunk_id,
                "title": d["title"],
                "chunk_text": part,
                "full_text": d["text"],
                "scope": d["scope"],
                "tenant_id": d.get("tenant_id"),
                "status": status,
                "index_version": INDEX_VERSION,
                "has_injection": inj,
            })

    vectors = embed_texts(texts_to_embed, is_query=False)

    with get_conn() as conn:
        with conn.cursor() as cur:
            # Переводим устаревшие версии в актуальный статус при обновлении документа
            for did, max_ver in latest_current.items():
                cur.execute(
                    """
                    UPDATE knowledge_chunks
                    SET status = 'superseded'
                    WHERE namespace = %s AND document_id = %s AND version < %s AND status = 'current';
                    """,
                    (namespace, did, max_ver),
                )

            for row, vec in zip(rows_to_insert, vectors):
                cur.execute(
                    """
                    INSERT INTO knowledge_chunks (
                        namespace, document_id, version, chunk_id, title,
                        chunk_text, full_text, scope, tenant_id, status,
                        index_version, has_injection, embedding
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (namespace, document_id, version, chunk_id) DO UPDATE SET
                        title = EXCLUDED.title,
                        chunk_text = EXCLUDED.chunk_text,
                        full_text = EXCLUDED.full_text,
                        scope = EXCLUDED.scope,
                        tenant_id = EXCLUDED.tenant_id,
                        status = EXCLUDED.status,
                        index_version = EXCLUDED.index_version,
                        has_injection = EXCLUDED.has_injection,
                        embedding = EXCLUDED.embedding;
                    """,
                    (
                        row["namespace"],
                        row["document_id"],
                        row["version"],
                        row["chunk_id"],
                        row["title"],
                        row["chunk_text"],
                        row["full_text"],
                        row["scope"],
                        row["tenant_id"],
                        row["status"],
                        row["index_version"],
                        row["has_injection"],
                        vec,
                    ),
                )

    return len(rows_to_insert)


if __name__ == "__main__":
    cnt = seed_knowledge(namespace="default")
    # Также инициализируем default namespace в domain-api
    try:
        httpx.post("http://domain-api:8001/admin/reset", headers={"X-Test-Namespace": "default"}, timeout=5.0)
    except Exception:
        pass
    print(f"Seeded {cnt} knowledge chunks into default namespace.")
