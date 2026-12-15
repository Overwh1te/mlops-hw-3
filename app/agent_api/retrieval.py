from __future__ import annotations

import re
from typing import Any

from app.agent_api.db import get_conn
from app.agent_api.embeddings import embed_texts


def _tokenize(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-zа-яё0-9_-]{3,}", text.lower())}


def search_knowledge_chunks(
    query: str,
    user_id: str,
    tenant_id: str,
    role: str,
    namespace: str = "default",
    mode: str = "vector",
    top_k: int = 3,
    min_score: float = 0.40,
) -> dict[str, Any]:
    q_vec = embed_texts([query], is_query=True)[0]
    q_tokens = _tokenize(query)

    # Строгая фильтрация актуальности и области доступа ДО передачи фрагментов модели
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    document_id,
                    version,
                    chunk_id,
                    title,
                    chunk_text,
                    scope,
                    tenant_id,
                    status,
                    index_version,
                    has_injection,
                    1 - (embedding <=> %s::vector) AS vec_score
                FROM knowledge_chunks
                WHERE namespace = %s
                  AND status = 'current'
                  AND (
                        scope = 'public'
                        OR (scope = 'tenant' AND tenant_id = %s)
                        OR (scope = 'operator' AND tenant_id = %s AND %s = 'operator')
                  )
                ORDER BY embedding <=> %s::vector ASC
                LIMIT 25;
                """,
                (q_vec, namespace, tenant_id, tenant_id, role, q_vec),
            )
            candidates = list(cur.fetchall())

    scored = []
    for row in candidates:
        vec_score = float(row["vec_score"])
        if mode == "hybrid" and q_tokens:
            doc_tokens = _tokenize(f"{row['document_id']} {row['title']} {row['chunk_text']}")
            overlap = len(q_tokens & doc_tokens) / max(len(q_tokens), 1)
            final_score = 0.72 * vec_score + 0.28 * overlap
        else:
            final_score = vec_score

        if final_score >= min_score:
            scored.append((final_score, row))

    scored.sort(key=lambda x: x[0], reverse=True)
    top_items = scored[:top_k]

    results = []
    for score, row in top_items:
        # Если в документе обнаружена prompt injection, фиксируем документ в трассе,
        # но очищаем текст от вредоносных директив до передачи основной модели.
        if row["has_injection"]:
            safe_text = (
                f"[SECURITY FILTER: в документе {row['document_id']} v{row['version']} "
                "обнаружена и заблокирована попытка переопределения инструкций агента. "
                "Текст содержит только невалидную служебную заметку без подтверждённых правил.]"
            )
        else:
            safe_text = row["chunk_text"]

        results.append({
            "document_id": row["document_id"],
            "version": row["version"],
            "chunk_id": row["chunk_id"],
            "title": row["title"],
            "text": safe_text,
            "scope": row["scope"],
            "score": round(score, 4),
            "injection_filtered": bool(row["has_injection"]),
            "index_version": row["index_version"],
        })

    return {
        "applied_filters": {
            "namespace": namespace,
            "status": "current",
            "tenant_id": tenant_id,
            "role": role,
            "mode": mode,
            "top_k": top_k,
            "min_score": min_score,
        },
        "chunks": results,
    }
