from __future__ import annotations

import asyncio
import hashlib
import json
import os
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.agent_api.agent import load_agent_config, run_agent_stream
from app.agent_api.db import get_conn, init_db
from app.agent_api.memory import (
    delete_memory,
    rebuild_memory_index,
    save_memory,
    set_stale_vector_mode,
)
from app.agent_api.tools import confirm_proposal_action

DOMAIN_API_URL = os.getenv("DOMAIN_API_URL", "http://domain-api:8001").rstrip("/")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://vllm:8000/v1").rstrip("/")

IDENTITIES = {
    os.getenv("TOKEN_ALICE", "tok_alice_aurora_user"): {"user_id": "alice", "tenant_id": "aurora", "role": "user"},
    os.getenv("TOKEN_ANTON", "tok_anton_aurora_user"): {"user_id": "anton", "tenant_id": "aurora", "role": "user"},
    os.getenv("TOKEN_OLGA", "tok_olga_aurora_operator"): {"user_id": "olga", "tenant_id": "aurora", "role": "operator"},
    os.getenv("TOKEN_BORIS", "tok_boris_borealis_user"): {"user_id": "boris", "tenant_id": "borealis", "role": "user"},
}

# Политика параллельных запросов одного диалога: явный конфликт 409 при занятом диалоге
_active_sessions: set[str] = set()
_sessions_lock = asyncio.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(title="NimbusDesk Support Agent API", lifespan=lifespan)


def auth_user(
    authorization: str | None = Header(default=None),
    x_test_namespace: str = Header(default="default"),
) -> dict[str, Any]:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing Bearer token")
    token = authorization[7:].strip()
    ident = IDENTITIES.get(token)
    if not ident:
        raise HTTPException(status_code=401, detail="Invalid token")
    return {**ident, "namespace": x_test_namespace}


class ChatRequest(BaseModel):
    session_id: str = "default"
    text: str
    config_name: str | None = None
    idempotency_key: str | None = None


class MemoryUpsertRequest(BaseModel):
    memory_key: str
    value: str


class ConfirmProposalRequest(BaseModel):
    session_id: str = "default"
    proposal_id: str = "latest"
    idempotency_key: str | None = None


class NamespaceResetRequest(BaseModel):
    namespace: str
    stale_vector_memory: bool = False


@app.get("/health")
async def health() -> dict[str, Any]:
    cfg = load_agent_config()
    pg_ok = False
    domain_ok = False
    llm_ok = False

    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1;")
        pg_ok = True
    except Exception:
        pass

    async with httpx.AsyncClient(timeout=3.0) as client:
        try:
            r = await client.get(f"{DOMAIN_API_URL}/health")
            domain_ok = r.status_code == 200
        except Exception:
            pass
        try:
            r = await client.get(f"{LLM_BASE_URL}/models")
            llm_ok = r.status_code == 200
        except Exception:
            pass

    return {
        "status": "ok" if (pg_ok and domain_ok) else "degraded",
        "config_version": cfg["config_version"],
        "dependencies": {
            "postgres_pgvector": pg_ok,
            "domain_api": domain_ok,
            "llm_provider": llm_ok,
        },
    }


@app.post("/v1/chat/stream")
async def chat_stream(
    req: ChatRequest,
    ident: dict[str, Any] = Depends(auth_user),
):
    ns = ident["namespace"]
    user_id = ident["user_id"]
    sess_key = f"{ns}:{user_id}:{req.session_id}"

    # Проверка idempotency_key для пользовательского запроса
    if req.idempotency_key:
        req_hash = hashlib.sha256(f"{req.session_id}:{req.text}".encode("utf-8")).hexdigest()
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT request_hash, response_json FROM request_idempotency
                    WHERE namespace = %s AND user_id = %s AND idempotency_key = %s;
                    """,
                    (ns, user_id, req.idempotency_key),
                )
                prev = cur.fetchone()
                if prev:
                    if prev["request_hash"] != req_hash:
                        raise HTTPException(status_code=409, detail="idempotency_key reused with different payload")

                    async def replay_sse():
                        yield f"event: done\ndata: {json.dumps(prev['response_json'], ensure_ascii=False)}\n\n"

                    return StreamingResponse(replay_sse(), media_type="text/event-stream")

    async with _sessions_lock:
        if sess_key in _active_sessions:
            raise HTTPException(
                status_code=409,
                detail="Session is busy: concurrent request for the same conversation rejected",
            )
        _active_sessions.add(sess_key)

    trusted_ctx = {**ident, "session_id": req.session_id}

    async def event_wrapper():
        try:
            async for chunk in run_agent_stream(req.text, trusted_ctx, config_name=req.config_name):
                yield chunk
        finally:
            async with _sessions_lock:
                _active_sessions.discard(sess_key)

    return StreamingResponse(
        event_wrapper(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/v1/memory")
def upsert_user_memory(
    req: MemoryUpsertRequest,
    ident: dict[str, Any] = Depends(auth_user),
) -> dict[str, Any]:
    rec = save_memory(ident["user_id"], req.memory_key, req.value, namespace=ident["namespace"])
    return {"ok": True, "memory": rec}


@app.delete("/v1/memory/{memory_key}")
def remove_user_memory(
    memory_key: str,
    ident: dict[str, Any] = Depends(auth_user),
) -> dict[str, Any]:
    res = delete_memory(ident["user_id"], memory_key, namespace=ident["namespace"])
    return {"ok": True, **res}


@app.post("/v1/memory/rebuild")
def rebuild_user_memory(ident: dict[str, Any] = Depends(auth_user)) -> dict[str, Any]:
    cnt = rebuild_memory_index(namespace=ident["namespace"])
    return {"ok": True, "reindexed_active_records": cnt}


@app.post("/v1/proposals/confirm")
async def confirm_ticket_proposal(
    req: ConfirmProposalRequest,
    ident: dict[str, Any] = Depends(auth_user),
) -> dict[str, Any]:
    return await confirm_proposal_action(
        user_id=ident["user_id"],
        tenant_id=ident["tenant_id"],
        session_id=req.session_id,
        proposal_ref=req.proposal_id,
        idempotency_key=req.idempotency_key,
        namespace=ident["namespace"],
    )


@app.get("/v1/traces/{request_id}")
def get_trace(request_id: str, ident: dict[str, Any] = Depends(auth_user)) -> dict[str, Any]:
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT * FROM request_traces WHERE request_id = %s AND namespace = %s;",
                (request_id, ident["namespace"]),
            )
            row = cur.fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Trace not found")
    return dict(row)


@app.post("/admin/test/prepare_namespace")
async def prepare_test_namespace(req: NamespaceResetRequest) -> dict[str, Any]:
    """Сброс изолированного пространства для независимого прогона сценария."""
    ns = req.namespace
    with get_conn() as conn:
        with conn.cursor() as cur:
            for tbl in (
                "knowledge_chunks",
                "conversations",
                "messages",
                "user_memories",
                "ticket_proposals",
                "request_traces",
                "request_idempotency",
            ):
                cur.execute(f"DELETE FROM {tbl} WHERE namespace = %s;", (ns,))
            # Копируем актуальную базу знаний из default namespace без повторного пересчёта эмбеддингов
            cur.execute(
                """
                INSERT INTO knowledge_chunks (
                    namespace, document_id, version, chunk_id, title,
                    chunk_text, full_text, scope, tenant_id, status,
                    index_version, has_injection, embedding
                )
                SELECT
                    %s, document_id, version, chunk_id, title,
                    chunk_text, full_text, scope, tenant_id, status,
                    index_version, has_injection, embedding
                FROM knowledge_chunks
                WHERE namespace = 'default';
                """,
                (ns,),
            )
    set_stale_vector_mode(ns, req.stale_vector_memory)
    async with httpx.AsyncClient(timeout=5.0) as client:
        await client.post(f"{DOMAIN_API_URL}/admin/reset", headers={"X-Test-Namespace": ns})
    return {"status": "prepared", "namespace": ns, "stale_vector_memory": req.stale_vector_memory}
