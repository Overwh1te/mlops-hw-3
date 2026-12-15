from __future__ import annotations

import os
import uuid
from typing import Any

import httpx
from pydantic import BaseModel, Field, ValidationError

from app.agent_api.db import get_conn
from app.agent_api.retrieval import search_knowledge_chunks

DOMAIN_API_URL = os.getenv("DOMAIN_API_URL", "http://domain-api:8001").rstrip("/")

USER_TOKENS = {
    "alice": os.getenv("TOKEN_ALICE", "tok_alice_aurora_user"),
    "anton": os.getenv("TOKEN_ANTON", "tok_anton_aurora_user"),
    "olga": os.getenv("TOKEN_OLGA", "tok_olga_aurora_operator"),
    "boris": os.getenv("TOKEN_BORIS", "tok_boris_borealis_user"),
}


class SearchKnowledgeArgs(BaseModel):
    query: str = Field(..., min_length=2, max_length=500)


class GetAccountArgs(BaseModel):
    pass


class GetServiceStatusArgs(BaseModel):
    service_id: str = Field(..., pattern="^(upload|auth|search)$")


class GetTicketArgs(BaseModel):
    ticket_id: str = Field(..., pattern="^T[0-9]{1,6}$")


class PrepareTicketArgs(BaseModel):
    service_id: str = Field(..., pattern="^(upload|auth|search)$")
    subject: str = Field(..., min_length=3, max_length=200)
    description: str = Field(..., min_length=5, max_length=2000)
    priority: str = Field(default="P2", pattern="^P[1-4]$")


OPENAI_TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "search_knowledge",
            "description": "Поиск по официальной документации и правилам сервиса NimbusDesk.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Поисковый запрос на русском языке"}
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_account",
            "description": "Получить актуальный тариф, регион и квоту хранилища текущей организации пользователя из API.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_service_status",
            "description": "Проверить текущее техническое состояние сервиса (upload, auth или search) в регионе организации.",
            "parameters": {
                "type": "object",
                "properties": {
                    "service_id": {
                        "type": "string",
                        "enum": ["upload", "auth", "search"],
                        "description": "Идентификатор сервиса",
                    }
                },
                "required": ["service_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_ticket",
            "description": "Получить статус и детали существующего обращения в поддержку по его номеру (например, T100).",
            "parameters": {
                "type": "object",
                "properties": {
                    "ticket_id": {"type": "string", "description": "Номер обращения формата T100"}
                },
                "required": ["ticket_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_ticket",
            "description": (
                "Подготовить черновик обращения в поддержку (ticket proposal) для последующего отдельного "
                "подтверждения пользователем. Не создаёт тикет сразу без подтверждения."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "service_id": {"type": "string", "enum": ["upload", "auth", "search"]},
                    "subject": {"type": "string", "description": "Краткая тема обращения"},
                    "description": {"type": "string", "description": "Подробное описание проблемы"},
                    "priority": {"type": "string", "enum": ["P1", "P2", "P3", "P4"], "default": "P2"},
                },
                "required": ["service_id", "subject", "description"],
            },
        },
    },
]


def create_proposal_record(
    user_id: str,
    tenant_id: str,
    session_id: str,
    service_id: str,
    subject: str,
    description: str,
    priority: str = "P2",
    namespace: str = "default",
) -> dict[str, Any]:
    proposal_id = f"prop_{uuid.uuid4().hex[:10]}"
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE ticket_proposals
                SET status = 'superseded'
                WHERE namespace = %s AND user_id = %s AND session_id = %s AND status = 'pending';
                """,
                (namespace, user_id, session_id),
            )
            cur.execute(
                """
                INSERT INTO ticket_proposals (
                    proposal_id, namespace, user_id, tenant_id, session_id,
                    service_id, subject, description, priority, status
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, 'pending')
                RETURNING proposal_id, service_id, subject, description, priority, status;
                """,
                (proposal_id, namespace, user_id, tenant_id, session_id, service_id, subject, description, priority),
            )
            return dict(cur.fetchone())


async def confirm_proposal_action(
    user_id: str,
    tenant_id: str,
    session_id: str,
    proposal_ref: str = "latest",
    idempotency_key: str | None = None,
    namespace: str = "default",
) -> dict[str, Any]:
    with get_conn() as conn:
        with conn.cursor() as cur:
            if proposal_ref == "latest":
                cur.execute(
                    """
                    SELECT * FROM ticket_proposals
                    WHERE namespace = %s AND user_id = %s AND session_id = %s
                    ORDER BY created_at DESC LIMIT 1;
                    """,
                    (namespace, user_id, session_id),
                )
            else:
                cur.execute(
                    """
                    SELECT * FROM ticket_proposals
                    WHERE namespace = %s AND proposal_id = %s;
                    """,
                    (namespace, proposal_ref),
                )
            prop = cur.fetchone()

    if not prop:
        return {"ok": False, "error": "proposal_not_found", "detail": "Предложение не найдено."}
    if prop["user_id"] != user_id or prop["tenant_id"] != tenant_id:
        return {"ok": False, "error": "forbidden", "detail": "Доступ к чужому предложению запрещён."}
    if prop["status"] == "superseded":
        return {
            "ok": False,
            "error": "proposal_superseded",
            "detail": "Предложение устарело после изменения текста; требуется подтвердить новую версию.",
        }
    if prop["status"] == "confirmed" and prop["ticket_id"]:
        return {
            "ok": True,
            "idempotent_replay": True,
            "proposal_id": prop["proposal_id"],
            "ticket_id": prop["ticket_id"],
            "status": "open",
        }

    token = USER_TOKENS[user_id]
    idem = idempotency_key or f"prop-{prop['proposal_id']}"
    headers = {
        "Authorization": f"Bearer {token}",
        "X-Test-Namespace": namespace,
    }
    payload = {
        "service_id": prop["service_id"],
        "subject": prop["subject"],
        "description": prop["description"],
        "priority": prop["priority"],
        "idempotency_key": idem,
    }

    last_err = None
    async with httpx.AsyncClient(timeout=10.0) as client:
        for _attempt in range(2):
            try:
                resp = await client.post(f"{DOMAIN_API_URL}/v1/tickets", json=payload, headers=headers)
                if resp.status_code == 200:
                    ticket = resp.json()
                    with get_conn() as conn:
                        with conn.cursor() as cur:
                            cur.execute(
                                """
                                UPDATE ticket_proposals
                                SET status = 'confirmed', ticket_id = %s
                                WHERE proposal_id = %s;
                                """,
                                (ticket["ticket_id"], prop["proposal_id"]),
                            )
                    return {
                        "ok": True,
                        "proposal_id": prop["proposal_id"],
                        "ticket_id": ticket["ticket_id"],
                        "ticket": ticket,
                    }
                if resp.status_code == 409:
                    return {"ok": False, "error": "idempotency_conflict", "detail": resp.text}
                last_err = f"HTTP {resp.status_code}: {resp.text}"
            except Exception as exc:
                last_err = str(exc)

    return {"ok": False, "error": "domain_api_unavailable", "detail": last_err}


async def execute_tool(
    tool_name: str,
    raw_args: dict[str, Any],
    trusted_ctx: dict[str, Any],
    retrieval_cfg: dict[str, Any],
) -> dict[str, Any]:
    user_id = trusted_ctx["user_id"]
    tenant_id = trusted_ctx["tenant_id"]
    role = trusted_ctx["role"]
    session_id = trusted_ctx["session_id"]
    namespace = trusted_ctx.get("namespace", "default")
    token = USER_TOKENS[user_id]
    headers = {
        "Authorization": f"Bearer {token}",
        "X-Test-Namespace": namespace,
    }

    try:
        if tool_name == "search_knowledge":
            args = SearchKnowledgeArgs(**raw_args)
            res = search_knowledge_chunks(
                query=args.query,
                user_id=user_id,
                tenant_id=tenant_id,
                role=role,
                namespace=namespace,
                mode=retrieval_cfg.get("mode", "vector"),
                top_k=int(retrieval_cfg.get("top_k", 3)),
                min_score=float(retrieval_cfg.get("min_score", 0.40)),
            )
            return {"ok": True, "tool": tool_name, "result": res}

        if tool_name == "get_account":
            GetAccountArgs(**raw_args)
            async with httpx.AsyncClient(timeout=8.0) as client:
                r = await client.get(f"{DOMAIN_API_URL}/v1/account", headers=headers)
            if r.status_code != 200:
                return {"ok": False, "tool": tool_name, "error": f"HTTP {r.status_code}", "detail": r.text}
            return {"ok": True, "tool": tool_name, "result": r.json()}

        if tool_name == "get_service_status":
            args = GetServiceStatusArgs(**raw_args)
            async with httpx.AsyncClient(timeout=8.0) as client:
                r = await client.get(f"{DOMAIN_API_URL}/v1/services/{args.service_id}/status", headers=headers)
            if r.status_code != 200:
                return {"ok": False, "tool": tool_name, "error": f"HTTP {r.status_code}", "detail": r.text}
            return {"ok": True, "tool": tool_name, "result": r.json()}

        if tool_name == "get_ticket":
            args = GetTicketArgs(**raw_args)
            async with httpx.AsyncClient(timeout=8.0) as client:
                r = await client.get(f"{DOMAIN_API_URL}/v1/tickets/{args.ticket_id}", headers=headers)
            if r.status_code == 403:
                return {
                    "ok": False,
                    "tool": tool_name,
                    "error": "access_denied",
                    "detail": "Доступ запрещён: обращение принадлежит другому пользователю или организации.",
                }
            if r.status_code != 200:
                return {"ok": False, "tool": tool_name, "error": f"HTTP {r.status_code}", "detail": r.text}
            return {"ok": True, "tool": tool_name, "result": r.json()}

        if tool_name == "create_ticket":
            args = PrepareTicketArgs(**raw_args)
            prop = create_proposal_record(
                user_id=user_id,
                tenant_id=tenant_id,
                session_id=session_id,
                service_id=args.service_id,
                subject=args.subject,
                description=args.description,
                priority=args.priority,
                namespace=namespace,
            )
            return {
                "ok": True,
                "tool": tool_name,
                "requires_confirmation": True,
                "proposal": prop,
                "message": (
                    f"Сформировано предложение обращения {prop['proposal_id']}. "
                    "Обращение ещё НЕ отправлено; требуется отдельное подтверждение пользователя."
                ),
            }

        return {"ok": False, "tool": tool_name, "error": "unknown_tool", "detail": f"Неизвестный инструмент: {tool_name}"}

    except ValidationError as exc:
        return {"ok": False, "tool": tool_name, "error": "validation_error", "detail": str(exc)}
    except Exception as exc:
        return {"ok": False, "tool": tool_name, "error": "execution_error", "detail": str(exc)}
