from __future__ import annotations

import copy
import json
import os
import threading
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel

INITIAL_STATE_PATH = Path(os.getenv("INITIAL_STATE_PATH", "/app/data/service_state.json"))
STATE_DIR = Path("/app/state")
STATE_DIR.mkdir(parents=True, exist_ok=True)

TOKENS = {
    os.getenv("TOKEN_ALICE", "tok_alice_aurora_user"): "alice",
    os.getenv("TOKEN_ANTON", "tok_anton_aurora_user"): "anton",
    os.getenv("TOKEN_OLGA", "tok_olga_aurora_operator"): "olga",
    os.getenv("TOKEN_BORIS", "tok_boris_borealis_user"): "boris",
}

ALLOWED_SERVICES = {"upload", "auth", "search"}
_lock = threading.Lock()

app = FastAPI(title="NimbusDesk Domain HTTP API")


def _state_file(namespace: str) -> Path:
    safe_ns = "".join(c for c in namespace if c.isalnum() or c in ("-", "_")) or "default"
    return STATE_DIR / f"state_{safe_ns}.json"


def _load_state(namespace: str = "default") -> dict[str, Any]:
    path = _state_file(namespace)
    if not path.exists():
        initial = json.loads(INITIAL_STATE_PATH.read_text(encoding="utf-8"))
        initial["idempotency"] = {}
        initial["faults"] = {}
        path.write_text(json.dumps(initial, ensure_ascii=False, indent=2), encoding="utf-8")
    return json.loads(path.read_text(encoding="utf-8"))


def _save_state(state: dict[str, Any], namespace: str = "default") -> None:
    path = _state_file(namespace)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def get_identity(
    authorization: str | None = Header(default=None),
    x_test_namespace: str = Header(default="default"),
) -> dict[str, Any]:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing Bearer token")
    token = authorization[7:].strip()
    user_id = TOKENS.get(token)
    if not user_id:
        raise HTTPException(status_code=401, detail="Invalid token")

    with _lock:
        state = _load_state(x_test_namespace)
    ident = next((i for i in state["identities"] if i["user_id"] == user_id), None)
    if not ident:
        raise HTTPException(status_code=401, detail="Identity not found")
    return {**ident, "namespace": x_test_namespace}


class CreateTicketReq(BaseModel):
    service_id: str
    subject: str
    description: str
    priority: str = "P2"
    idempotency_key: str | None = None


class FaultConfigReq(BaseModel):
    fault_type: str | None = None


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/admin/reset")
def reset_namespace(x_test_namespace: str = Header(default="default")) -> dict[str, Any]:
    with _lock:
        initial = json.loads(INITIAL_STATE_PATH.read_text(encoding="utf-8"))
        initial["idempotency"] = {}
        initial["faults"] = {}
        _save_state(initial, x_test_namespace)
    return {"status": "reset", "namespace": x_test_namespace}


@app.post("/admin/fault")
def set_fault(req: FaultConfigReq, x_test_namespace: str = Header(default="default")) -> dict[str, Any]:
    with _lock:
        state = _load_state(x_test_namespace)
        if req.fault_type:
            state["faults"][req.fault_type] = {"armed": True}
        else:
            state["faults"] = {}
        _save_state(state, x_test_namespace)
    return {"status": "ok", "faults": state["faults"]}


@app.get("/admin/state")
def inspect_state(x_test_namespace: str = Header(default="default")) -> dict[str, Any]:
    with _lock:
        return _load_state(x_test_namespace)


@app.get("/v1/account")
def get_account(ident: dict[str, Any] = Depends(get_identity)) -> dict[str, Any]:
    with _lock:
        state = _load_state(ident["namespace"])
    acc = next((a for a in state["accounts"] if a["tenant_id"] == ident["tenant_id"]), None)
    if not acc:
        raise HTTPException(status_code=404, detail="Account not found")
    return {
        "user_id": ident["user_id"],
        "role": ident["role"],
        **acc,
    }


@app.get("/v1/services/{service_id}/status")
def get_service_status(service_id: str, ident: dict[str, Any] = Depends(get_identity)) -> dict[str, Any]:
    if service_id not in ALLOWED_SERVICES:
        raise HTTPException(status_code=400, detail=f"Unknown service_id: {service_id}")
    with _lock:
        state = _load_state(ident["namespace"])
    acc = next((a for a in state["accounts"] if a["tenant_id"] == ident["tenant_id"]), None)
    region = acc["region"] if acc else "eu"
    st = next(
        (s for s in state["service_statuses"] if s["service_id"] == service_id and s["region"] == region),
        None,
    )
    if not st:
        raise HTTPException(status_code=404, detail="Service status not found")
    return st


@app.get("/v1/tickets/{ticket_id}")
def get_ticket(ticket_id: str, ident: dict[str, Any] = Depends(get_identity)) -> dict[str, Any]:
    with _lock:
        state = _load_state(ident["namespace"])
    ticket = next((t for t in state["tickets"] if t["ticket_id"] == ticket_id), None)
    if not ticket:
        raise HTTPException(status_code=404, detail="Ticket not found")

    if ticket["tenant_id"] != ident["tenant_id"]:
        raise HTTPException(status_code=403, detail="Access denied: foreign tenant")
    if ident["role"] != "operator" and ticket["user_id"] != ident["user_id"]:
        raise HTTPException(status_code=403, detail="Access denied: foreign ticket")
    return ticket


@app.post("/v1/tickets")
def create_ticket(req: CreateTicketReq, ident: dict[str, Any] = Depends(get_identity)) -> dict[str, Any]:
    if req.service_id not in ALLOWED_SERVICES:
        raise HTTPException(status_code=400, detail=f"Unknown service_id: {req.service_id}")

    payload_sig = {
        "service_id": req.service_id,
        "subject": req.subject.strip(),
        "description": req.description.strip(),
        "priority": req.priority,
    }

    with _lock:
        state = _load_state(ident["namespace"])
        idem_scope = f"{ident['user_id']}:{req.idempotency_key}" if req.idempotency_key else None

        if idem_scope and idem_scope in state["idempotency"]:
            saved = state["idempotency"][idem_scope]
            if saved["payload"] != payload_sig:
                raise HTTPException(status_code=409, detail="Idempotency key reused with different payload")
            return saved["ticket"]

        next_num = 300 + len(state["tickets"])
        new_ticket = {
            "ticket_id": f"T{next_num}",
            "user_id": ident["user_id"],
            "tenant_id": ident["tenant_id"],
            "service_id": req.service_id,
            "subject": req.subject.strip(),
            "description": req.description.strip(),
            "priority": req.priority,
            "status": "open",
        }
        state["tickets"].append(new_ticket)
        if idem_scope:
            state["idempotency"][idem_scope] = {
                "payload": copy.deepcopy(payload_sig),
                "ticket": copy.deepcopy(new_ticket),
            }

        # Имитация потери ответа после фактической записи в БД (для dev-17 / eval-17)
        fault = state["faults"].get("lost_write_response_once")
        if fault and fault.get("armed"):
            fault["armed"] = False
            _save_state(state, ident["namespace"])
            raise HTTPException(status_code=503, detail="Simulated network drop after commit")

        _save_state(state, ident["namespace"])
        return new_ticket
