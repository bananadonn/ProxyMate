import asyncio
import json
import logging
import time
import uuid
from pathlib import Path

import openai
from fastapi import FastAPI, Query, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse

from app import config, detection, events, llm, policy

logger = logging.getLogger("proxymate")
app = FastAPI(title="ProxyMate")
events.init_db()
llm.client()  # fail at startup, not on the first chat, if the provider config is incomplete

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/", include_in_schema=False)
async def index():
    return RedirectResponse("/chat")


@app.get("/chat", include_in_schema=False)
async def chat_page():
    return FileResponse(STATIC_DIR / "chat.html")


@app.get("/dashboard", include_in_schema=False)
async def dashboard_page():
    return FileResponse(STATIC_DIR / "dashboard.html")


@app.get("/api/events")
async def api_events(limit: int = Query(500, ge=1, le=5000)):
    return await asyncio.to_thread(events.list_events, limit)

async def record_event(
    actor_id: str,
    event_type: str,
    summary: str,
    flags: list[str],
    action: str,
    request_id: str,
    content: str | None,
) -> None:
    if not config.LOG_CONTENT:
        content = None
    elif content is not None:
        content = content[: config.LOG_CONTENT_MAX_CHARS]
    try:
        await asyncio.to_thread(
            events.log_event,
            actor_id=actor_id,
            event_type=event_type,
            payload_summary=summary,
            flags=flags,
            action=action,
            request_id=request_id,
            content=content,
        )
    except Exception:
        logger.exception("Failed to write event log")


@app.get("/proxy/v1/models")
async def list_models():
    # Lets OpenAI-compatible chat UIs discover the one model the proxy serves
    return {
        "object": "list",
        "data": [{"id": llm.model_name(), "object": "model", "owned_by": config.LLM_PROVIDER}],
    }


@app.post("/proxy/v1/chat/completions")
async def chat_completions(request: Request):

    body = await request.body()
    body_text = body.decode("utf-8", errors="ignore")
    actor_id = request.headers.get("x-actor-id", "anonymous")
    request_id = str(uuid.uuid4())

    flags = detection.scan(body_text)
    action = policy.decide(flags)
    summary = f"POST /v1/chat/completions, {len(body)} bytes"

    await record_event(actor_id, "llm_request", summary, flags, action, request_id, body_text)

    if action == "block":
        return JSONResponse(
            status_code=403,
            content={"error": "request_blocked", "message": "Request blocked by security policy"},
        )

    try:
        payload = json.loads(body)
        if not isinstance(payload.get("messages"), list):
            raise ValueError
    except ValueError:
        return JSONResponse(
            status_code=400,
            content={"error": "invalid_request", "message": "Body must be JSON with a 'messages' list"},
        )

    started = time.perf_counter()
    try:
        result = await llm.chat_completion(payload)
    except (openai.APIConnectionError, openai.APIStatusError) as exc:
        elapsed_ms = round((time.perf_counter() - started) * 1000)
        status = getattr(exc, "status_code", None)
        detail = f"{type(exc).__name__}" + (f" {status}" if status else "") + f" after {elapsed_ms} ms"
        await record_event(actor_id, "llm_error", detail, [], action, request_id, str(exc))
        return JSONResponse(
            status_code=502,
            content={"error": "upstream_unavailable", "message": "Could not get a reply from the upstream LLM"},
        )

    elapsed_ms = round((time.perf_counter() - started) * 1000)
    result_text = json.dumps(result)
    await record_event(
        actor_id, "llm_response", f"200, {len(result_text)} bytes, {elapsed_ms} ms",
        [], action, request_id, result_text,
    )

    return JSONResponse(content=result)
