import asyncio
import hmac
import json
import logging
import time
import uuid
from pathlib import Path

import openai
from fastapi import FastAPI, Query, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse

from app import config, detection, events, leakage, llm, ml_detection, policy

logger = logging.getLogger("proxymate")
app = FastAPI(title="ProxyMate")
events.init_db()
llm.client()  # fail at startup, not on the first chat, if the provider config is incomplete
ml_detection.load_model()  # load once at startup so the first request doesn't wait for it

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
    risk_score: float | None = None,
) -> None:
    if not config.LOG_CONTENT:
        content = None
    elif content is not None:
        # Never store the secrets we just detected: the log would become the leak
        content = leakage.redact(content)[: config.LOG_CONTENT_MAX_CHARS]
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
            risk_score=risk_score,
        )
    except Exception:
        logger.exception("Failed to write event log")


def authenticate(request: Request) -> str | None:
    """Name of the calling app for a valid proxy key (Authorization: Bearer or api-key header), else None."""
    if not config.PROXY_API_KEYS:
        return "unauthenticated"
    auth = request.headers.get("authorization", "")
    presented = auth[7:].strip() if auth.lower().startswith("bearer ") else request.headers.get("api-key", "")
    for key, name in config.PROXY_API_KEYS.items():
        if presented and hmac.compare_digest(presented.encode(), key.encode()):
            return name
    return None


UNAUTHORIZED = JSONResponse(
    status_code=401,
    content={"error": {"message": "Missing or invalid ProxyMate API key", "type": "invalid_request_error",
                       "code": "invalid_api_key"}},
)


@app.get("/proxy/v1/models")
async def list_models(request: Request):
    if authenticate(request) is None:
        return UNAUTHORIZED
    # Lets OpenAI-compatible chat UIs discover the one model the proxy serves
    return {
        "object": "list",
        "data": [{"id": llm.model_name(), "object": "model", "owned_by": config.LLM_PROVIDER}],
    }


@app.post("/proxy/v1/chat/completions")
async def chat_completions(request: Request):

    app_name = authenticate(request)
    if app_name is None:
        return UNAUTHORIZED

    body = await request.body()
    body_text = body.decode("utf-8", errors="ignore")
    # Logged as "<app>/<end user>": the key says which app, x-actor-id (optional) which of its users
    end_user = request.headers.get("x-actor-id")
    actor_id = f"{app_name}/{end_user}" if end_user else app_name
    request_id = str(uuid.uuid4())

    # Attacks: the ML model scores what came from outside (the user's message, tool results)
    untrusted = detection.untrusted_text(body_text)
    scores = await asyncio.to_thread(ml_detection.score, untrusted) or {}
    ml_decisions = policy.ml_flags(scores, ml_detection.model_thresholds())
    # Leakage: secrets/PII anywhere in the request. Regex attack rules are logged, not decisive.
    flags = detection.scan(untrusted) + leakage.scan(body_text) + [name for name, _ in ml_decisions]
    action = policy.decide(flags[: len(flags) - len(ml_decisions)], [a for _, a in ml_decisions])

    top = max(scores.items(), key=lambda kv: kv[1]) if scores else None
    summary = f"POST /v1/chat/completions, {len(body)} bytes" + (f", top threat {top[0]} {top[1]:.2f}" if top else "")
    await record_event(actor_id, "llm_request", summary, flags, action, request_id, body_text,
                       risk_score=top[1] if top else None)

    if action == "block":
        reasons = [f for f in flags if policy.action_for(f) == "block"] + [n for n, a in ml_decisions if a == "block"]
        return JSONResponse(
            status_code=403,
            content={"error": "request_blocked", "message": "Request blocked by security policy",
                     "reasons": reasons, "request_id": request_id},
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

    # Check what the LLM sends back too: a leak can come from the model, not just the user
    reply_text = " ".join(
        str((choice.get("message") or {}).get("content") or "") for choice in result.get("choices", [])
    )
    response_flags = leakage.scan(reply_text)
    response_action = policy.decide(response_flags)
    await record_event(
        actor_id, "llm_response", f"200, {len(result_text)} bytes, {elapsed_ms} ms",
        response_flags, response_action, request_id, result_text,
    )

    if response_action == "block":
        return JSONResponse(
            status_code=403,
            content={"error": "response_blocked", "message": "Response withheld: it contained sensitive data",
                     "reasons": [f for f in response_flags if policy.action_for(f) == "block"],
                     "request_id": request_id},
        )

    return JSONResponse(content=result)
