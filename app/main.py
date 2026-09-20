import httpx
from fastapi import FastAPI, Request, Response

from app import config, detection


app = FastAPI(title="ProxyMate")


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.api_route("/proxy/{path:path}", methods=["GET", "POST"])
async def proxy(path: str, request: Request):
    body = await request.body()

    flags = detection.scan(body.decode("utf-8:", errors="ignore"))
    if flags:
        print(f"FLAGGED: {flags}")

    headers = {"content-type": request.headers.get("content-type", "application/json")}
    if config.UPSTREAM_API_KEY:
        headers["api-key"] = config.UPSTREAM_API_KEY

    async with httpx.AsyncClient() as client:
        upstream_response = await client.request(
            method=request.method,
            url=f"{config.UPSTREAM_URL}/{path}",
            content=body,
            headers=headers,
        )


    return Response(
        content=upstream_response.content,
        status_code=upstream_response.status_code,
        media_type=upstream_response.headers.get("content-type"),
    )
