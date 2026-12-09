"""Use the signed-in visitor's OAuth session for ZeroGPU submissions.

Ported from kandinskylab/Kandinsky-ImageSR-2.0-Demo (zerogpu_quota.py) via
akhaliq/Qwen4-35B-A3B-Studio: the Space signs the visitor in via gradio OAuth
(session cookie) and this middleware re-sends each submission through the
Space's own public *.hf.space ingress with Authorization: Bearer <oauth token>
— the HF ingress turns that into an x-ip-token-attributed request, so the run
bills the visitor's account (PRO priority) instead of the anonymous IP fallback.
"""

import re

import httpx
from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse, Response
from gradio.oauth import attach_oauth, require_oauth_token

_RELAY = "x-mrt3-quota-relay"
_UNAVAILABLE = "Could not authorize your personal ZeroGPU quota. Sign in again or retry."
_SUBMISSION = re.compile(
    r"/(?:workflow/)?gradio_api/(?:call/(?:v2/)?[a-zA-Z0-9_-]+|queue/join)")


def _is_submission(request):
    path = request.scope["path"].rstrip("/")
    return request.method == "POST" and _SUBMISSION.fullmatch(path) is not None


def _oauth_token(request):
    try:
        return require_oauth_token(request)
    except HTTPException as error:
        if error.status_code != 401:
            raise
        return None


def configure_zerogpu_quota(app, space_host, oauth_enabled=True):
    canonical_host = (space_host or "").split(",")[0].strip()
    enabled = bool(oauth_enabled and re.fullmatch(r"[a-z0-9-]+\.hf\.space", canonical_host))

    @app.get("/zerogpu/session", include_in_schema=False)
    async def quota_session(request: Request):
        return JSONResponse(
            {"enabled": enabled, "signedIn": enabled and bool(_oauth_token(request))},
            headers={"Cache-Control": "no-store"},
        )

    if not enabled:
        print("[quota] relay DISABLED — SPACE_HOST missing or OAuth not enabled", flush=True)
        return

    space_origin = f"https://{canonical_host}"

    @app.middleware("http")
    async def attribute_gpu_submission(request, call_next):
        if not _is_submission(request):
            return await call_next(request)
        if request.headers.get(_RELAY) == "1":
            # The HF ingress turns authenticated API calls into X-IP-Token requests.
            if not request.headers.get("x-ip-token"):
                print(f"[quota] relayed {request.scope['path']} missing x-ip-token", flush=True)
                return JSONResponse({"detail": _UNAVAILABLE}, status_code=503)
            print(f"[quota] relayed {request.scope['path']} — billed to visitor", flush=True)
            return await call_next(request)

        token = _oauth_token(request)
        if not token:
            print(f"[quota] anonymous submission to {request.scope['path']} "
                  "(visitor not signed in)", flush=True)
            return await call_next(request)
        if request.headers.get("origin", space_origin) != space_origin:
            return JSONResponse({"detail": "Open the Space page to use your personal ZeroGPU quota."},
                                status_code=403)

        # Send only the submission back through this Space's HF ingress.
        # The returned event (and its SSE stream) stays valid on this app.
        try:
            async with httpx.AsyncClient(
                timeout=15, cookies={"session": request.cookies["session"]},
            ) as client:
                upstream = await client.post(
                    f"{space_origin}{request.scope['path']}",
                    params=request.query_params.multi_items(),
                    content=await request.body(),
                    headers={
                        "Authorization": f"Bearer {token}",
                        "Content-Type": request.headers.get("content-type", "application/json"),
                        _RELAY: "1",
                    },
                )
        except httpx.RequestError:
            return JSONResponse({"detail": _UNAVAILABLE}, status_code=503)
        if upstream.status_code in {401, 403} or upstream.is_redirect:
            print(f"[quota] upstream rejected relayed submission ({upstream.status_code})", flush=True)
            return JSONResponse({"detail": _UNAVAILABLE}, status_code=503)
        return Response(
            upstream.content,
            status_code=upstream.status_code,
            media_type=upstream.headers.get("content-type", "application/json"),
            headers={"Cache-Control": "no-store"},
        )

    # Register last so the session middleware runs before quota attribution.
    attach_oauth(app)
    print("[quota] OAuth relay enabled — signed-in visitors bill their own ZeroGPU quota", flush=True)
