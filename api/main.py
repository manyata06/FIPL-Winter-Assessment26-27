"""FastAPI app: `uvicorn api.main:app`"""
from __future__ import annotations

import logging
from collections import OrderedDict

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from api.routes import router
from solution.pipeline import Assistant
from solution.security.identity import load_assignments, load_tokens

log = logging.getLogger("api")


def create_app(assistant: Assistant | None = None, tokens: dict | None = None, assignments=None) -> FastAPI:
    app = FastAPI(title="ERP Support Ticket Assistant", version="1.0")
    app.state.assistant = assistant or Assistant()
    app.state.predictions = OrderedDict()
    app.state.tokens = load_tokens() if tokens is None else tokens
    app.state.assignments = load_assignments if assignments is None else assignments  # re-read per request
    app.include_router(router)

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception):
        log.exception("unhandled error")
        return JSONResponse(status_code=500, content={"detail": "internal error"})  # no internals leaked

    return app


app = create_app()
