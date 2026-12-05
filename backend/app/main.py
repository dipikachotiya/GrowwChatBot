"""FastAPI entry point for GrowwChatbot."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.api.routes_chat import error_payload, new_request_id
from app.api.routes_chat import router as chat_router
from app.api.routes_meta import router as meta_router
from app.config import get_corpus, settings
from app.logging import configure_logging, get_logger
from app.rag.generator import aclose_shared_client
from app.warmup import warm_up

configure_logging()
log = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings.ensure_dirs()
    corpus = get_corpus()
    log.info(
        "startup",
        app=settings.app_name,
        version=settings.app_version,
        docs=len(corpus.documents),
        data_dir=str(settings.data_dir),
        warmup=settings.warmup_on_startup,
    )
    if settings.warmup_on_startup:
        await warm_up()
    yield
    await aclose_shared_client()
    log.info("shutdown", app=settings.app_name)


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="Facts-only HDFC Mutual Fund FAQ assistant over five allowlisted Groww pages.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

app.include_router(meta_router)
app.include_router(chat_router)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """422 with field paths only; never echo the submitted input."""
    fields: list[dict[str, str]] = []
    for error in exc.errors():
        loc = [
            str(part)
            for part in error.get("loc", ())
            if part not in {"body", "query", "path"}
        ]
        fields.append(
            {
                "path": ".".join(loc) or "body",
                "message": str(error.get("msg", "Invalid value")),
            }
        )
    return JSONResponse(
        status_code=422,
        content={
            "error": {
                "code": "validation_error",
                "message": "Invalid request.",
                "retryable": False,
                "fields": fields,
            },
            "request_id": new_request_id(),
        },
    )


@app.exception_handler(StarletteHTTPException)
async def http_error_handler(
    request: Request, exc: StarletteHTTPException
) -> JSONResponse:
    if exc.status_code == 503:
        detail = exc.detail if isinstance(exc.detail, str) else "Service unavailable."
        return JSONResponse(
            status_code=503,
            content=error_payload(
                code="service_unavailable",
                message=detail,
                retryable=True,
            ),
        )
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.detail},
        headers=getattr(exc, "headers", None),
    )


@app.exception_handler(Exception)
async def unhandled_error_handler(request: Request, exc: Exception) -> JSONResponse:
    """500 with a generic message + request id; details stay in server logs."""
    request_id = new_request_id()
    log.exception(
        "unhandled_error",
        request_id=request_id,
        path=request.url.path,
        error=type(exc).__name__,
    )
    return JSONResponse(
        status_code=500,
        content=error_payload(
            code="internal_error",
            message="Something went wrong. Please try again.",
            retryable=True,
            request_id=request_id,
        ),
    )


@app.get("/", include_in_schema=False)
async def root() -> dict[str, str]:
    return {
        "name": settings.app_name,
        "version": settings.app_version,
        "docs": "/docs",
        "health": "/api/health",
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=True)
