import asyncio
import json
import logging
import secrets
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from mcp.shared.exceptions import McpError
from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAIError, RateLimitError
from pydantic import BaseModel, ConfigDict, Field, field_validator
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address
from starlette.staticfiles import StaticFiles
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.agent import LLM_REQUEST_TIMEOUT, MCP_REQUEST_TIMEOUT, Agent, EmptyLLMResponseError
from app.rag import RagIndex
from app.settings import (
    AGENT_API_KEY,
    OPENAI_API_KEY,
    OPENAI_MODEL,
    RAG_DB_PATH,
    RAG_EMBEDDING_MODEL,
    RAG_MIN_SCORE,
)

logger = logging.getLogger(__name__)
limiter = Limiter(key_func=get_remote_address, default_limits=["10/minute"])
MAX_REQUEST_BYTES = 16_384
FRONTEND_PATH = Path(__file__).resolve().parent.parent / "frontend"
DASHBOARD_PATH = FRONTEND_PATH / "index.html"


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(
        min_length=1,
        max_length=4000,
        description="Question à poser à l'assistant, en 4 000 caractères maximum.",
    )

    @field_validator("question")
    @classmethod
    def reject_blank_question(cls, value: str) -> str:
        question = value.strip()
        if not question:
            raise ValueError("La question ne peut pas être vide.")
        return question


def require_agent_api_key(
    authorization: Annotated[str | None, Header()] = None,
) -> None:
    if len(AGENT_API_KEY) < 32:
        raise HTTPException(
            status_code=503,
            detail="La clé d'accès à l'API doit contenir au moins 32 caractères.",
        )

    scheme, separator, provided_key = (authorization or "").partition(" ")
    if (
        scheme.lower() != "bearer"
        or not separator
        or len(provided_key) > 256
        or not secrets.compare_digest(
            provided_key.encode("utf-8"),
            AGENT_API_KEY.encode("utf-8"),
        )
    ):
        raise HTTPException(
            status_code=401,
            detail="Authentification requise.",
            headers={"WWW-Authenticate": "Bearer"},
        )


class RequestBodyLimitMiddleware:
    def __init__(self, app: ASGIApp, max_bytes: int = MAX_REQUEST_BYTES) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        content_length = next(
            (value for key, value in scope["headers"] if key.lower() == b"content-length"),
            None,
        )
        if content_length is not None:
            try:
                declared_size = int(content_length)
            except ValueError:
                await JSONResponse(
                    status_code=400,
                    content={"detail": "En-tête Content-Length invalide."},
                )(scope, receive, send)
                return
            if declared_size > self.max_bytes:
                await JSONResponse(
                    status_code=413,
                    content={"detail": "La requête dépasse la taille maximale autorisée."},
                )(scope, receive, send)
                return

        body_size = 0
        response_started = False

        async def receive_with_limit() -> Message:
            nonlocal body_size
            message = await receive()
            if message["type"] == "http.request":
                body_size += len(message.get("body", b""))
                if body_size > self.max_bytes:
                    raise RequestTooLarge
            return message

        async def track_response(message: Message) -> None:
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, receive_with_limit, track_response)
        except RequestTooLarge:
            if response_started:
                raise
            await JSONResponse(
                status_code=413,
                content={"detail": "La requête dépasse la taille maximale autorisée."},
            )(scope, receive, send)


class RequestTooLarge(Exception):
    pass


def _find_service_error(error: ExceptionGroup) -> Exception | None:
    for nested_error in error.exceptions:
        if isinstance(nested_error, ExceptionGroup):
            service_error = _find_service_error(nested_error)
            if service_error is not None:
                return service_error
        elif isinstance(
            nested_error,
            (APITimeoutError, McpError, OpenAIError, OSError, RuntimeError, TimeoutError),
        ):
            return nested_error
    return None


def _is_quota_exhausted(error: RateLimitError) -> bool:
    if error.code == "credit_balance_exhausted":
        return True

    body = error.body
    if isinstance(body, dict):
        provider_error = body.get("error")
        if isinstance(provider_error, dict):
            return (
                provider_error.get("code") == "credit_balance_exhausted"
                or provider_error.get("type") == "insufficient_quota"
                or provider_error.get("status") == "RESOURCE_EXHAUSTED"
            )
    return False


def _service_failure(error: Exception) -> HTTPException:
    if isinstance(error, EmptyLLMResponseError):
        return HTTPException(
            status_code=502,
            detail="Le fournisseur LLM n'a renvoyé aucun texte. Réessaie.",
            headers={"X-Error-Code": "llm_empty_response"},
        )
    if isinstance(error, APITimeoutError):
        return HTTPException(
            status_code=504,
            detail=(
                "Le fournisseur du modèle n'a pas répondu en "
                f"{int(LLM_REQUEST_TIMEOUT)} secondes."
            ),
            headers={"X-Error-Code": "llm_timeout"},
        )
    if isinstance(error, TimeoutError):
        return HTTPException(
            status_code=504,
            detail=(
                "Le client MCP n'a pas répondu en "
                f"{int(MCP_REQUEST_TIMEOUT)} secondes."
            ),
            headers={"X-Error-Code": "mcp_timeout"},
        )
    if isinstance(error, APIConnectionError):
        return HTTPException(
            status_code=502,
            detail="Impossible de joindre le fournisseur LLM.",
            headers={"X-Error-Code": "llm_connection_failed"},
        )
    if isinstance(error, RateLimitError):
        if _is_quota_exhausted(error):
            return HTTPException(
                status_code=503,
                detail=(
                    "Le quota ou les crédits du fournisseur LLM sont épuisés. "
                    "Vérifiez la facturation et les limites de votre compte."
                ),
                headers={"X-Error-Code": "llm_quota_exhausted"},
            )
        return HTTPException(
            status_code=503,
            detail=(
                "Le fournisseur LLM limite temporairement les requêtes. "
                "Réessayez plus tard."
            ),
            headers={"X-Error-Code": "llm_rate_limited"},
        )
    if isinstance(error, APIStatusError):
        return HTTPException(
            status_code=502,
            detail=f"Le fournisseur LLM a répondu avec le statut HTTP {error.status_code}.",
            headers={"X-Error-Code": f"llm_http_{error.status_code}"},
        )
    return HTTPException(
        status_code=502,
        detail="Un service de modèle ou un outil est momentanément indisponible.",
        headers={"X-Error-Code": "upstream_service_unavailable"},
    )


async def rate_limit_exceeded_handler(
    request: Request,
    exception: RateLimitExceeded,
) -> JSONResponse:
    return JSONResponse(
        status_code=429,
        content={"detail": "Trop de requêtes. Réessayez dans une minute."},
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.agent = Agent(
        RagIndex(
            database_path=RAG_DB_PATH,
            embedding_model=RAG_EMBEDDING_MODEL,
            minimum_score=RAG_MIN_SCORE,
        )
    )
    yield


app = FastAPI(
    title="Assistant de connaissances MadaTech",
    description="Démo RAG + MCP pour une entreprise informatique fictive.",
    lifespan=lifespan,
)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, rate_limit_exceeded_handler)
app.add_middleware(RequestBodyLimitMiddleware)
app.mount(
    "/assets",
    StaticFiles(directory=FRONTEND_PATH / "assets"),
    name="assets",
)


@app.exception_handler(RequestValidationError)
async def request_validation_error_handler(
    request: Request,
    exception: RequestValidationError,
) -> JSONResponse:
    return JSONResponse(
        status_code=422,
        content={
            "detail": "La requête ne respecte pas le format attendu.",
            "errors": [
                {
                    "field": ".".join(str(part) for part in error["loc"]),
                    "message": error["msg"],
                }
                for error in exception.errors()
            ],
        },
    )


@app.get("/health", summary="Vérifier l'état de l'API")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/", include_in_schema=False)
async def dashboard() -> FileResponse:
    return FileResponse(DASHBOARD_PATH, media_type="text/html")


@app.get("/docs/flux", include_in_schema=False)
async def flow_documentation() -> FileResponse:
    return FileResponse(FRONTEND_PATH / "flow.html", media_type="text/html")


@app.get("/dashboard/status", summary="Consulter l'état technique du projet")
async def dashboard_status() -> dict[str, Any]:
    rag_stats = RagIndex(
        database_path=RAG_DB_PATH,
        embedding_model=RAG_EMBEDDING_MODEL,
        minimum_score=RAG_MIN_SCORE,
    ).stats()
    return {
        "api": {
            "status": "ok",
            "authentication": "Bearer",
            "rate_limit_per_minute": 10,
        },
        "auth": {"configured": len(AGENT_API_KEY) >= 32},
        "llm": {
            "configured": bool(OPENAI_API_KEY),
            "model": OPENAI_MODEL,
            "quota_checked": False,
        },
        "rag": {
            **rag_stats,
            "embedding_model": RAG_EMBEDDING_MODEL,
            "minimum_score": RAG_MIN_SCORE,
        },
        "mcp": {
            "transport": "stdio",
            "tools": [
                {
                    "name": "calculate",
                    "description": "Calcul arithmétique restreint.",
                },
                {
                    "name": "search_services",
                    "description": "Recherche dans le catalogue SQLite en lecture seule.",
                },
            ],
        },
    }


async def _answer_chat(
    question: str,
    on_token: Callable[[str], Awaitable[None]] | None = None,
) -> dict[str, Any]:
    if not OPENAI_API_KEY:
        raise HTTPException(
            status_code=503,
            detail="Le fournisseur de modèle LLM n'est pas configuré.",
        )
    try:
        return await app.state.agent.answer(question, on_token=on_token)
    except (APITimeoutError, McpError, OpenAIError, OSError, RuntimeError, TimeoutError) as error:
        logger.error("Échec du traitement (%s).", type(error).__name__)
        raise _service_failure(error) from error
    except ExceptionGroup as error:
        service_error = _find_service_error(error)
        if service_error is None:
            raise
        if isinstance(service_error, RateLimitError) and _is_quota_exhausted(service_error):
            logger.warning("Le fournisseur LLM a refusé la requête : quota épuisé.")
        else:
            logger.error("Échec du traitement (%s).", type(service_error).__name__)
        raise _service_failure(service_error) from error


@app.post(
    "/chat",
    summary="Interroger l'assistant",
    description="Répond à partir du corpus RAG et des outils MCP disponibles.",
)
@limiter.limit("10/minute")
async def chat(
    request: Request,
    payload: ChatRequest,
    _: Annotated[None, Depends(require_agent_api_key)],
) -> dict[str, Any]:
    return await _answer_chat(payload.question)


def _sse_event(event: dict[str, Any]) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


async def _stream_chat_response(question: str):
    token_queue: asyncio.Queue[str] = asyncio.Queue()

    async def enqueue_token(token: str) -> None:
        await token_queue.put(token)

    yield _sse_event(
        {
            "type": "progress",
            "message": "Recherche dans les documents et préparation de la réponse…",
        }
    )
    task = asyncio.create_task(_answer_chat(question, on_token=enqueue_token))
    try:
        while not task.done() or not token_queue.empty():
            try:
                token = await asyncio.wait_for(token_queue.get(), timeout=10)
            except TimeoutError:
                if task.done():
                    break
                yield ": keep-alive\n\n"
            else:
                yield _sse_event({"type": "delta", "text": token})

        try:
            result = task.result()
        except HTTPException as error:
            yield _sse_event(
                {
                    "type": "error",
                    "status_code": error.status_code,
                    "error_code": (error.headers or {}).get("X-Error-Code"),
                    "message": error.detail,
                }
            )
        except Exception:
            logger.exception("Échec inattendu du traitement de conversation.")
            yield _sse_event(
                {
                    "type": "error",
                    "status_code": 500,
                    "message": "Une erreur inattendue a empêché la réponse.",
                }
            )
        else:
            yield _sse_event({"type": "done", **result})
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


@app.post(
    "/chat/stream",
    summary="Interroger l'assistant avec une réponse progressive",
    description="Envoie la réponse et la trace d'outils au fil de l'eau.",
)
@limiter.limit("10/minute")
async def chat_stream(
    request: Request,
    payload: ChatRequest,
    _: Annotated[None, Depends(require_agent_api_key)],
) -> StreamingResponse:
    return StreamingResponse(
        _stream_chat_response(payload.question),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
