from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from mcp.shared.exceptions import McpError
from openai import OpenAIError
from pydantic import BaseModel, Field

from app.agent import Agent
from app.rag import RagIndex
from app.settings import RAG_DB_PATH, RAG_EMBEDDING_MODEL, RAG_MIN_SCORE


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)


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
    title="MadaTech Knowledge Agent",
    description="Démo RAG + MCP pour une entreprise informatique fictive.",
    lifespan=lifespan,
)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/chat")
async def chat(request: ChatRequest) -> dict[str, Any]:
    try:
        return await app.state.agent.answer(request.question)
    except (McpError, OpenAIError, OSError, RuntimeError) as error:
        raise HTTPException(status_code=502, detail=str(error)) from error
