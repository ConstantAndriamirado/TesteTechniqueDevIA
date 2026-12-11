import asyncio
import json
from contextlib import closing

import pytest
from httpx import ASGITransport, AsyncClient, Request, Response
from openai import APIConnectionError, APIStatusError, APITimeoutError, RateLimitError

from app import api as api_module
from app.api import RequestBodyLimitMiddleware
from app.rag import RagIndex


class FakeAgent:
    def __init__(self):
        self.questions = []

    async def answer(self, question, *, on_token=None):
        self.questions.append(question)
        if on_token is not None:
            await on_token("Réponse ")
            await on_token("progressive.")
        return {"answer": f"Réponse à : {question}", "trace": []}


class FailingAgent:
    async def answer(self, question, *, on_token=None):
        raise RuntimeError("Détail interne secret")


class TimedOutAgent:
    async def answer(self, question, *, on_token=None):
        raise TimeoutError("Détail interne secret")


class ProviderTimedOutAgent:
    async def answer(self, question, *, on_token=None):
        raise APITimeoutError(request=Request("POST", "https://provider.test"))


class GroupedFailingAgent:
    def __init__(self, error):
        self.error = error

    async def answer(self, question, *, on_token=None):
        raise ExceptionGroup(
            "Échec groupé",
            [ExceptionGroup("Échec du sous-processus", [self.error])],
        )


def test_dashboard_serves_page_and_reports_safe_technical_status(monkeypatch, tmp_path):
    database_path = tmp_path / "rag.sqlite3"
    index = RagIndex(database_path, "modele-test")
    with closing(index._connect()) as connection:
        with connection:
            connection.executemany(
                """
                INSERT INTO chunks (source, chunk_id, text, embedding)
                VALUES (?, ?, ?, ?)
                """,
                [
                    ("guide.md", 0, "Passage un", "[]"),
                    ("guide.md", 1, "Passage deux", "[]"),
                ],
            )

    monkeypatch.setattr(api_module, "AGENT_API_KEY", "a" * 32)
    monkeypatch.setattr(api_module, "OPENAI_API_KEY", "fournisseur-secret")
    monkeypatch.setattr(api_module, "OPENAI_MODEL", "modele-test")
    monkeypatch.setattr(api_module, "RAG_DB_PATH", database_path)
    monkeypatch.setattr(api_module, "RAG_EMBEDDING_MODEL", "embeddings-test")

    async def exercise():
        async with api_module.app.router.lifespan_context(api_module.app):
            async with AsyncClient(
                transport=ASGITransport(app=api_module.app),
                base_url="http://test",
            ) as client:
                page = await client.get("/")
                status = await client.get("/dashboard/status")
                stylesheet = await client.get("/assets/css/dashboard.css")
                script = await client.get("/assets/js/main.js")
        return page, status, stylesheet, script

    page, status, stylesheet, script = asyncio.run(exercise())

    assert page.status_code == 200
    assert "Assistant de connaissances" in page.text
    assert "Sources et citations" in page.text
    assert "/assets/css/dashboard.css" in page.text
    assert "/assets/js/main.js" in page.text
    assert 'href="/docs/flux"' in page.text
    assert stylesheet.status_code == 200
    assert script.status_code == 200
    assert status.status_code == 200
    assert "fournisseur-secret" not in status.text
    assert status.json()["auth"]["configured"] is True
    assert status.json()["llm"] == {
        "configured": True,
        "model": "modele-test",
        "quota_checked": False,
    }
    assert status.json()["rag"]["chunks"] == 2
    assert status.json()["rag"]["sources"] == 1
    assert [tool["name"] for tool in status.json()["mcp"]["tools"]] == [
        "calculate",
        "search_services",
    ]


def test_flow_documentation_serves_interactive_diagram_and_assets():
    async def exercise():
        async with AsyncClient(
            transport=ASGITransport(app=api_module.app),
            base_url="http://test",
        ) as client:
            page = await client.get("/docs/flux")
            stylesheet = await client.get("/assets/css/flow.css")
            script = await client.get("/assets/js/flow.js")
        return page, stylesheet, script

    page, stylesheet, script = asyncio.run(exercise())

    assert page.status_code == 200
    assert 'id="system-diagram"' in page.text
    assert 'data-node="rag"' in page.text
    assert stylesheet.status_code == 200
    assert script.status_code == 200


def test_chat_requires_a_strong_bearer_key_and_valid_question(monkeypatch):
    async def exercise():
        async with api_module.app.router.lifespan_context(api_module.app):
            agent = FakeAgent()
            api_module.app.state.agent = agent
            async with AsyncClient(
                transport=ASGITransport(app=api_module.app),
                base_url="http://test",
            ) as client:
                unconfigured = await client.post("/chat", json={"question": "Bonjour"})
                monkeypatch.setattr(api_module, "AGENT_API_KEY", "a" * 32)
                monkeypatch.setattr(api_module, "OPENAI_API_KEY", "test-key")
                unauthorized = await client.post("/chat", json={"question": "Bonjour"})
                invalid_question = await client.post(
                    "/chat",
                    headers={"Authorization": f"Bearer {'a' * 32}"},
                    json={"question": "   "},
                )
                authorized = await client.post(
                    "/chat",
                    headers={"Authorization": f"Bearer {'a' * 32}"},
                    json={"question": " Bonjour "},
                )
                short_question = await client.post(
                    "/chat",
                    headers={"Authorization": f"Bearer {'a' * 32}"},
                    json={"question": "Ok,"},
                )
                history_rejected = await client.post(
                    "/chat",
                    headers={"Authorization": f"Bearer {'a' * 32}"},
                    json={
                        "question": "Bonjour",
                        "history": [{"role": "user", "content": "Ancien message"}],
                    },
                )

        assert unconfigured.status_code == 503
        assert unauthorized.status_code == 401
        assert invalid_question.status_code == 422
        assert authorized.status_code == 200
        assert short_question.status_code == 200
        assert history_rejected.status_code == 422
        assert history_rejected.json()["errors"][0]["field"] == "body.history"
        assert "Ancien message" not in history_rejected.text
        assert authorized.json()["answer"] == "Réponse à : Bonjour"
        assert agent.questions == ["Bonjour", "Ok,"]

    monkeypatch.setattr(api_module, "AGENT_API_KEY", "short")
    asyncio.run(exercise())


def test_chat_does_not_expose_internal_errors(monkeypatch):
    async def exercise():
        async with api_module.app.router.lifespan_context(api_module.app):
            api_module.app.state.agent = FailingAgent()
            async with AsyncClient(
                transport=ASGITransport(app=api_module.app),
                base_url="http://test",
            ) as client:
                response = await client.post(
                    "/chat",
                    headers={"Authorization": f"Bearer {'b' * 32}"},
                    json={"question": "Bonjour"},
                )
        return response

    monkeypatch.setattr(api_module, "AGENT_API_KEY", "b" * 32)
    monkeypatch.setattr(api_module, "OPENAI_API_KEY", "test-key")
    response = asyncio.run(exercise())

    assert response.status_code == 502
    assert "secret" not in response.text


def test_chat_reports_mcp_timeout_without_exposing_details(monkeypatch):
    async def exercise():
        async with api_module.app.router.lifespan_context(api_module.app):
            api_module.app.state.agent = TimedOutAgent()
            async with AsyncClient(
                transport=ASGITransport(app=api_module.app),
                base_url="http://test",
            ) as client:
                return await client.post(
                    "/chat",
                    headers={"Authorization": f"Bearer {'f' * 32}"},
                    json={"question": "Bonjour"},
                )

    monkeypatch.setattr(api_module, "AGENT_API_KEY", "f" * 32)
    monkeypatch.setattr(api_module, "OPENAI_API_KEY", "test-key")
    response = asyncio.run(exercise())

    assert response.status_code == 504
    assert response.headers["x-error-code"] == "mcp_timeout"
    assert "MCP" in response.json()["detail"]
    assert "secret" not in response.text


def test_chat_reports_provider_timeout_without_exposing_details(monkeypatch):
    async def exercise():
        async with api_module.app.router.lifespan_context(api_module.app):
            api_module.app.state.agent = ProviderTimedOutAgent()
            async with AsyncClient(
                transport=ASGITransport(app=api_module.app),
                base_url="http://test",
            ) as client:
                return await client.post(
                    "/chat",
                    headers={"Authorization": f"Bearer {'g' * 32}"},
                    json={"question": "Bonjour"},
                )

    monkeypatch.setattr(api_module, "AGENT_API_KEY", "g" * 32)
    monkeypatch.setattr(api_module, "OPENAI_API_KEY", "test-key")
    response = asyncio.run(exercise())

    assert response.status_code == 504
    assert response.headers["x-error-code"] == "llm_timeout"
    assert "60 secondes" in response.json()["detail"]
    assert "secret" not in response.text


def test_service_failure_reports_provider_http_status_without_exposing_body():
    error = APIStatusError(
        "provider raw secret",
        response=Response(
            503,
            request=Request("POST", "https://provider.test/chat/completions"),
        ),
        body={"error": {"message": "provider raw secret"}},
    )

    failure = api_module._service_failure(error)

    assert failure.status_code == 502
    assert failure.headers["X-Error-Code"] == "llm_http_503"
    assert "HTTP 503" in failure.detail
    assert "secret" not in failure.detail


def test_service_failure_reports_provider_connection_error():
    error = APIConnectionError(
        request=Request("POST", "https://provider.test/chat/completions"),
    )

    failure = api_module._service_failure(error)

    assert failure.status_code == 502
    assert failure.headers["X-Error-Code"] == "llm_connection_failed"
    assert "fournisseur LLM" in failure.detail


def test_service_failure_reports_empty_model_response():
    failure = api_module._service_failure(
        api_module.EmptyLLMResponseError("Détail interne secret")
    )

    assert failure.status_code == 502
    assert failure.headers["X-Error-Code"] == "llm_empty_response"
    assert "aucun texte" in failure.detail
    assert "secret" not in failure.detail


def test_chat_streams_tokens_and_trace_without_conversation_history(monkeypatch):
    async def exercise():
        async with api_module.app.router.lifespan_context(api_module.app):
            agent = FakeAgent()
            api_module.app.state.agent = agent
            async with AsyncClient(
                transport=ASGITransport(app=api_module.app),
                base_url="http://test",
            ) as client:
                response = await client.post(
                    "/chat/stream",
                    headers={"Authorization": f"Bearer {'e' * 32}"},
                    json={"question": "Bonjour"},
                )
        return response, agent

    monkeypatch.setattr(api_module, "AGENT_API_KEY", "e" * 32)
    monkeypatch.setattr(api_module, "OPENAI_API_KEY", "test-key")
    response, agent = asyncio.run(exercise())
    events = [
        json.loads(line.removeprefix("data: "))
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert agent.questions == ["Bonjour"]
    assert [event["type"] for event in events] == [
        "progress",
        "delta",
        "delta",
        "done",
    ]
    assert "".join(
        event["text"] for event in events if event["type"] == "delta"
    ) == "Réponse progressive."
    assert events[-1]["answer"] == "Réponse à : Bonjour"


@pytest.mark.parametrize(
    "error_body",
    [
        {
            "error": {
                "code": "credit_balance_exhausted",
                "type": "insufficient_quota",
            }
        },
        {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED"}},
    ],
)
def test_chat_maps_grouped_quota_error_to_clear_service_response(monkeypatch, error_body):
    quota_error = RateLimitError(
        "provider raw secret",
        response=Response(
            429,
            request=Request("POST", "https://api.openai.com/v1/chat/completions"),
        ),
        body=error_body,
    )

    async def exercise():
        async with api_module.app.router.lifespan_context(api_module.app):
            api_module.app.state.agent = GroupedFailingAgent(quota_error)
            async with AsyncClient(
                transport=ASGITransport(app=api_module.app),
                base_url="http://test",
            ) as client:
                return await client.post(
                    "/chat",
                    headers={"Authorization": f"Bearer {'d' * 32}"},
                    json={"question": "Bonjour"},
                )

    monkeypatch.setattr(api_module, "AGENT_API_KEY", "d" * 32)
    monkeypatch.setattr(api_module, "OPENAI_API_KEY", "test-key")
    response = asyncio.run(exercise())

    assert response.status_code == 503
    assert response.headers["x-error-code"] == "llm_quota_exhausted"
    assert "crédits" in response.json()["detail"]
    assert "provider raw secret" not in response.text


def test_chat_rejects_oversized_bodies_and_rate_limits(monkeypatch):
    async def exercise():
        async with api_module.app.router.lifespan_context(api_module.app):
            api_module.app.state.agent = FakeAgent()
            async with AsyncClient(
                transport=ASGITransport(app=api_module.app),
                base_url="http://test",
            ) as client:
                oversized = await client.post(
                    "/chat",
                    headers={"Authorization": f"Bearer {'c' * 32}"},
                    content=b'{"question":"' + b"x" * 17_000 + b'"}',
                )
                responses = []
                for _ in range(12):
                    responses.append(
                        await client.post(
                            "/chat",
                            headers={"Authorization": f"Bearer {'c' * 32}"},
                            json={"question": "Bonjour"},
                        )
                    )
        return oversized, responses

    monkeypatch.setattr(api_module, "AGENT_API_KEY", "c" * 32)
    monkeypatch.setattr(api_module, "OPENAI_API_KEY", "test-key")
    oversized, responses = asyncio.run(exercise())

    assert oversized.status_code == 413
    rate_limited = [response for response in responses if response.status_code == 429]
    assert rate_limited
    assert rate_limited[0].json()["detail"].startswith("Trop de requêtes")


def test_body_limit_also_applies_to_streamed_requests():
    async def exercise():
        async def app(scope, receive, send):
            await receive()

        async def receive():
            return {"type": "http.request", "body": b"x" * 9, "more_body": False}

        messages = []

        async def send(message):
            messages.append(message)

        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/chat",
            "raw_path": b"/chat",
            "query_string": b"",
            "root_path": "",
            "headers": [],
            "client": ("127.0.0.1", 12345),
            "server": ("test", 80),
        }
        middleware = RequestBodyLimitMiddleware(app, max_bytes=8)
        await middleware(scope, receive, send)
        return messages

    messages = asyncio.run(exercise())

    assert messages[0]["type"] == "http.response.start"
    assert messages[0]["status"] == 413
