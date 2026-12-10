import asyncio

from httpx import ASGITransport, AsyncClient

from app import api as api_module
from app.api import RequestBodyLimitMiddleware


class FakeAgent:
    async def answer(self, question):
        return {"answer": f"Réponse à : {question}", "trace": []}


class FailingAgent:
    async def answer(self, question):
        raise RuntimeError("Détail interne secret")


def test_chat_requires_a_strong_bearer_key_and_valid_question(monkeypatch):
    async def exercise():
        async with api_module.app.router.lifespan_context(api_module.app):
            api_module.app.state.agent = FakeAgent()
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

        assert unconfigured.status_code == 503
        assert unauthorized.status_code == 401
        assert invalid_question.status_code == 422
        assert authorized.status_code == 200
        assert authorized.json()["answer"] == "Réponse à : Bonjour"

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
