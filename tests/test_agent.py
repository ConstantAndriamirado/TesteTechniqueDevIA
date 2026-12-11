import asyncio
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

from app import agent as agent_module
from app.agent import Agent
from app.rag import SearchResult


class EmptyRagIndex:
    def __init__(self, database_path):
        self.database_path = database_path

    def search(self, query, top_k):
        return []


class FakeMCPSession:
    def __init__(self, read_stream, write_stream):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def initialize(self):
        return None

    async def list_tools(self):
        return SimpleNamespace(tools=[])


@asynccontextmanager
async def fake_stdio_client(server):
    yield None, None


def use_fake_mcp(monkeypatch):
    monkeypatch.setattr(agent_module, "stdio_client", fake_stdio_client)
    monkeypatch.setattr(agent_module, "ClientSession", FakeMCPSession)


def test_mcp_process_does_not_inherit_provider_secret(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "do-not-forward")

    assert "OPENAI_API_KEY" not in agent_module._mcp_environment()


class FakeMessage:
    def __init__(self, content=None, tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls

    def model_dump(self, exclude_none=True):
        result = {"role": "assistant", "content": self.content}
        if self.tool_calls:
            result["tool_calls"] = [
                {
                    "id": tool_call.id,
                    "type": "function",
                    "function": {
                        "name": tool_call.function.name,
                        "arguments": tool_call.function.arguments,
                    },
                }
                for tool_call in self.tool_calls
            ]
        return result


def test_agent_calls_mcp_tool_and_records_trace(monkeypatch, tmp_path):
    class FakeCompletions:
        def __init__(self):
            self.call_count = 0
            self.initial_messages = None

        async def create(self, **kwargs):
            self.call_count += 1
            if self.call_count == 1:
                self.initial_messages = [message.copy() for message in kwargs["messages"]]
                tool_call = SimpleNamespace(
                    id="call-1",
                    function=SimpleNamespace(
                        name="mcp_calculate",
                        arguments=json.dumps({"expression": "17 * 240000 / 100"}),
                    ),
                )
                message = FakeMessage(tool_calls=[tool_call])
            else:
                message = FakeMessage(content="40 800 MGA.")
            return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    completions = FakeCompletions()
    client_options = {}

    class FakeAsyncOpenAI:
        def __init__(self, **kwargs):
            client_options.update(kwargs)
            self.chat = SimpleNamespace(completions=completions)

    monkeypatch.setattr(agent_module, "OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(agent_module, "AsyncOpenAI", FakeAsyncOpenAI)

    result = asyncio.run(
        Agent(
            EmptyRagIndex(tmp_path / "unused.sqlite3")
        ).answer("Combien font 17 % de 240000 ?")
    )

    assert result["answer"] == "40 800 MGA."
    assert result["trace"] == [
        {
            "tool": "search_internal_docs",
            "status": "no_match",
            "files": ["unused.sqlite3"],
            "sources": [],
        },
        {
            "tool": "mcp_calculate",
            "status": "ok",
            "files": ["app/mcp_server.py"],
        }
    ]
    assert completions.call_count == 2
    assert client_options["timeout"] == 60.0
    assert client_options["max_retries"] == 0
    assert completions.initial_messages == [
        {"role": "system", "content": agent_module.SYSTEM_PROMPT},
        {
            "role": "user",
            "content": "Combien font 17 % de 240000 ?",
        },
    ]


def test_agent_records_rag_files_citations_and_scores(monkeypatch, tmp_path):
    class FakeRagIndex:
        database_path = tmp_path / "rag.sqlite3"

        def search(self, query, top_k):
            return [
                SearchResult(
                    source="02_support.md",
                    chunk_id=1,
                    text="Du lundi au vendredi.",
                    score=0.87654,
                )
            ]

    class FakeCompletions:
        def __init__(self):
            self.requests = []

        async def create(self, **kwargs):
            self.requests.append(kwargs)
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=FakeMessage(content="Le support ouvre à 08:00.")
                    )
                ]
            )

    completions = FakeCompletions()

    class FakeAsyncOpenAI:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=completions)

    monkeypatch.setattr(agent_module, "OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(agent_module, "AsyncOpenAI", FakeAsyncOpenAI)
    use_fake_mcp(monkeypatch)

    result = asyncio.run(
        Agent(FakeRagIndex()).answer("Quel est l'horaire du support ?")
    )

    assert len(completions.requests) == 1
    request = completions.requests[0]
    assert request["tools"] == []
    assert "02_support.md#chunk-1" in request["messages"][1]["content"]
    assert "Du lundi au vendredi." in request["messages"][1]["content"]
    assert result["trace"] == [
        {
            "tool": "search_internal_docs",
            "status": "ok",
            "files": ["02_support.md", "rag.sqlite3"],
            "sources": [
                {
                    "file": "02_support.md",
                    "citation": "02_support.md#chunk-1",
                    "score": 0.8765,
                }
            ],
        }
    ]


def test_agent_streams_final_answer_after_tool_results(monkeypatch, tmp_path):
    class FakeStream:
        def __aiter__(self):
            self.chunks = iter(
                [
                    SimpleNamespace(
                        choices=[SimpleNamespace(delta=SimpleNamespace(content="Réponse "))]
                    ),
                    SimpleNamespace(
                        choices=[SimpleNamespace(delta=SimpleNamespace(content="progressive."))]
                    ),
                ]
            )
            return self

        async def __anext__(self):
            try:
                return next(self.chunks)
            except StopIteration:
                raise StopAsyncIteration from None

    class FakeCompletions:
        def __init__(self):
            self.requests = []

        async def create(self, **kwargs):
            self.requests.append(kwargs)
            if kwargs.get("stream"):
                return FakeStream()
            tool_call = SimpleNamespace(
                id="call-1",
                function=SimpleNamespace(
                    name="mcp_calculate",
                    arguments=json.dumps({"expression": "2 + 2"}),
                ),
            )
            return SimpleNamespace(
                choices=[SimpleNamespace(message=FakeMessage(tool_calls=[tool_call]))]
            )

    completions = FakeCompletions()

    class FakeAsyncOpenAI:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=completions)

    monkeypatch.setattr(agent_module, "OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(agent_module, "AsyncOpenAI", FakeAsyncOpenAI)
    tokens = []

    async def collect_token(token):
        tokens.append(token)

    result = asyncio.run(
        Agent(
            EmptyRagIndex(tmp_path / "unused.sqlite3")
        ).answer("Combien font deux plus deux ?", on_token=collect_token)
    )

    assert result["answer"] == "Réponse progressive."
    assert tokens == ["Réponse ", "progressive."]
    assert len(completions.requests) == 2
    assert completions.requests[1]["tool_choice"] == "none"
    assert completions.requests[1]["stream"] is True


def test_agent_rejects_empty_model_response(monkeypatch, tmp_path):
    class FakeCompletions:
        async def create(self, **kwargs):
            return SimpleNamespace(
                choices=[SimpleNamespace(message=FakeMessage(content="  \n"))]
            )

    class FakeAsyncOpenAI:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setattr(agent_module, "OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(agent_module, "AsyncOpenAI", FakeAsyncOpenAI)
    use_fake_mcp(monkeypatch)

    with pytest.raises(agent_module.EmptyLLMResponseError):
        asyncio.run(
            Agent(EmptyRagIndex(tmp_path / "unused.sqlite3")).answer("Bonjour")
        )


def test_agent_skips_rag_for_questions_over_the_query_limit(monkeypatch, tmp_path):
    class FakeRagIndex:
        database_path = tmp_path / "rag.sqlite3"

        def search(self, query, top_k):
            raise AssertionError("RAG must skip an overlong query.")

    class FakeCompletions:
        def __init__(self):
            self.request = None

        async def create(self, **kwargs):
            self.request = kwargs
            return SimpleNamespace(
                choices=[SimpleNamespace(message=FakeMessage(content="Reformulez."))]
            )

    completions = FakeCompletions()

    class FakeAsyncOpenAI:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=completions)

    monkeypatch.setattr(agent_module, "OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(agent_module, "AsyncOpenAI", FakeAsyncOpenAI)
    use_fake_mcp(monkeypatch)
    question = "x" * (agent_module.MAX_RAG_QUERY_LENGTH + 1)

    result = asyncio.run(Agent(FakeRagIndex()).answer(question))

    assert result["trace"][0]["status"] == "skipped"
    assert result["trace"][0]["files"] == []
    assert "question dépasse" in completions.request["messages"][1]["content"]
