import asyncio
import json
from types import SimpleNamespace

from app import agent as agent_module
from app.agent import Agent
from app.rag import RagIndex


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

        async def create(self, **kwargs):
            self.call_count += 1
            if self.call_count == 1:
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

    class FakeAsyncOpenAI:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=completions)

    monkeypatch.setattr(agent_module, "OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(agent_module, "AsyncOpenAI", FakeAsyncOpenAI)

    result = asyncio.run(
        Agent(
            RagIndex(
                database_path=tmp_path / "unused.sqlite3",
                embedding_model="unused-in-this-test",
            )
        ).answer("Combien font 17 % de 240000 ?")
    )

    assert result["answer"] == "40 800 MGA."
    assert result["trace"] == [{"tool": "mcp_calculate", "status": "ok"}]
    assert completions.call_count == 2
