import json
import unittest
from typing import TypedDict
from types import SimpleNamespace
from unittest.mock import patch

from agent.pipeline import ArticlePipeline
from agent.schemas import ResearchPlan, Source
from lib.agents import Agent
from lib.documents import Corpus, Document
from lib.messages import AIMessage, TokenUsage
from lib.state_machine import EntryPoint, StateMachine, Step, Termination
from lib.tooling import Tool


class SimpleState(dict):
    pass


class CoreWorkflowTests(unittest.TestCase):
    def test_corpus_rejects_non_document_items(self):
        corpus = Corpus()
        with self.assertRaises(TypeError):
            corpus.append("not a document")

    def test_corpus_to_dict_handles_empty_and_populated_cases(self):
        empty = Corpus()
        self.assertEqual(empty.to_dict(), {"contents": [], "metadatas": [], "ids": []})

        doc = Document(content="hello", metadata={"source": "unit"})
        corpus = Corpus([doc])
        payload = corpus.to_dict()
        self.assertEqual(payload["contents"], ["hello"])
        self.assertEqual(payload["metadatas"], [{"source": "unit"}])
        self.assertEqual(payload["ids"], [doc.id])

    def test_state_machine_runs_steps_and_records_snapshots(self):
        class WorkflowState(TypedDict):
            count: int

        def increment(state):
            state["count"] = state.get("count", 0) + 1
            return {"count": state["count"]}

        machine = StateMachine(WorkflowState)
        entry = EntryPoint()
        step = Step("increment", increment)
        termination = Termination()
        machine.add_steps([entry, step, termination])
        machine.connect(entry, step)
        machine.connect(step, termination)

        run = machine.run({"count": 0})
        self.assertEqual(run.get_final_state()["count"], 1)
        self.assertEqual(len(run.snapshots), 2)

    def test_state_machine_raises_for_missing_schema_fields(self):
        machine = StateMachine(dict)
        entry = EntryPoint()
        machine.add_steps([entry])
        machine.connect(entry, entry)

        with self.assertRaises(ValueError):
            machine.run({})

    def test_agent_tool_step_executes_matching_tool(self):
        calls = []

        def echo(value: str) -> str:
            calls.append(value)
            return f"done:{value}"

        tool = Tool(echo, name="echo")
        agent = Agent(model_name="test", instructions="test", tools=[tool])
        tool_call = SimpleNamespace(
            id="call-1",
            function=SimpleNamespace(name="echo", arguments=json.dumps({"value": "hi"})),
        )
        state = {
            "messages": ["existing"],
            "current_tool_calls": [tool_call],
            "session_id": "s1",
            "tool_iterations": 0,
            "total_tokens": 0,
        }

        result = agent._tool_step(state)
        self.assertEqual(calls, ["hi"])
        self.assertEqual(result["current_tool_calls"], None)
        self.assertTrue(any("done:hi" in getattr(msg, "content", "") for msg in result["messages"] if hasattr(msg, "content")))

    def test_agent_tool_step_ignores_unknown_tool(self):
        tool = Tool(lambda value: value, name="echo")
        agent = Agent(model_name="test", instructions="test", tools=[tool])
        tool_call = SimpleNamespace(
            id="call-1",
            function=SimpleNamespace(name="missing", arguments=json.dumps({"value": "hi"})),
        )
        state = {
            "messages": ["existing"],
            "current_tool_calls": [tool_call],
            "session_id": "s1",
            "tool_iterations": 0,
            "total_tokens": 0,
        }

        result = agent._tool_step(state)
        self.assertEqual(result["messages"], ["existing"])
        self.assertEqual(result["current_tool_calls"], None)

    def test_agent_invoke_creates_run_and_saves_history(self):
        class FakeLLM:
            def __init__(self, *args, **kwargs):
                self.args = args
                self.kwargs = kwargs

            def invoke(self, messages, response_format=None):
                return AIMessage(content="done", tool_calls=None, token_usage=TokenUsage(total_tokens=3))

        with patch("lib.agents.LLM", FakeLLM):
            agent = Agent(model_name="test", instructions="system prompt")
            run = agent.invoke("hello")

        self.assertTrue(run.snapshots)
        final_state = run.get_final_state()
        self.assertTrue(any(getattr(message, "content", None) == "hello" for message in final_state["messages"]))
        self.assertEqual(final_state["total_tokens"], 3)
        self.assertEqual(agent.get_session_runs()[0].run_id, run.run_id)

    def test_agent_invoke_stops_when_iteration_limit_is_reached(self):
        agent = Agent(model_name="test", instructions="system prompt", tools=[Tool(lambda value: value, name="echo")], max_tool_iterations=0)

        class FakeLLM:
            def __init__(self, *args, **kwargs):
                pass

            def invoke(self, messages, response_format=None):
                return AIMessage(content="needs tool", token_usage=TokenUsage(total_tokens=1))

        with patch("lib.agents.LLM", FakeLLM):
            run = agent.invoke("hello")

        self.assertEqual(run.get_final_state()["tool_iterations"], 0)
        self.assertGreaterEqual(len(run.snapshots), 2)

    def test_pipeline_search_step_deduplicates_and_respects_limit(self):
        pipeline = ArticlePipeline(model="test")
        state = {
            "topic": "AI in medicine",
            "plan": ResearchPlan(topic="AI in medicine", angle="Impact", queries=[]),
            "max_sources": 2,
        }
        results = [
            Source(url="https://a.com", title="A", snippet="a"),
            Source(url="https://b.com", title="B", snippet="b"),
            Source(url="https://a.com", title="A duplicate", snippet="a"),
        ]

        with patch("agent.pipeline.web_search", return_value=results):
            updated = pipeline._search_step(state)

        self.assertEqual(len(updated["sources"]), 2)
        self.assertEqual([s.url for s in updated["sources"]], ["https://a.com", "https://b.com"])

    def test_pipeline_search_step_records_error_when_search_fails(self):
        pipeline = ArticlePipeline(model="test")
        state = {
            "topic": "AI in medicine",
            "plan": ResearchPlan(topic="AI in medicine", angle="Impact", queries=[]),
            "max_sources": 2,
            "errors": [],
        }

        with patch("agent.pipeline.web_search", side_effect=RuntimeError("boom")):
            updated = pipeline._search_step(state)

        self.assertEqual(updated["sources"], [])
        self.assertTrue(state["errors"])
        self.assertIn("Search failed", state["errors"][0])


if __name__ == "__main__":
    unittest.main()
