"""
Unit tests for Enterprise Agentic AI Pipeline
Run: pytest tests/ -v
"""

import pytest
from unittest.mock import MagicMock, patch


# ── Fixtures ──────────────────────────────────────────────────────────────────
@pytest.fixture
def mock_llm_response():
    """Mock LLM response object."""
    mock = MagicMock()
    mock.content = "1. Research the topic\n2. Analyse findings\n3. Write report"
    return mock


@pytest.fixture
def base_state():
    """Base agent state for testing."""
    return {
        "task": "Analyse the impact of AI on enterprise productivity",
        "subtasks": [],
        "research": "",
        "analysis": "",
        "final_output": "",
        "validation_passed": False,
        "iteration": 0,
        "errors": [],
        "metadata": {},
    }


@pytest.fixture
def populated_state(base_state):
    """State with all fields populated."""
    return {
        **base_state,
        "subtasks": ["1. Research AI tools", "2. Analyse costs", "3. Measure impact"],
        "research": "AI tools have shown 30% productivity gains in studies...",
        "analysis": "Key insights: 1. Cost reduction 2. Time savings 3. Risk factors",
        "final_output": "Executive Summary: AI significantly improves productivity...",
    }


# ── State Tests ───────────────────────────────────────────────────────────────
class TestAgentState:
    def test_base_state_fields(self, base_state):
        assert base_state['task'] != ""
        assert base_state['subtasks'] == []
        assert base_state['iteration'] == 0
        assert base_state['errors'] == []
        assert base_state['validation_passed'] is False

    def test_populated_state_has_content(self, populated_state):
        assert len(populated_state['subtasks']) == 3
        assert len(populated_state['research']) > 0
        assert len(populated_state['analysis']) > 0
        assert len(populated_state['final_output']) > 0


# ── Routing Tests ─────────────────────────────────────────────────────────────
class TestRoutingLogic:
    def test_routes_to_end_when_passed(self, populated_state):
        with patch("src.agents.mlflow"):
            from src.agents import should_retry
            populated_state['validation_passed'] = True
            result = should_retry(populated_state)
            assert result == "end"

    def test_routes_to_retry_when_failed_iteration_0(self, populated_state):
        with patch("src.agents.mlflow"):
            from src.agents import should_retry
            populated_state['validation_passed'] = False
            populated_state['iteration'] = 0
            result = should_retry(populated_state)
            assert result == "retry"
            assert populated_state['iteration'] == 1

    def test_routes_to_end_when_max_retries(self, populated_state):
        with patch("src.agents.mlflow"):
            from src.agents import should_retry
            populated_state['validation_passed'] = False
            populated_state['iteration'] = 2
            result = should_retry(populated_state)
            assert result == "end"


# ── Agent Node Tests ──────────────────────────────────────────────────────────
class TestPlannerAgent:
    def test_planner_populates_subtasks(self, base_state, mock_llm_response):
        with patch("src.agents.get_llm") as mock_get_llm, \
             patch("src.agents.mlflow"):
            mock_llm = MagicMock()
            mock_llm.invoke.return_value = mock_llm_response
            mock_get_llm.return_value = mock_llm

            from src.agents import planner_agent
            result = planner_agent(base_state)

            assert len(result['subtasks']) > 0
            assert 'planner_latency_ms' in result['metadata']

    def test_planner_extracts_numbered_items(self, base_state):
        mock_resp = MagicMock()
        mock_resp.content = "1. First task\n2. Second task\n3. Third task\nSome other text"

        with patch("src.agents.get_llm") as mock_get_llm, \
             patch("src.agents.mlflow"):
            mock_llm = MagicMock()
            mock_llm.invoke.return_value = mock_resp
            mock_get_llm.return_value = mock_llm

            from src.agents import planner_agent
            result = planner_agent(base_state)
            assert len(result['subtasks']) == 3


class TestGuardrailAgent:
    def test_guardrail_passes_on_pass_response(self, populated_state):
        mock_resp = MagicMock()
        mock_resp.content = "PASS - All criteria met, output is safe and complete."

        with patch("src.agents.get_llm") as mock_get_llm, \
             patch("src.agents.mlflow"):
            mock_llm = MagicMock()
            mock_llm.invoke.return_value = mock_resp
            mock_get_llm.return_value = mock_llm

            from src.agents import guardrail_agent
            result = guardrail_agent(populated_state)
            assert result['validation_passed'] is True
            assert len(result['errors']) == 0

    def test_guardrail_fails_on_fail_response(self, populated_state):
        mock_resp = MagicMock()
        mock_resp.content = "FAIL - Output contains unsubstantiated claims."

        with patch("src.agents.get_llm") as mock_get_llm, \
             patch("src.agents.mlflow"):
            mock_llm = MagicMock()
            mock_llm.invoke.return_value = mock_resp
            mock_get_llm.return_value = mock_llm

            from src.agents import guardrail_agent
            result = guardrail_agent(populated_state)
            assert result['validation_passed'] is False
            assert len(result['errors']) == 1


# ── Pipeline Tests ────────────────────────────────────────────────────────────
class TestEnterpriseAgentPipeline:
    def test_pipeline_initialises(self):
        with patch("src.agents.mlflow"), \
             patch("src.agents.build_agent_graph") as mock_graph:
            mock_graph.return_value.compile.return_value = MagicMock()
            from src.agents import EnterpriseAgentPipeline
            pipeline = EnterpriseAgentPipeline(model="gpt-4o-mini")
            assert pipeline.model == "gpt-4o-mini"

    def test_pipeline_run_returns_required_keys(self):
        mock_final_state = {
            "task": "test task",
            "subtasks": ["subtask 1", "subtask 2"],
            "research": "research content",
            "analysis": "analysis content",
            "final_output": "final output content",
            "validation_passed": True,
            "iteration": 0,
            "errors": [],
            "metadata": {
                "planner_latency_ms": 100,
                "research_latency_ms": 200,
                "analyst_latency_ms": 150,
                "writer_latency_ms": 300,
                "guardrail_latency_ms": 80,
            },
        }

        with patch("src.agents.mlflow"), \
             patch("src.agents.build_agent_graph") as mock_graph:
            mock_app = MagicMock()
            mock_app.invoke.return_value = mock_final_state
            mock_graph.return_value.compile.return_value = mock_app

            from src.agents import EnterpriseAgentPipeline
            pipeline = EnterpriseAgentPipeline()
            result = pipeline.run("test task")

            assert "final_output" in result
            assert "subtasks" in result
            assert "validation_passed" in result
            assert "metadata" in result
            assert "total_latency_ms" in result['metadata']
