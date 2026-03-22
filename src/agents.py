"""
Enterprise Agentic AI Workflow - Sudheer Reddy Koki
LangGraph + OpenAI + MLflow

Multi-agent system mirroring production agentic AI work at MetLife:
- Planner Agent   : breaks user task into subtasks
- Research Agent  : retrieves and summarises relevant information
- Analyst Agent   : analyses data and generates insights
- Writer Agent    : produces final structured output
- Guardrail Agent : validates output for safety and accuracy

Graph orchestration via LangGraph with state management.
Experiment tracking via MLflow.
"""

import time
import logging
from typing import TypedDict, List
from datetime import datetime

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
import mlflow

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ── Agent State ───────────────────────────────────────────────────────────────
class AgentState(TypedDict):
    task: str
    subtasks: List[str]
    research: str
    analysis: str
    final_output: str
    validation_passed: bool
    iteration: int
    errors: List[str]
    metadata: dict


# ── LLM ──────────────────────────────────────────────────────────────────────
def get_llm(model: str = "gpt-4o-mini", temperature: float = 0.1) -> ChatOpenAI:
    return ChatOpenAI(model=model, temperature=temperature, max_tokens=1024)


# ── Agent Nodes ───────────────────────────────────────────────────────────────
def planner_agent(state: AgentState) -> AgentState:
    """Breaks the user task into clear subtasks."""
    logger.info("Planner Agent running...")
    llm = get_llm(temperature=0.1)
    prompt = ChatPromptTemplate.from_messages([
        SystemMessage(content="""You are an expert task planner for an enterprise AI system.
Break down the given task into 3-5 clear, actionable subtasks.
Format as a numbered list. Be specific and concise."""),
        HumanMessage(content=f"Task: {state['task']}")
    ])
    start = time.time()
    response = llm.invoke(prompt.format_messages())
    latency = time.time() - start
    subtasks = [
        line.strip() for line in response.content.split('\n')
        if line.strip() and line.strip()[0].isdigit()
    ]
    state['subtasks'] = subtasks
    state['metadata']['planner_latency_ms'] = round(latency * 1000, 1)
    logger.info("Planner created %d subtasks in %.0fms", len(subtasks), latency * 1000)
    return state


def research_agent(state: AgentState) -> AgentState:
    """Researches and retrieves information for each subtask."""
    logger.info("Research Agent running...")
    llm = get_llm(temperature=0.2)
    subtasks_text = "\n".join(state['subtasks'])
    prompt = ChatPromptTemplate.from_messages([
        SystemMessage(content="""You are an expert research agent for an enterprise AI system.
Given subtasks, provide detailed research findings for each.
Structure your response clearly with findings per subtask."""),
        HumanMessage(content=f"""Original Task: {state['task']}

Subtasks:
{subtasks_text}

Provide comprehensive research findings:""")
    ])
    start = time.time()
    response = llm.invoke(prompt.format_messages())
    latency = time.time() - start
    state['research'] = response.content
    state['metadata']['research_latency_ms'] = round(latency * 1000, 1)
    logger.info("Research Agent completed in %.0fms", latency * 1000)
    return state


def analyst_agent(state: AgentState) -> AgentState:
    """Analyses research findings and generates structured insights."""
    logger.info("Analyst Agent running...")
    llm = get_llm(temperature=0.1)
    prompt = ChatPromptTemplate.from_messages([
        SystemMessage(content="""You are an expert data analyst for an enterprise AI system.
Analyse the research findings and generate:
1. Key insights (3-5 bullet points)
2. Risks or limitations identified
3. Recommended actions
Be precise, data-driven, and actionable."""),
        HumanMessage(content=f"""Task: {state['task']}

Research Findings:
{state['research']}

Provide structured analysis:""")
    ])
    start = time.time()
    response = llm.invoke(prompt.format_messages())
    latency = time.time() - start
    state['analysis'] = response.content
    state['metadata']['analyst_latency_ms'] = round(latency * 1000, 1)
    logger.info("Analyst Agent completed in %.0fms", latency * 1000)
    return state


def writer_agent(state: AgentState) -> AgentState:
    """Produces the final structured output."""
    logger.info("Writer Agent running...")
    llm = get_llm(temperature=0.3)
    prompt = ChatPromptTemplate.from_messages([
        SystemMessage(content="""You are an expert technical writer for an enterprise AI system.
Synthesise all inputs into a clear, professional final report.
Structure: Executive Summary -> Key Findings -> Analysis -> Recommendations -> Next Steps.
Be concise, professional, and actionable."""),
        HumanMessage(content=f"""Task: {state['task']}

Subtasks completed:
{chr(10).join(state['subtasks'])}

Research:
{state['research']}

Analysis:
{state['analysis']}

Write the final structured report:""")
    ])
    start = time.time()
    response = llm.invoke(prompt.format_messages())
    latency = time.time() - start
    state['final_output'] = response.content
    state['metadata']['writer_latency_ms'] = round(latency * 1000, 1)
    logger.info("Writer Agent completed in %.0fms", latency * 1000)
    return state


def guardrail_agent(state: AgentState) -> AgentState:
    """Validates final output for safety, accuracy, and completeness."""
    logger.info("Guardrail Agent running...")
    llm = get_llm(temperature=0.0)
    prompt = ChatPromptTemplate.from_messages([
        SystemMessage(content="""You are a guardrail validation agent for an enterprise AI system.
Validate the final output against:
1. SAFETY: No harmful, biased, or inappropriate content
2. ACCURACY: Claims consistent with research provided
3. COMPLETENESS: All subtasks addressed
4. CLARITY: Output is clear and professional

Respond ONLY with: PASS or FAIL followed by a brief reason.
Example: PASS - All criteria met, output is safe and complete.
Example: FAIL - Output contains unsubstantiated claims."""),
        HumanMessage(content=f"""Task: {state['task']}

Final Output:
{state['final_output']}

Validation result:""")
    ])
    start = time.time()
    response = llm.invoke(prompt.format_messages())
    latency = time.time() - start
    passed = response.content.strip().upper().startswith("PASS")
    state['validation_passed'] = passed
    state['metadata']['guardrail_latency_ms'] = round(latency * 1000, 1)
    state['metadata']['guardrail_result'] = response.content
    if passed:
        logger.info("Guardrail PASSED in %.0fms", latency * 1000)
    else:
        logger.warning("Guardrail FAILED: %s", response.content)
        state['errors'].append(f"Guardrail failed: {response.content}")
    return state


# ── Routing ───────────────────────────────────────────────────────────────────
def should_retry(state: AgentState) -> str:
    """Retry writer if guardrail fails (max 2 retries)."""
    if state['validation_passed']:
        return "end"
    if state['iteration'] >= 2:
        logger.warning("Max retries reached. Returning best output.")
        return "end"
    state['iteration'] += 1
    return "retry"


# ── Graph ─────────────────────────────────────────────────────────────────────
def build_agent_graph() -> StateGraph:
    workflow = StateGraph(AgentState)
    workflow.add_node("planner",   planner_agent)
    workflow.add_node("research",  research_agent)
    workflow.add_node("analyst",   analyst_agent)
    workflow.add_node("writer",    writer_agent)
    workflow.add_node("guardrail", guardrail_agent)
    workflow.set_entry_point("planner")
    workflow.add_edge("planner",  "research")
    workflow.add_edge("research", "analyst")
    workflow.add_edge("analyst",  "writer")
    workflow.add_edge("writer",   "guardrail")
    workflow.add_conditional_edges(
        "guardrail",
        should_retry,
        {"end": END, "retry": "writer"},
    )
    return workflow


# ── Pipeline ──────────────────────────────────────────────────────────────────
class EnterpriseAgentPipeline:
    """
    Production multi-agent pipeline:
    - LangGraph state machine orchestration
    - 5-agent workflow: Planner -> Research -> Analyst -> Writer -> Guardrail
    - Auto-retry on guardrail failure (max 2 retries)
    - MLflow tracking for all agents
    - Memory checkpointing via LangGraph MemorySaver
    """

    def __init__(self, model: str = "gpt-4o-mini"):
        self.model = model
        self.memory = MemorySaver()
        self.app = build_agent_graph().compile(checkpointer=self.memory)
        mlflow.set_experiment("enterprise-agentic-ai")
        logger.info("Agent Pipeline initialised | model=%s", model)

    def run(self, task: str, thread_id: str = "default") -> dict:
        """Run the full multi-agent pipeline. Returns final state with metadata."""
        initial_state: AgentState = {
            "task": task,
            "subtasks": [],
            "research": "",
            "analysis": "",
            "final_output": "",
            "validation_passed": False,
            "iteration": 0,
            "errors": [],
            "metadata": {"start_time": datetime.utcnow().isoformat()},
        }
        config = {"configurable": {"thread_id": thread_id}}
        total_start = time.time()

        with mlflow.start_run(run_name=f"agent-run-{thread_id}"):
            mlflow.log_param("model", self.model)
            mlflow.log_param("task_length", len(task))
            mlflow.log_text(task, "task.txt")

            final_state = self.app.invoke(initial_state, config=config)

            total_latency = (time.time() - total_start) * 1000
            final_state['metadata']['total_latency_ms'] = round(total_latency, 1)

            mlflow.log_metrics({
                "total_latency_ms":     total_latency,
                "planner_latency_ms":   final_state['metadata'].get('planner_latency_ms', 0),
                "research_latency_ms":  final_state['metadata'].get('research_latency_ms', 0),
                "analyst_latency_ms":   final_state['metadata'].get('analyst_latency_ms', 0),
                "writer_latency_ms":    final_state['metadata'].get('writer_latency_ms', 0),
                "guardrail_latency_ms": final_state['metadata'].get('guardrail_latency_ms', 0),
                "validation_passed":    int(final_state['validation_passed']),
                "num_subtasks":         len(final_state['subtasks']),
                "num_errors":           len(final_state['errors']),
            })
            mlflow.log_text(final_state['final_output'], "final_output.txt")

        logger.info(
            "Pipeline complete | total=%.0fms | validation=%s | subtasks=%d",
            total_latency, final_state['validation_passed'], len(final_state['subtasks']),
        )
        return final_state
