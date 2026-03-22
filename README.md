# 🤖 Enterprise Agentic AI Workflow

**Production-grade multi-agent pipeline** built with LangGraph, OpenAI, and MLflow.

> Built by **Sudheer Reddy Koki** — mirrors production agentic AI work at MetLife:
> *"Architected agentic AI workflows (LangGraph, AutoGen) enabling intelligent document search"*

[![Python](https://img.shields.io/badge/Python-3.11+-blue)](https://python.org)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.1-green)](https://langchain.com/langgraph)
[![OpenAI](https://img.shields.io/badge/OpenAI-GPT--4o--mini-orange)](https://openai.com)
[![MLflow](https://img.shields.io/badge/MLflow-2.13-red)](https://mlflow.org)

---

## 🏗️ Architecture

```
User Task
    │
    ▼
┌─────────────────┐
│  Planner Agent  │  Breaks task into 3-5 subtasks
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Research Agent  │  Gathers information per subtask
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Analyst Agent  │  Generates insights + recommendations
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Writer Agent   │  Produces structured final report
└────────┬────────┘
         │
         ▼
┌─────────────────┐     FAIL (max 2 retries)
│ Guardrail Agent │─────────────────────────► Writer Agent
└────────┬────────┘
         │ PASS
         ▼
   Final Output
```

## ✨ Features

| Feature | Implementation |
|---|---|
| Multi-agent orchestration | LangGraph `StateGraph` with typed state |
| 5 specialised agents | Planner, Research, Analyst, Writer, Guardrail |
| Auto-retry on failure | Guardrail routes back to Writer (max 2 retries) |
| Safety validation | Guardrail checks safety, accuracy, completeness |
| Experiment tracking | MLflow logs per-agent latency + validation results |
| Memory checkpointing | LangGraph `MemorySaver` for conversation threads |
| Interactive UI | Streamlit with real-time agent progress display |

## 🚀 Quick Start

```bash
git clone https://github.com/sudheer77-cloud/enterprise-agentic-ai.git
cd enterprise-agentic-ai
pip install -r requirements.txt
cp .env.example .env   # Add your OPENAI_API_KEY
streamlit run src/app.py
```

## 💻 Use the pipeline directly

```python
from src.agents import EnterpriseAgentPipeline

pipeline = EnterpriseAgentPipeline(model="gpt-4o-mini")
result = pipeline.run("Analyse the impact of AI on enterprise productivity")

print(result['final_output'])
print("Subtasks:", result['subtasks'])
print("Validation:", result['validation_passed'])
print(f"Total latency: {result['metadata']['total_latency_ms']:.0f}ms")
```

## 🧪 Testing
```bash
make test
```

## 📊 MLflow Tracking
```bash
make mlflow  # Open http://localhost:5000
```

## 👤 Author

**Sudheer Reddy Koki** — Senior AI/ML Engineer
[LinkedIn](https://linkedin.com/in/sudheerreddykoki) · [GitHub](https://github.com/sudheer77-cloud)

---
*Mirrors production agentic AI systems built at MetLife — LangGraph multi-agent workflows for enterprise document intelligence.*
