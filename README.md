# GeoAgent-RAG: Research-Grade 3D Spatial Reasoning Platform

[![Research Grade](https://img.shields.io/badge/Status-Research--Grade-blueviolet)](#)
[![Multi-Agent](https://img.shields.io/badge/Architecture-Multi--Agent-emerald)](#)
[![VRC-Graph](https://img.shields.io/badge/Reasoning-STaR%20%2B%20RLVR-orange)](#)

## 🌐 Overview

**GeoAgent-RAG** is an advanced agentic reasoning platform designed for high-fidelity spatial awareness and context-grounded visual question answering. Unlike traditional RAG systems that rely on 2D text-image embeddings, GeoAgent-RAG constructs a **3D Spatial Scene Graph** from visual perception and employs a multi-agent pipeline to reason over geometric relationships with verifiable rewards.

This platform implements state-of-the-art research paradigms, including **STaR** (Self-Taught Reasoner), **RLVR** (Reinforcement Learning with Verifiable Rewards), and **PRM** (Process Reward Model), to eliminate hallucination in spatial reasoning.

---

## 🔬 Research Foundations

### 1. STaR (Self-Taught Reasoner)
GeoAgent-RAG leverages the STaR framework (Zelikman et al., 2022) to bootstrap reasoning capabilities. The system generates multiple candidate rationales (Chain-of-Thought) for each spatial query, filters them based on correctness against the 3D scene oracle, and iteratively refines its internal logic.

### 2. RLVR (Reinforcement Learning with Verifiable Rewards)
Inspired by recent breakthroughs in reasoning models (e.g., DeepSeek-R1, 2025), our platform uses **Verifiable Rewards**. Instead of relying on subjective LLM evaluations (LLM-as-a-Judge), GeoAgent-RAG computes rewards based on deterministic graph traversals in the 3D scene representation.

### 3. PRM (Process Reward Model)
We implement a granular **Process Reward Model** (Lightman et al., 2023) to score every step of the reasoning chain. Each logic hop is evaluated against a tripartite rubric:
- **Groundedness**: Is the object referenced actually in the 3D scene?
- **Logic**: Does the spatial relation follow geometric principles?
- **Progression**: Does this step lead closer to the final answer?

---

## 🛠️ Architecture: The 8-Agent Pipeline

The platform operates through a coordinated multi-agent system orchestrated via **LangGraph**:

| Agent | Module | Research Objective |
| :--- | :--- | :--- |
| **VisionAgent** | Perception | Deep semantic extraction & object segmentation (YOLOv8 + SAM). |
| **DepthAgent** | Perception | Metric depth estimation via ZoeDepth for accurate Z-coordinate mapping. |
| **SceneGraphAgent** | Graph-RAG | Construction of the VRC (Visible-Relationship-Coordinate) Graph. |
| **DecomposerAgent** | Reasoning | Query transformation into atomic spatial constraints. |
| **ParserAgent** | Reasoning | Formalizing constraints into symbolic graph-lookup operations. |
| **RetrieverAgent** | Graph-RAG | N-hop subgraph extraction centered on query anchors. |
| **ReasoningAgent** | RLVR/STaR | Rationale generation guided by Process Reward signals. |
| **VerifierAgent** | ORM/RLVR | Final verification via the Outcome Reward Model (ORM). |

---

## 📊 High-Fidelity Scene Explorer

The platform features a custom-built **Scene Graph Explorer** (Phase 3) that allows researchers to:
- **Project Multimodal Views**: Toggle between `XY` (Top-down plan) and `XZ` (Elevation) projections.
- **Isolate Spatial Constraints**: Filter relations by type (e.g., `left_of`, `near`, `above`).
- **Inspect Metadata**: Deep-dive into 3D bounding box volumes, confidence scores, and relation types.
- **Curved Geometry**: Relations are visualized using direction-indicative Bézier curves to signify hierarchy.

---

## 🚀 Getting Started

### Prerequisites
- Python 3.10+
- Node.js 18+
- OpenAI API Key

### Installation

1. **Clone the Repository**
   ```bash
   git clone https://github.com/1216-dev/AMS691.git
   cd geoagent-rag
   ```

2. **Backend Setup**
   ```bash
   pip install -r requirements.txt
   export OPENAI_API_KEY=your_key_here
   python app.py
   ```

3. **Frontend Setup**
   ```bash
   cd frontend
   npm install
   npm run dev
   ```

### Running Experiments
To evaluate the STaR reasoning loop independently:
```bash
PYTHONPATH=. python scripts/test_pipeline.py
```

---

## 📖 Citation
If you use GeoAgent-RAG in your research, please cite the following foundations:
- Zelikman, E., et al. (2022). *STaR: Self-Taught Reasoner Bootstrapping Reasoning with Reasoning.*
- Lightman, H., et al. (2023). *Let's Verify Step by Step.* arXiv:2305.20050.
- DeepSeek-AI. (2025). *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning.*

---

## 🛡️ License
MIT License. Developed for **AMS691: Advanced Agentic Systems**.
