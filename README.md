# GeoAgent-RAG: Research-Grade 3D Scene Graph Reasoning

[![Research-Grade](https://img.shields.io/badge/Status-Research--Grade-blueviolet)](#)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

GeoAgent-RAG is a state-of-the-art agentic pipeline designed for high-fidelity 3D spatial reasoning over complex indoor environments. It integrates advanced computer vision, metric depth estimation, and a novel reasoning architecture that combines **STaR**, **RLVR**, and **PRM** to achieve provably grounded and verifiable spatial intelligence.

---

## 🔬 Research Foundations

This project implements a multi-stage pipeline based on several high-impact research areas:

1.  **Perception-to-Graph Construction**:
    *   **Open-Vocabulary Detection**: Leveraging **GroundingDINO** for zero-shot object identification.
    *   **Metric Depth Estimation**: Utilizing **ZoeDepth** to obtain absolute scale (m) for deterministic spatial calculations.
    *   **Instance Segmentation**: **SAM (Segment Anything)** for precise mask-level depth pooling.
2.  **STaR (Self-Taught Reasoner)**:
    *   Inspired by *Zelikman et al. (2022)*, the system generates candidate rationales and filters them based on graph-verifiable correctness to iteratively improve its reasoning traces.
3.  **RLVR (Reinforcement Learning with Verifiable Rewards)**:
    *   Utilizes the 3D scene graph as a **deterministic oracle**. Rewards are computed programmatically (ORM) and at the process level (PRM), ensuring the model cannot "cheat" or hallucinate.
4.  **PRM (Process Reward Model)**:
    *   Implements step-by-step verification (*Lightman et al., 2023*) using a multi-dimensional rubric: **Grounded**, **Logical**, and **Progressive**.
5.  **GoT (Graph-of-Thought) + Beam Search**:
    *   Replaces basic multi-hop traversal with **PRM-guided Beam Search**, where reasoning paths are pruned in real-time based on process scores.

---

## 🏗️ System Architecture

GeoAgent-RAG is orchestrated as a **LangGraph** multi-agent system, featuring a robust 8-stage pipeline:

### 1. Agentic Pipeline Layers
*   **Decomposer**: Breaks complex queries into atomic spatial sub-questions.
*   **Spatial Parser**: Extracts structured constraints (e.g., `left_of`, `near`) using semantic parsing.
*   **Retriever**: A hybrid scoring engine combining $\alpha \cdot \text{Semantic} + \beta \cdot \text{Spatial} + \gamma \cdot \text{Graph Distance}$.
*   **Counterfactual Agent**: Performs **graph surgery** to answer "what-if" removal scenarios.
*   **STaR Rationale Generator**: Generates diverse, chain-of-thought rationales.
*   **PRM Scorer**: Evaluates the quality of each reasoning step.
*   **Beam Search Engine**: Steers the reasoning path toward high-reward conclusions.
*   **Verifier**: A 5-point rigorous check ensuring the answer is grounded in physical 3D scene data.

---

## 🚀 Getting Started

### Prerequisites
*   Python 3.10+
*   Node.js 18+ (for Dashboard)
*   OpenAI API Key (GPT-4o and Embeddings)
*   CUDA-enabled GPU (Highly recommended for Perception)

### Installation
1.  **Clone and Setup**:
    ```bash
    git clone https://github.com/1216-dev/AMS691
    cd geoagent-rag
    pip install -r requirements.txt
    ```

2.  **Dashboard Setup**:
    ```bash
    cd frontend
    npm install
    npm run dev
    ```

3.  **Configuration**:
    Update `configs/config.yaml` with your `openai_api_key`.

---

## 🖥️ Interactive Dashboard

The project features a **high-fidelity research dashboard** that visualizes:
*   **3D Point Clouds**: Direct visualization of ScanNet scene data.
*   **Spatial Scene Graphs**: Nodes (by volume) and Labeled Spatial Edges (dynamic SVGs).
*   **Agent Trace**: Real-time visibility into the PRM scores, beam search expansions, and reward signals.
*   **Metric Panel**: High-level telemetry for Graph Density, Object Counts, and Pipeline Latency.

---

## 📝 Research & Contributions

### Novel Contributions
*   **Spatial PRM Rubric**: A specialized evaluation framework for spatial grounding in 3D graphs.
*   **Graph-as-Oracle RLVR**: A non-human loop reinforcement system using deterministic 3D geometry as the reward signal.
*   **Self-Revision with Critique**: A graph-integrated revision loop identifying physical inconsistencies and correcting them via targeted LLM critiquing.

---

## 📜 License
Project developed for AMS691. Code licensed under MIT.
