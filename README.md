# GeoAgent-RAG: Research-Grade 3D Scene Graph Reasoning

![Research Header](https://img.shields.io/badge/Status-Research--Grade-blueviolet)
![Architecture](https://img.shields.io/badge/Architecture-LangGraph--Orchestrated-orange)
![LLM](https://img.shields.io/badge/LLM-GPT--4o--Enabled-green)

**GeoAgent-RAG** is a high-fidelity agentic pipeline for 3D spatial reasoning over scene graphs. It transforms raw perception data (ScanNet, RGB-D) into actionable spatial intelligence using a novel combination of **STaR**, **RLVR**, and **PRM** reasoning architectures.

---

## 🗺️ System Flowchart

The following diagram illustrates the end-to-end data flow from raw 3D perception to the final verified agentic response.

```mermaid
graph TD
    %% Perception Layer
    subgraph "1. Perception Layer (3D Lifting)"
        A[Raw Input: PLY/RGB] --> B[GroundingDINO]
        A --> C[ZoeDepth / Depth-Anything]
        B --> D[SAM Instance Segmentation]
        D --> E[3D Point Cloud Lifting]
    end

    %% Scene Graph Layer
    subgraph "2. Spatial Scene Graph"
        E --> F[Object Extraction]
        F --> G[Centroid/BBox Calculation]
        G --> H{Spatial Relation Engine}
        H -- "left_of, right_of" --> I[nx.MultiDiGraph]
        H -- "above, below" --> I
        H -- "near, overlapping" --> I
    end

    %% Agentic Reasoning Layer
    subgraph "3. Agentic Pipeline (LangGraph)"
        I --> J[Decomposer]
        J --> K[Spatial Parser]
        K --> L[Graph-RAG Retriever]
        L --> M[Counterfactual Handler]
        M --> N{STaR Reasoner ⭐}
        N --> O[PRM Step-Level Scorer 📊]
        O --> P[Beam Search Engine 🔦]
        P --> Q[5-Check Verifier ✅]
    end

    %% Feedback & Output
    subgraph "4. Outcome & RLVR"
        Q -- "Revision Required" --> R[Self-Revision Loop ↻]
        R --> N
        Q -- "Verified" --> S[Final Answer Dashboard]
        S --> T[ORM Verifiable Reward Signal]
    end

    %% Styling
    style A fill:#f9f,stroke:#333Internal
    style I fill:#bbf,stroke:#333,stroke-width:4px
    style N fill:#dfd,stroke:#333
    style Q fill:#fdb,stroke:#333
```

---

## 🔬 Research Deep-Dives

### 1. ⭐ STaR (Self-Taught Reasoner)
The system leverages the **STaR** (Zelikman et al., 2022) approach to bootstrap its own reasoning capabilities. 
- **Rationale Generation**: The system generates $K=8$ diverse reasoning paths for every complex spatial query.
- **Filtering**: Only rationales that lead to the visually-verifiable ground truth in the 3D scene graph are retained.
- **Bootstrapping**: These successful paths form a high-quality dataset for self-improvement.

### 2. 📊 PRM (Process Reward Model)
Unlike traditional "Outcome-Only" rewards, GeoAgent-RAG evaluates its reasoning **step-by-step**:
- **Grounded**: Does the step cite real object IDs from the current scene? (Scale 0-3)
- **Logical**: Does the inference follow from the previously cited facts? (Scale 0-2)
- **Progressive**: Does the step bring the model closer to the target object? (Scale 0-2)

### 3. 🔦 PRM-Guided Beam Search
We replace standard Graph traversals with a **steerable beam search**:
- **Exploration**: At each node, the model explores potential neighbors.
- **Pruning**: Each expansion is immediately scored by the PRM. Paths with low "Spatial Grounding" scores are discarded before completion.
- **Result**: Significant reduction in hallucinated spatial relations.

### 4. ✅ RLVR (Reinforcement Learning with Verifiable Rewards)
The project utilizes the **3D Scene Graph** as a deterministic oracle.
- **Deterministic ORM**: Rewards are not based on "LLM gut feeling" but on physical adjacency, intersection, and coordinates.
- **Ground Truth**: If the model claims an object is "left of the sofa," the system verifies this against the physical bounding boxes in the database.

### 5. 🛡️ 5-Check Verifier Logic
The `VerifierAgent` ensures that no hallucinated or ungrounded responses reach the user:
1. **Node Check**: Does the predicted answer exist in the current scene's node list?
2. **Path Check**: Is there a valid graph traversal path from the seed object to the answer?
3. **Relation Check**: Does the target relation (e.g., `near`) exist in the graph between the answer and its context?
4. **PRM Gate**: Does the average step score exceed the research threshold (default: `0.6`)?
5. **Reward Gate**: Is the combined ORM + PRM total reward sufficient for a "Verified" status?

---

## 📈 Reward Metrics

The system computes a composite reward $R$ for every reasoning trace:

$$R = \omega_{prm} \cdot \bar{S}_{step} + \omega_{orm} \cdot O_{verified} + \omega_{path} \cdot C_{path}$$

*   $\bar{S}_{step}$: Mean PRM score across all reasoning steps.
*   $O_{verified}$: Binary outcome reward from the Graph Oracle.
*   $C_{path}$: Consistency score based on Graph shortest-path distance.

---

## 🛠️ Technical Stack

| Layer | Technologies |
| :--- | :--- |
| **Brain** | LangGraph, OpenAI GPT-4o |
| **Perception** | GroundingDINO, ZoeDepth, Segment Anything (SAM) |
| **Graph Logic** | NetworkX, PyYAML |
| **Frontend** | Next.js 15, Tailwind CSS, Three.js/SVG Canvas |
| **Data** | ScanNet (Metric 3D), ScanRefer |

---

## 🚦 Features

- [x] **8-Agent Pipeline**: Dedicated nodes for Decomposition, Parsing, and Verification.
- [x] **Counterfactual Logic**: "Graph surgery" to answer hypothetical scenarios (e.g., "What if the table was removed?").
- [x] **Interactive Dashboard**: Real-time visualization of the reasoning process and reward signals.
- [x] **Spatial Hybrid RAG**: Retrieval matching based on semantic embeddings, spatial constraints, and graph distance.
- [x] **Metric Depth Accuracy**: Real-world scale (meters) for precise proximity detection.

---

## ⚙️ Configuration & Setup

### Environment
1. Clone the repository to the target directory.
2. Configure `configs/config.yaml` with your `openai_api_key`.
3. Install Python dependencies: `pip install -r requirements.txt`.

### Dashboard Execution
```bash
cd frontend
npm install
npm run dev
```

### Perception Pipeline
Run `python src/perception/pipeline.py` to lift 2D imagery into the 3D scene graph automatically.

---

## 📧 Contact & Citation
This project was developed as part of **AMS691**. 
For research queries regarding the PRM rubric or STaR iteration dataset, please contact the repository owner.
