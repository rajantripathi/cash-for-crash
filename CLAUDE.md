# CLAUDE.md - Ghost Network Project Guide

**For AI models continuing development on this project.**

---

## Project Goal

Ghost Network is a **graph-based insurance fraud detection system** that uses:
- **Graph Neural Networks (GNNs)** for network-aware fraud scoring
- **RAG (Retrieval-Augmented Generation)** for explainable AI decisions
- **Multi-agent systems** for automated investigation workflows
- **Privacy-first design** for GDPR/CCPA compliance

**Target Users:** SIU Investigators, Claims Adjusters
**Business Model:** Managed service sold through AI infrastructure partnership
**Success Metric:** +20% fraud detection improvement vs. baseline

---

## Tech Stack

### Core Technologies
```
AI/ML:
├── PyTorch Geometric (torch-geometric) - GNN implementation
├── GraphSAGE/GAT - Graph neural network architectures
├── scikit-learn - Traditional ML utilities
└── sentence-transformers - Embeddings for RAG

Graph & Storage:
├── Neo4j - Graph database for persistence
├── NetworkX - Graph algorithms and analysis
├── PostgreSQL - Relational data storage
├── Redis - Caching layer
└── ChromaDB/Weaviate - Vector database for RAG

API & Services:
├── FastAPI - REST API framework
├── Uvicorn - ASGI server
├── Docker Compose - Container orchestration
└── WebSocket - Real-time updates

Multi-Agent & RAG:
├── LangGraph - Agent orchestration
├── LangChain - LLM integration
├── OpenAI GPT-4 / Local Llama 3 - LLM options
└── Pydantic - Data validation

Frontend (TODO):
├── React - UI framework
├── Viz.js / D3.js - Network visualization
└── Vite - Build tool
```

---

## Coding Conventions

### Python Style
- **Formatter:** Black (24.1.0+)
- **Linter:** Ruff (0.2.0+)
- **Type Checking:** mypy (strict mode)
- **Docstrings:** Google style with `Args:`, `Returns:`, `Raises:` sections

### File Organization
```
backend/
├── api/          # FastAPI routes and schemas
├── core/         # GNN models, graph builder, feature extraction
├── agents/       # LangGraph multi-agent system
├── rag/          # Vector store and LLM explanation
└── data/         # Schema definitions, data loaders
```

### Naming Conventions
- **Classes:** `PascalCase` (e.g., `GraphBuilder`, `FraudModel`)
- **Functions/Variables:** `snake_case` (e.g., `add_claim`, `fraud_probability`)
- **Constants:** `UPPER_SNAKE_CASE` (e.g., `MAX_GRAPH_SIZE`)
- **Private:** `_leading_underscore` (e.g., `_shop_similarity`)

### Import Order
```python
# 1. Standard library
import os
from typing import Dict, List

# 2. Third-party
import torch
import networkx as nx
from fastapi import FastAPI

# 3. Local imports
from backend.data.schema import NodeType, EdgeType
from backend.core.graph_builder import HeterogeneousGraph
```

---

## Architectural Rules

### 1. Privacy-First Design
**All PII must be hashed or anonymized:**
```python
from backend.data.schema import hash_sensitive_value

# Good - anonymized
driver_id = hash_sensitive_value(driver_data["license_number"])

# Bad - raw PII
driver_id = driver_data["license_number"]
```

**Location data uses geohash (precision 6 = ~0.6km):**
```python
from backend.data.schema import geohash_encode
geohash = geohash_encode(lat, lon, precision=6)
```

### 2. Graph Construction Order
```python
# 1. Create GraphBuilder instance
builder = GraphBuilder(enable_implicit_links=True)

# 2. Add all claims first
for claim in claims:
    builder.add_claim(claim)

# 3. Generate implicit links AFTER all nodes added
builder.generate_implicit_links()

# 4. Access graph
graph = builder.graph
```

### 3. Node Type Usage
```python
from backend.data.schema import NodeType

# Always use enum, not strings
node_type = NodeType.CLAIM  # ✓
node_type = "claim"         # ✗
```

### 4. Error Handling
```python
# Log but continue on individual claim failures
try:
    builder.add_claim(claim)
except Exception as e:
    logger.error(f"Error adding claim {claim.get('claim_id')}: {e}")
    # Continue processing other claims
```

### 5. Configuration via Environment
```python
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    GNN_HIDDEN_DIM: int = 128
    NEO4J_URI: str
    # All config in .env, never hardcode
```

---

## Agent/Module Interactions

### Data Flow for Claim Scoring

```
┌─────────────────────────────────────────────────────────────┐
│  1. API receives claim POST /api/v1/claims/score            │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│  2. GraphBuilder.add_claim() - Add claim to graph           │
│     └── Creates nodes: Claim, Driver, Vehicle, Location...  │
│     └── Creates edges: FILED_BY, INVOLVED, OCCURRED_AT...   │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│  3. GraphBuilder.generate_implicit_links()                 │
│     └── Similarity-based links between shops, locations     │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│  4. GraphFeatureExtractor.extract_all_features()           │
│     └── Centrality, community structure, cycles             │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│  5. GNNWrapper.predict() - Run GNN model                   │
│     └── GraphSAGE/GAT forward pass                          │
│     └── Returns fraud probability                           │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│  6. Multi-Agent Orchestrator (if fraud prob > threshold)   │
│     ├─ Network Analyst: Graph patterns                      │
│     ├─ Pattern Matcher: Historical comparison               │
│     ├─ Evidence Gatherer: Document collection               │
│     └─ Report Generator: Investigation dossier              │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│  7. RAG System generates explanation                        │
│     └── Vector DB retrieval of similar historical cases     │
│     └── LLM generates human-readable explanation            │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│  8. Return response: fraud_score + explanation + network    │
└─────────────────────────────────────────────────────────────┘
```

### Module Dependencies

```python
# graph_builder.py - No dependencies on other backend modules
from backend.data.schema import NodeType, EdgeType  # OK

# gnn_model.py - Can use schema, graph_builder
from backend.data.schema import NodeType
from backend.core.graph_builder import HeterogeneousGraph

# feature_extractor.py - Uses graph_builder
from backend.core.graph_builder import HeterogeneousGraph
from backend.data.schema import NodeType

# Agents can use all core modules
from backend.core.graph_builder import GraphBuilder
from backend.core.gnn_model import GNNWrapper
from backend.core.feature_extractor import GraphFeatureExtractor
from backend.rag.explainer import RAGExplainer

# API routes orchestrate everything
from backend.core.graph_builder import GraphBuilder
from backend.core.gnn_model import GNNWrapper
from backend.agents.orchestrator import AgentOrchestrator
```

---

## Environment Variables

**Required for development:**
```bash
# Copy template
cp .env.example .env

# Minimum required variables:
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=ghost123
OPENAI_API_KEY=sk-...  # Or use local LLM
```

**Full config reference:** See `.env.example`

---

## Testing Strategy

```bash
# Unit tests - test individual modules in isolation
pytest tests/test_graph_builder.py -v
pytest tests/test_gnn.py -v

# Integration tests - test module interactions
pytest tests/integration/test_claim_scoring.py -v

# Coverage
pytest --cov=backend --cov-report=html
```

**Test file naming:** `test_<module_name>.py`

---

## Common Tasks

### Add a new feature to the schema
```python
# 1. Add to appropriate dataclass in backend/data/schema.py
@dataclass
class ClaimNode:
    new_feature: float = 0.0

# 2. Update to_dict() method
def to_dict(self) -> Dict[str, Any]:
    return {..., "new_feature": self.new_feature}
```

### Add a new edge type
```python
# 1. Add to EdgeType enum in backend/data/schema.py
class EdgeType(str, Enum):
    NEW_EDGE = "new_edge"

# 2. Update graph_builder.py to create these edges
builder.graph.add_edge(
    source_id, target_id,
    NodeType.SOURCE, NodeType.TARGET,
    EdgeType.NEW_EDGE
)
```

### Add a new GNN model
```python
# 1. Add to backend/core/gnn_model.py
class NewGNNModel(nn.Module):
    def __init__(self, ...):
        # Define layers
    def forward(self, x, edge_index):
        # Forward pass
        return predictions

# 2. Update GNNWrapper to support new model
```

---

## Important Notes

1. **Real-time performance target:** <500ms per claim
2. **Memory constraint:** <8GB for 1M edge graph
3. **GNN model choice:** Use GraphSAGE by default, GAT for attention-based analysis
4. **Privacy:** Never store raw PII - always hash first
5. **Graph size:** Monitor and prune graph if approaching MAX_GRAPH_SIZE
6. **Batch processing:** Use NeighborLoader for large graphs

---

## Files to Modify First

When continuing development, focus on:

1. **`backend/core/feature_extractor.py`** - Incomplete, needs implementation
2. **`backend/core/scorer.py`** - Not created yet
3. **`backend/rag/`** - Entire directory needs implementation
4. **`backend/agents/`** - Entire directory needs implementation
5. **`backend/api/main.py`** - FastAPI entry point
6. **`backend/api/routes/claims.py`** - Claim scoring endpoint

See `context/current_state.md` for detailed status.
