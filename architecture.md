# Architecture - Ghost Network System

**System architecture and component documentation.**

---

## System Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              USER INTERFACE LAYER                            │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐   │
│  │   React      │  │  Network     │  │   Risk       │  │    Chat      │   │
│  │  Dashboard   │  │Visualization │  │  Dashboard   │  │  Interface   │   │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘   │
│         │                 │                 │                 │             │
│         └─────────────────┴─────────────────┴─────────────────┘             │
│                                    │                                        │
│                           HTTP/WebSocket                                    │
└────────────────────────────────────┼────────────────────────────────────────┘
                                     ↓
┌─────────────────────────────────────────────────────────────────────────────┐
│                                 API LAYER                                   │
│  ┌───────────────────────────────────────────────────────────────────────┐ │
│  │                        FastAPI Application                            │ │
│  │  ┌────────────┐  ┌────────────┐  ┌────────────┐  ┌────────────┐     │ │
│  │  │   Claims   │  │ Investigation│ │  Network   │  │   Admin    │     │ │
│  │  │  Routes    │  │   Routes    │  │  Routes    │  │  Routes    │     │ │
│  │  └────────────┘  └────────────┘  └────────────┘  └────────────┘     │ │
│  └───────────────────────────────────────────────────────────────────────┘ │
│                                    │                                        │
│                           Internal API Calls                               │
└────────────────────────────────────┼────────────────────────────────────────┘
                                     ↓
┌─────────────────────────────────────────────────────────────────────────────┐
│                           ORCHESTRATION LAYER                               │
│  ┌───────────────────────────────────────────────────────────────────────┐ │
│  │                         LangGraph Orchestrator                         │ │
│  │  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐              │ │
│  │  │   Network    │  │   Pattern    │  │   Evidence   │  ...agents   │ │
│  │  │   Analyst    │  │   Matcher    │  │   Gatherer   │              │ │
│  │  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘              │ │
│  │         └─────────────────┴─────────────────┘                        │ │
│  │                           │                                          │ │
│  │                    Agent Coordination                                │ │
│  └───────────────────────────┼──────────────────────────────────────────┘ │
└──────────────────────────────┼──────────────────────────────────────────────┘
                               ↓
┌─────────────────────────────────────────────────────────────────────────────┐
│                             ANALYSIS LAYER                                  │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  │
│  │   GNN        │  │   Feature    │  │    RAG       │  │   Graph      │  │
│  │   Engine     │  │  Extractor   │  │   System     │  │   Database   │  │
│  │              │  │              │  │              │  │   (Neo4j)    │  │
│  │  GraphSAGE   │  │  Centrality  │  │  ChromaDB    │  │              │  │
│  │  GAT         │  │  Community   │  │  Weaviate    │  │              │  │
│  │  HeteroGNN   │  │  Structural  │  │  Embeddings  │  │              │  │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘  │
│         │                 │                 │                 │          │
│         └─────────────────┴─────────────────┴─────────────────┘          │
└─────────────────────────────────────┼───────────────────────────────────────┘
                                      ↓
┌─────────────────────────────────────────────────────────────────────────────┐
│                              DATA LAYER                                     │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  │
│  │  PostgreSQL  │  │    Redis     │  │   Vector DB  │  │   Neo4j      │  │
│  │              │  │              │  │              │  │              │  │
│  │  Claims      │  │   Cache      │  │  Embeddings  │  │  Graph       │  │
│  │  Users       │  │  Sessions    │  │  Documents   │  │  Persistence │  │
│  │  Audit Log   │  │   Queue      │  │              │  │              │  │
│  └──────────────┘  └──────────────┘  └──────────────┘  └──────────────┘  │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Components and Modules

### 1. Graph Construction (`backend/core/graph_builder.py`)

**Purpose:** Build heterogeneous graphs from claim data

**Classes:**
- `HeterogeneousGraph`: Container for multi-type graph with NetworkX
- `GraphBuilder`: Orchestrates graph construction from claim data

**Key Methods:**
```python
builder = GraphBuilder(enable_implicit_links=True)

# Add claims to graph
builder.add_claim(claim_data)

# Generate implicit links based on similarity
builder.generate_implicit_links()

# Access constructed graph
graph = builder.graph
```

**Input:** Claim dictionaries with driver, vehicle, location, repair_shop data
**Output:** `HeterogeneousGraph` with nodes and edges

---

### 2. GNN Models (`backend/core/gnn_model.py`)

**Purpose:** Neural network models for fraud detection

**Model Classes:**

| Model | Use Case | Architecture |
|-------|----------|--------------|
| `GraphSAGEFraudModel` | General fraud detection | GraphSAGE layers |
| `GATFraudModel` | Attention-based analysis | Graph Attention layers |
| `HeterogeneousFraudModel` | Multi-type graph analysis | HeteroConv layers |
| `LinkPredictionModel` | Implicit link discovery | Embedding-based |

**Usage:**
```python
from backend.core.gnn_model import GraphSAGEFraudModel, GNNWrapper

model = GraphSAGEFraudModel(
    feature_dim=64,
    hidden_dim=128,
    num_layers=3
)

wrapper = GNNWrapper(model, device="cpu")

# Train
wrapper.train_epoch(data, claim_indices, labels)

# Predict
fraud_probs = wrapper.predict(data, claim_indices)
```

---

### 3. Feature Extraction (`backend/core/feature_extractor.py`)

**Purpose:** Extract graph-based features for fraud detection

**Feature Categories:**

| Category | Features |
|----------|----------|
| Centrality | Degree, betweenness, PageRank |
| Community | Component size, clique count, Louvain community |
| Structural | Clustering coefficient, core number, eccentricity |
| Neighborhood | Neighbor count by type, 2nd-order neighbors |
| Path | Shortest path lengths, cycle count |

**Usage:**
```python
from backend.core.feature_extractor import GraphFeatureExtractor

extractor = GraphFeatureExtractor(graph)

features = extractor.extract_all_features(claim_id)
# Returns: {"degree": 5, "betweenness_centrality": 0.12, ...}
```

---

### 4. RAG System (`backend/rag/`)

**Purpose:** Generate explanations using retrieved historical cases

**Components:**
- `vector_store.py`: ChromaDB/Weaviate wrapper
- `retriever.py`: Similar case retrieval
- `explainer.py`: LLM-based explanation generation

**Flow:**
```
Fraud Alert → Embed claim features → Query Vector DB
                                          ↓
                           Retrieve top-k similar historical cases
                                          ↓
                           LLM generates explanation with context
```

---

### 5. Multi-Agent System (`backend/agents/`)

**Purpose:** Automated investigation workflow

**Agents:**

| Agent | Responsibility |
|-------|----------------|
| Network Analyst | Graph pattern detection, clique identification |
| Pattern Matcher | Compare against known fraud patterns |
| Evidence Gatherer | Collect supporting documents |
| Report Generator | Create investigation dossier |

**Orchestrator:** LangGraph coordinates agent execution

---

### 6. API Layer (`backend/api/`)

**Purpose:** REST endpoints and WebSocket communication

**Routes:**

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/api/v1/claims/score` | POST | Score a claim for fraud |
| `/api/v1/claims/{id}` | GET | Get claim details |
| `/api/v1/investigation/{id}` | GET | Get investigation details |
| `/api/v1/network/{id}` | GET | Get network visualization data |
| `/api/v1/ws` | WebSocket | Real-time updates |

**Schemas:** Pydantic models for request/response validation

---

## Data Flow

### Claim Scoring Flow

```
┌─────────────────────────────────────────────────────────────────────────┐
│ 1. POST /api/v1/claims/score                                            │
│    {claim_id, driver, vehicle, location, repair_shop, witnesses}        │
└─────────────────────────────────────────────────────────────────────────┘
                                   ↓
┌─────────────────────────────────────────────────────────────────────────┐
│ 2. GraphBuilder.add_claim()                                            │
│    - Create ClaimNode, DriverNode, VehicleNode, LocationNode...        │
│    - Add edges: FILED_BY, INVOLVED, OCCURRED_AT, ASSIGNED_TO          │
└─────────────────────────────────────────────────────────────────────────┘
                                   ↓
┌─────────────────────────────────────────────────────────────────────────┐
│ 3. GraphBuilder.generate_implicit_links()                              │
│    - Link similar repair shops (same city, tier, claim volume)         │
│    - Link nearby locations (geohash proximity)                         │
│    - Link similar vehicles (category, year, make)                      │
└─────────────────────────────────────────────────────────────────────────┘
                                   ↓
┌─────────────────────────────────────────────────────────────────────────┐
│ 4. GraphFeatureExtractor.extract_all_features(claim_id)                │
│    - Centrality measures (degree, betweenness, PageRank)              │
│    - Community structure (component size, cliques)                     │
│    - Structural features (clustering, cycles)                          │
└─────────────────────────────────────────────────────────────────────────┘
                                   ↓
┌─────────────────────────────────────────────────────────────────────────┐
│ 5. GNN Model Inference                                                 │
│    - Convert graph to PyTorch Geometric Data                           │
│    - Forward pass through GraphSAGE/GAT                                │
│    - Output: fraud_probability [0.0, 1.0]                              │
└─────────────────────────────────────────────────────────────────────────┘
                                   ↓
                    ┌─────────────────┴─────────────────┐
                    ↓ fraud_probability < 0.4          ↓ fraud_probability ≥ 0.4
           ┌──────────────────────┐         ┌──────────────────────────┐
           │ 6a. Return Result   │         │ 6b. Multi-Agent Trigger │
           │     (fast-track)    │         │                          │
           └──────────────────────┘         │ - Network Analyst       │
                                           │ - Pattern Matcher       │
                                           │ - Evidence Gatherer     │
                                           └──────────┬───────────────┘
                                                      ↓
                                         ┌──────────────────────────────┐
                                         │ 7. RAG Explanation           │
                                         │ - Vector DB retrieval        │
                                         │ - LLM generates explanation  │
                                         └──────────┬───────────────────┘
                                                    ↓
                                         ┌──────────────────────────────┐
                                         │ 8. Return Full Result        │
                                         │ {fraud_score, explanation,   │
                                         │  network_summary, agents}    │
                                         └──────────────────────────────┘
```

---

## External APIs and Tools

### Required External Services

| Service | Purpose | Config |
|---------|---------|--------|
| Neo4j | Graph database persistence | `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD` |
| ChromaDB | Vector store for RAG | `CHROMA_PERSIST_DIR` |
| OpenAI API | LLM for explanations | `OPENAI_API_KEY`, `OPENAI_MODEL` |
| PostgreSQL | Relational data | `DATABASE_URL` |
| Redis | Caching layer | `REDIS_URL` |

### Optional External Services

| Service | Purpose | Config |
|---------|---------|--------|
| Weaviate | Alternative vector DB | `WEAVIATE_URL` |
| Local LLM (Ollama) | Privacy-preserving LLM | `LOCAL_LLM_MODEL`, `LOCAL_LLM_BASE_URL` |

---

## Graph Schema

### Node Types

```python
┌─────────────┬─────────────────────────────────────────┐
│ Node Type   │ Properties                              │
├─────────────┼─────────────────────────────────────────┤
│ Claim       │ claim_id, policy_number, claim_date,     │
│             │ amount, claim_type, status, fraud_prob   │
├─────────────┼─────────────────────────────────────────┤
│ Driver      │ driver_id, age, license_hash, risk_score │
├─────────────┼─────────────────────────────────────────┤
│ Vehicle     │ vehicle_id, vin_hash, make, model, year │
├─────────────┼─────────────────────────────────────────┤
│ Location    │ location_id, lat, lon, geohash, city    │
├─────────────┼─────────────────────────────────────────┤
│ RepairShop  │ shop_id, name_hash, address, tier       │
├─────────────┼─────────────────────────────────────────┤
│ Witness     │ witness_id, contact_hash, relationship  │
└─────────────┴─────────────────────────────────────────┘
```

### Edge Types

```python
┌──────────────┬──────────────────┬─────────────────────────┐
│ Edge Type    │ From → To        │ Purpose                 │
├──────────────┼──────────────────┼─────────────────────────┤
│ FILED_BY     │ Claim → Driver   │ Driver filed claim      │
├──────────────┼──────────────────┼─────────────────────────┤
│ INVOLVED     │ Claim → Vehicle  │ Vehicle in claim        │
├──────────────┼──────────────────┼─────────────────────────┤
│ OCCURRED_AT  │ Claim → Location │ Claim location          │
├──────────────┼──────────────────┼─────────────────────────┤
│ ASSIGNED_TO  │ Claim → Shop     │ Repair shop assignment  │
├──────────────┼──────────────────┼─────────────────────────┤
│ REPORTED_BY  │ Claim → Witness  │ Witness reported claim  │
├──────────────┼──────────────────┼─────────────────────────┤
│ OWNS         │ Driver → Vehicle │ Driver owns vehicle     │
├──────────────┼──────────────────┼─────────────────────────┤
│ SAME_LOCATION│ Loc → Loc (impl) │ Proximity-based link    │
├──────────────┼──────────────────┼─────────────────────────┤
│ SIMILAR_SHOP │ Shop → Shop(impl)│ Similar shops link      │
└──────────────┴──────────────────┴─────────────────────────┘
```

---

## Deployment Architecture

### Docker Compose Services

```yaml
Services:
├── api           # FastAPI application (port 8000)
├── postgres      # PostgreSQL database (port 5432)
├── redis         # Redis cache (port 6379)
├── neo4j         # Graph database (port 7474, 7687)
├── chromadb      # Vector store (port 8001)
├── frontend      # React dev server (port 3000)
└── jupyter       # Jupyter Lab (port 8888)
```

### Production Considerations

1. **Scaling:** API and worker processes horizontally
2. **Graph Size:** Partition graphs by region/time for scaling
3. **Caching:** Redis for frequently accessed claim data
4. **Monitoring:** Add Prometheus metrics endpoint
5. **Security:** Enable HTTPS, API authentication, rate limiting

---

## Technology Rationale

See `context/technical_decisions.md` for detailed reasoning behind each technology choice.
