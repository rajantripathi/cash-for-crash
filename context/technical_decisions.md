# Technical Decisions - Ghost Network

**Key architecture decisions and the reasoning behind them.**

---

## Decision 1: GNN Architecture (GraphSAGE over GNNs)

**Choice:** PyTorch Geometric with GraphSAGE as primary model

**Alternatives considered:**
- GAT (Graph Attention Networks)
- HeteroGNN (heterogeneous graph networks)
- DeepSNAP
- GraphStorm (production-ready framework)

**Rationale:**

| Factor | GraphSAGE | Alternatives | Decision |
|--------|-----------|--------------|----------|
| Flexibility | High | Moderate | GraphSAGE supports various aggregation functions |
| Scalability | Good (mini-batch) | Mixed | NeighborLoader enables large graph training |
| Interpretability | Medium | Low-Medium | SAGE is more interpretable than attention |
| Community support | Excellent | Moderate | PyG is de facto standard |
| Research → Production | Smooth | Difficult | Good model serving ecosystem |

**Why not pure GNN MLP:** Original spec used Multilayer Perceptron, which doesn't leverage graph structure. Research shows GNNs significantly outperform MLPs on graph tasks (F1: 88.7% vs ~78%).

**GAT as secondary model:** Use GAT when attention weights are valuable for explainability (e.g., "which neighbors contributed most to fraud score?")

---

## Decision 2: Graph Database (Neo4j over TigerGraph/ArangoDB)

**Choice:** Neo4j Community Edition

**Alternatives considered:**
- TigerGraph Cloud
- ArangoDB
- Pure NetworkX (in-memory)

**Rationale:**

| Factor | Neo4j | TigerGraph | ArangoDB | Decision |
|--------|-------|------------|----------|----------|
| Cost | Free (CE) | Paid tier | Free | Neo4j CE |
| Query Language | Cypher (standard) | GSQL | AQL | Cypher has better docs |
| Python Integration | py2neo excellent | SDK | ArangoDB | py2neo is mature |
| GNN Integration | Good | Built-in GNN | Moderate | PyG handles conversion |
| Deployment | Self-hosted | Cloud-only | Flexible | Control for GDPR |

**TigerGraph GNN consideration:** TigerGraph has built-in GNN (faster to POC), but locked into cloud. For enterprise sales, on-premise deployment is often required (data residency).

**Future migration path:** Architecture supports swapping Neo4j for TigerGraph if customer requires cloud-hosted solution.

---

## Decision 3: Vector Store (ChromaDB primary, Weaviate as backup)

**Choice:** ChromaDB as default, with Weaviate as alternative

**Alternatives considered:**
- Pinecone (cloud-only, paid)
- Milvus (self-hosted, complex setup)
- Faiss (embedding search only, no metadata)

**Rationale:**

| Factor | ChromaDB | Weaviate | Pinecone | Decision |
|--------|----------|----------|----------|----------|
| Deployment | Self-hosted | Self-hosted | Cloud-only | Self-host for GDPR |
| Setup Complexity | Very Low | Medium | Low | ChromaDB easiest |
| Metadata Support | Good | Excellent | Good | Both adequate |
| Hybrid Search | Basic | Excellent | Good | Weaviate better but complex |
| Cost | Free | Free | Paid tier | Free for POC |

**Why ChromaDB as default:** Zero-config setup, perfect for POC phase. Can run in-memory or persistent mode.

**Weaviate as backup:** When customer needs hybrid search (keyword + semantic) or advanced filtering.

**Environment variable:** `VECTOR_DB_TYPE=chromadb` or `weaviate` for easy swap.

---

## Decision 4: LLM Provider (OpenAI GPT-4 with local Llama 3 fallback)

**Choice:** OpenAI GPT-4-turbo-preview default, Ollama (Llama 3) for privacy-sensitive deployments

**Alternatives considered:**
- Anthropic Claude
- Azure OpenAI
- Local-only (Llama 3)

**Rationale:**

| Factor | GPT-4 | Claude | Local Llama | Decision |
|--------|-------|--------|-------------|----------|
| Quality | Best | Excellent | Good | GPT-4 for POC |
| Latency | ~2s | ~2s | ~10-30s | Speed matters |
| Cost | $0.01/1K tokens | Similar | Free (hardware) | Cost acceptable |
| Privacy | Cloud | Cloud | On-prem | Local option available |
| Setup | API key | API key | GPU server | API key easiest |

**Hybrid approach:**
- **POC/Development:** GPT-4 for best quality
- **Privacy-sensitive customers:** Local Llama 3 (70B) on-prem
- **Cost optimization:** Cache explanations, reuse for similar cases

**Implementation detail:** Prompt engineered to work with both GPT-4 and Llama 3 (compatible instruction format).

---

## Decision 5: Multi-Agent Framework (LangGraph over AutoGen/CrewAI)

**Choice:** LangGraph for orchestration

**Alternatives considered:**
- Microsoft AutoGen
- CrewAI
- Custom orchestration

**Rationale:**

| Factor | LangGraph | AutoGen | CrewAI | Decision |
|--------|-----------|---------|--------|----------|
| LangChain Integration | Native | Separate | Separate | We use LangChain |
| State Management | Excellent | Good | Basic | LangGraph has typed state |
| Visualization | Built-in | Good | None | Debug workflows |
| Control Flow | Flexible | Conversational | Sequential | Fraud detection needs branching |
| Production Readiness | Beta (2024) | Mature | New | Acceptable for POC |

**Why LangGraph:** Fraud investigation is a **branching workflow**, not conversational. LangGraph's state graph approach fits better than AutoGen's conversational model.

**Agent types implemented:**
1. Network Analyst (graph analysis)
2. Pattern Matcher (historical comparison)
3. Evidence Gatherer (document collection)
4. Report Generator (output formatting)

---

## Decision 6: Graph Structure (Heterogeneous over Homogeneous)

**Choice:** Heterogeneous graph (multiple node/edge types)

**Alternatives considered:**
- Homogeneous graph (all nodes same type)
- Multi-relational graph

**Rationale:**

| Factor | Heterogeneous | Homogeneous | Decision |
|--------|---------------|-------------|----------|
| Expressiveness | High | Low | Different entity types matter |
| Model Support | HeteroGNN | Standard GNN | HeteroGNN available in PyG |
| Complexity | Higher | Lower | Acceptable for accuracy gain |
| Interpretability | Better | Worse | Know which entity types matter |

**Implementation:** NetworkX MultiDiGraph with `node_type` attribute, converted to PyTorch Geometric HeteroData for GNN.

**Implicit links:** Added as separate edge types (e.g., `SIMILAR_SHOP`, `SAME_LOCATION`) for traceability.

---

## Decision 7: Privacy Strategy (Hashing + Geohashing)

**Choice:** SHA-256 hashing for PII, Geohash precision-6 for locations

**Alternatives considered:**
- Tokenization (vault-based)
- Full encryption (decryptable)
- Differential privacy

**Rationale:**

| Factor | Hashing | Tokenization | Encryption | Decision |
|--------|---------|--------------|------------|----------|
| Reversibility | None | Possible | Possible | Hash prevents reversal |
| Performance | Fast | Slow (vault lookup) | Medium | Speed matters |
| GDPR Compliance | Good | Best | Good | Hash acceptable |
| Complexity | Low | High | Medium | Simplest |

**Geohash precision-6:**
- Precision 5: ~2.4km (too coarse for urban areas)
- Precision 6: ~0.6km (good balance)
- Precision 7: ~0.076km (too precise, privacy risk)

**Fallback:** If customer needs reversible PII for legal cases, store in separate encrypted vault with access controls.

---

## Decision 8: Feature Extraction (Graph features + GNN embeddings)

**Choice:** Hybrid approach - graph features AND GNN embeddings

**Alternatives considered:**
- Graph features only (traditional ML)
- GNN embeddings only
- Graph + Traditional ML features

**Rationale:**

| Approach | Pros | Cons | Decision |
|----------|------|------|----------|
| Graph features only | Interpretable | Misses network patterns | Incomplete |
| GNN only | Captures patterns | Black box | Compliance issue |
| Hybrid | Best of both | More complex | **Hybrid** |

**Features computed:**
1. **Graph features** (interpretable): Centrality, community structure, cycles
2. **GNN embeddings** (pattern-aware): GraphSAGE learned representations
3. **Combined:** Concatenate for final classifier

**Explainability:** Graph features provide interpretable component, GNN provides performance boost.

---

## Decision 9: API Framework (FastAPI over Flask/Django)

**Choice:** FastAPI

**Alternatives considered:**
- Flask
- Django REST Framework
- Express.js (Node.js)

**Rationale:**

| Factor | FastAPI | Flask | Django DRF | Decision |
|--------|---------|-------|-----------|----------|
| Async Support | Native | Add-on | Partial | Real-time requirements |
| Performance | Very Fast | Fast | Moderate | <500ms SLA |
| Pydantic Integration | Built-in | Add-on | Separate | Type safety |
| Auto-docs | OpenAPI | Manual | Good | Developer UX |
| WebSocket | Native | Add-on | Separate | Real-time updates |

**Python required:** PyTorch Geometric is Python-only, so Python API required.

---

## Decision 10: Deployment (Docker Compose for POC, Kubernetes for prod)

**Choice:** Docker Compose for development/POC, Kubernetes path for production

**Alternatives considered:**
- Pure Python (no containers)
- Serverless (AWS Lambda)
- VM-based deployment

**Rationale:**

| Factor | Docker Compose | K8s | Lambda | Decision |
|--------|----------------|-----|--------|----------|
| POC Speed | Fastest | Slow | Fast | Docker Compose |
| Production Ready | No | Yes | No | Migration path |
| Complexity | Low | High | Medium | Start simple |
| Cost | Low | Medium | Low | Docker free |

**Migration path:** Docker Compose → Kubernetes when:
- Multiple customers deployed
- High availability required
- Auto-scaling needed

**Current state:** Docker Compose with all services (API, Neo4j, ChromaDB, PostgreSQL, Redis)

---

## Decision 11: Frontend Framework (React + Viz.js planned)

**Choice:** React for frontend, Viz.js or D3.js for network visualization

**Alternatives considered:**
- Vue.js
- Svelte
- Cytoscape.js (specialized graph library)

**Rationale:**

| Factor | React + Viz.js | Cytoscape.js | Vue | Decision |
|--------|----------------|--------------|-----|----------|
| Graph Viz | Good | Excellent | Manual | Viz.js sufficient |
| Ecosystem | Largest | Small | Large | React standard |
| Learning Curve | Medium | Medium | Lower | Team knows React |
| Performance | Good | Better | Good | Viz.js adequate |

**Cytoscape.js consideration:** If performance issues arise with >1000 nodes, switch to Cytoscape.js (specialized for large graphs).

---

## Decision 12: Testing Strategy (Pytest + Coverage, Integration tests)

**Choice:** Pytest for unit/integration, pytest-cov for coverage

**Alternatives considered:**
- unittest (standard library)
- nose2
- Robot Framework (BDD)

**Rationale:**

| Factor | Pytest | unittest | Robot | Decision |
|--------|--------|----------|-------|----------|
| Fixtures | Excellent | Basic | None | Pytest fixtures |
| Async Support | Built-in | Add-on | No | Real-time testing |
| Coverage Integration | Native | Separate | Separate | pytest-cov |
| Community Standard | Yes | Yes | No | Pytest de facto |

**Coverage target:** >80% for core modules (graph_builder, gnn_model, feature_extractor)

**Integration tests:** End-to-end claim scoring flow (API → Graph → GNN → Response)

---

## Decision Traces

For future reference, here are key decisions that might need revisiting:

| Decision | Date | Context | Might Change If |
|----------|------|---------|-----------------|
| GraphSAGE over GAT | 2025-03 | General fraud detection | Need attention weights |
| Neo4j over TigerGraph | 2025-03 | Self-host requirement | Customer wants cloud |
| ChromaDB over Weaviate | 2025-03 | POC simplicity | Need hybrid search |
| GPT-4 over Local | 2025-03 | POC quality | Customer has strict privacy |
| Docker Compose | 2025-03 | Development | Production deployment |
| Geohash precision-6 | 2025-03 | Privacy balance | Regulatory changes |

---

## Technical Debt Tracking

Current technical debt (accepted for POC speed):

| Item | Impact | Plan |
|------|--------|------|
| No caching layer | Medium | Add Redis caching for repeated queries |
| In-memory graph for POC | High | Implement graph partitioning for scale |
| No authentication | High | Add JWT auth for API |
| Limited monitoring | Medium | Add Prometheus metrics |
| Manual graph pruning | High | Auto-prune old nodes |
| No batch prediction | Medium | Add batch API for bulk scoring |

**Prioritize before production:** Authentication, caching, graph partitioning
