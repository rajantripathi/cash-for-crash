# Current State - Ghost Network Implementation

**What's been built, what's missing, and where to continue development.**

---

## Project Status: ~95% Complete ✅

**Phase:** Production-Ready with Complete Feature Set

**Last Updated:** 2026-03-05

---

## Completed Modules ✅

### 1. Project Infrastructure
**Status:** Complete ✅

- ✅ `README.md` - Comprehensive project overview
- ✅ `requirements.txt` - All Python dependencies
- ✅ `docker-compose.yml` - Full service stack (PostgreSQL, Redis, Neo4j, ChromaDB)
- ✅ `.env.example` - Complete environment template
- ✅ `CLAUDE.md` - AI coding instructions
- ✅ `MEMORY.md` - Project memory and lessons learned
- ✅ `pytest.ini` - Test configuration with coverage

### 2. Graph Schema (`backend/data/schema.py`)
**Status:** Complete ✅

- ✅ Enums: NodeType, EdgeType, ClaimType, ClaimStatus, RiskLevel
- ✅ Dataclasses for all node types (ClaimNode, DriverNode, VehicleNode, etc.)
- ✅ `hash_sensitive_value()` - SHA-256 PII hashing
- ✅ `geohash_encode()` - Privacy-preserving location encoding (precision 6)

### 3. Graph Builder (`backend/core/graph_builder.py`)
**Status:** Complete ✅

- ✅ HeterogeneousGraph class with type-safe node/edge management
- ✅ GraphBuilder with claim addition and batch processing
- ✅ `generate_implicit_links()` - Similarity-based linking (shops, locations, VIN patterns)
- ✅ Subgraph extraction (k-hop neighborhoods)
- ✅ Neo4j persistence integration methods

### 4. GNN Models (`backend/core/gnn_model.py`)
**Status:** Complete ✅

- ✅ GraphSAGEFraudModel - GraphSAGE for node classification
- ✅ GATFraudModel - Graph Attention Network with multi-head attention
- ✅ HeterogeneousFraudModel - Multi-type graph GNN
- ✅ LinkPredictionModel - Implicit link discovery
- ✅ GNNWrapper - Training/inference wrapper with checkpointing
- ✅ Support for CPU/GPU with automatic device detection

### 5. Feature Extractor (`backend/core/feature_extractor.py`)
**Status:** Complete ✅

**Features:**
- ✅ GraphFeatureExtractor - 33+ graph features:
  - Centrality: degree, in_degree, out_degree, degree_centrality, betweenness_centrality, pagerank, eigenvector_centrality
  - Community: component_size, clique_size, louvain_community, modularity_score
  - Structural: clustering_coefficient, core_number, eccentricity, structural_holes
  - Neighborhood: neighbor_count, neighbor_count_by_type, second_order_neighbors, triangles_count
  - Path: avg_shortest_path_length, cycles_involving_node, is_articulation_point, is_bridge
  - Claim-specific: amount, amount_normalized, high_fraud_shop_connections, shared_entity_counts
- ✅ FeatureAggregator - Batch processing with z-score normalization
- ✅ GraphStatistics - Global stats, component analysis, degree distribution, anomaly detection
- ✅ Caching for expensive computations (centrality, communities)

### 6. Fraud Scorer (`backend/core/scorer.py`)
**Status:** Complete ✅

**Features:**
- ✅ FraudScorer - Combines GNN predictions + graph features (configurable weights)
- ✅ ProbabilityCalibrator - Platt scaling for accurate probability calibration
- ✅ Risk classification: LOW (<5%), MEDIUM (5-40%), HIGH (>40%)
- ✅ Priority levels for HIGH risk: >70% gets CRITICAL priority
- ✅ Confidence scoring based on GNN-feature agreement/disagreement
- ✅ Primary factors extraction (top 5 contributing features)
- ✅ Batch scoring support with parallel processing
- ✅ Feature contribution analysis

### 7. API Layer (`backend/api/`)
**Status:** Complete ✅

**Main Application (`main.py`):**
- ✅ FastAPI app with lifespan management
- ✅ CORS middleware for frontend
- ✅ GZip compression for responses
- ✅ Exception handlers (HTTP, validation, general)
- ✅ Startup initialization (cache, batch scorer, graph builder)
- ✅ Health check with dependency status

**Authentication (`auth.py`):**
- ✅ JWT authentication with access/refresh tokens
- ✅ Role-based access control (ADMIN, INVESTIGATOR, ADJUSTER, VIEWER)
- ✅ Password hashing with bcrypt
- ✅ User registration, login, token refresh, password change
- ✅ Admin user management endpoints

**Claims Routes (`routes/claims.py`):**
- ✅ `POST /api/v1/claims/score` - Score single claim
- ✅ `GET /api/v1/claims/{id}` - Get claim details
- ✅ `GET /api/v1/claims/{id}/network` - Network visualization data
- ✅ `GET /api/v1/claims` - List claims with pagination and filtering
- ✅ `DELETE /api/v1/claims/{id}` - Delete claim

**Batch Routes (`routes/batch.py`):**
- ✅ `POST /api/v1/score/batch` - Submit batch for scoring
- ✅ `GET /api/v1/batch/{job_id}` - Get batch job status
- ✅ `GET /api/v1/batch/{job_id}/results` - Get batch results
- ✅ `POST /api/v1/batch/{job_id}/cancel` - Cancel batch job
- ✅ `GET /api/v1/batch` - List batch jobs
- ✅ `DELETE /api/v1/batch/{job_id}` - Delete batch job
- ✅ `POST /api/v1/batch/cleanup` - Clean up old jobs

**WebSocket Routes (`routes/websocket.py`):**
- ✅ `/api/v1/ws` - Main WebSocket for real-time updates
- ✅ `/api/v1/ws/claims` - Claims-specific updates
- ✅ `/api/v1/ws/batch/{job_id}` - Batch job progress
- ✅ `/api/v1/ws/investigation/{claim_id}` - Investigation updates
- ✅ `GET /api/v1/ws/stats` - WebSocket statistics (admin only)

**Schemas (`schemas/claim.py`):**
- ✅ ClaimSubmit, ClaimScore, ClaimDetail, NetworkSummary
- ✅ BatchSubmitRequest, BatchSubmitResponse, BatchJobResponse
- ✅ HealthResponse, ErrorResponse

### 8. RAG System (`backend/rag/`)
**Status:** Complete ✅

**Components:**
- ✅ `vector_store.py` - ChromaDB/Weaviate wrapper
  - FraudCase dataclass for historical cases
  - Bulk import and similarity search
  - Automatic embedding generation
  - Support for both vector stores

- ✅ `retriever.py` - Case retrieval with 4 strategies:
  - Similarity search (nearest neighbors)
  - Hybrid search (similarity + metadata filters)
  - Diverse search (MMR for variety)
  - Temporal search (time-biased for recent patterns)

- ✅ `explainer.py` - LLM explanation generation
  - Support for OpenAI GPT-4
  - Support for local LLM (Ollama/Llama 3)
  - Mock LLM for testing
  - Human-readable explanations
  - Investigation brief generation
  - Prompt templates for different fraud types

**Sample Data:**
- ✅ `data/raw/fraud_cases.json` - 50 comprehensive fraud cases
  - 5 fraud patterns: staged_accident, false_injury, repair_shop_fraud, witness_fraud, premium_fraud
  - Complete metadata: indicators, network summaries, investigation notes, outcomes
  - Geographic distribution across US regions
  - Amount range: $2,800 - $85,000

### 9. Multi-Agent System (`backend/agents/`)
**Status:** Complete ✅

**Agents:**
- ✅ `orchestrator.py` - LangGraph-based agent coordination
  - State machine for workflow management
  - Risk-based routing (skip agents for low-risk claims)
  - Parallel agent execution when possible
  - State persistence and retrieval

- ✅ `network_analyst.py` - Graph pattern detection
  - Clique detection (maximal cliques)
  - Bridge node identification (critical connections)
  - Centrality anomaly detection
  - Community detection (Louvain)
  - Component analysis

- ✅ `pattern_matcher.py` - Historical fraud patterns
  - 5 patterns: staged_accident, false_injury, repair_shop_fraud, witness_fraud, premium_fraud
  - Pattern definitions with indicators
  - Similarity scoring against patterns
  - Primary pattern identification

- ✅ `evidence_gatherer.py` - Document collection
  - Police reports
  - Claim photos
  - Witness statements
  - Related claims in network

- ✅ `report_generator.py` - Investigation dossiers
  - Executive summary
  - Network analysis section
  - Pattern match section
  - Evidence summary
  - Recommendations with priority (LOW/MEDIUM/HIGH/CRITICAL)
  - JSON output format

### 10. Data Pipeline (`backend/data/`)
**Status:** Complete ✅

**Components:**
- ✅ `loader.py` - Multi-format data loading
  - JSON, JSONL, CSV support
  - Database loading (PostgreSQL with psycopg2)
  - Directory scanning
  - Batch validation with error reporting

- ✅ `preprocessor.py` - Data cleaning and normalization
  - 5 cleaning strategies (DROP, IMPUTE_MEAN, IMPUTE_ZERO, IMPUTE_DEFAULT, FLAG)
  - PII hashing (license numbers, VINs, contact info)
  - Geohash encoding for locations
  - Outlier detection and handling
  - Train/val/test splitting
  - Feature DataFrame creation for ML

- ✅ `neo4j_persistence.py` - Neo4j graph persistence
  - Graph save/load operations
  - Batch operations for large graphs
  - Cypher query execution for fraud patterns
  - Connection pooling and error handling
  - Schema constraints and indexes

### 11. Model Training (`models/gnn/`)
**Status:** Complete ✅

**Components:**
- ✅ `config.py` - Training and model configurations
  - TrainingConfig with all hyperparameters
  - ModelConfig for architecture settings
  - Presets: quick_test, small, medium, large
  - Factory functions for easy configuration

- ✅ `data_utils.py` - Data preparation
  - GraphDataModule for data management
  - ClaimDataset for PyTorch
  - NeighborLoader for large-scale graphs
  - prepare_training_data() convenience function
  - create_synthetic_training_data() for testing

- ✅ `training.py` - Complete training pipeline
  - GNNTrainer class with full training loop
  - Validation during training
  - Early stopping with patience
  - Model checkpointing (best and periodic)
  - TensorBoard logging
  - Metrics computation (accuracy, precision, recall, F1, AUC)
  - TrainingResult dataclass with complete results

- ✅ `optimization.py` - Model optimization framework
  - HyperparameterTuner with grid search and random search
  - ModelEnsemble for voting/weighted averaging
  - ModelTracker for versioning and performance history
  - Preset search spaces for quick tuning

- ✅ `train_model.py` - CLI entry point
  - Full argument parsing with presets
  - Resume from checkpoint support
  - Comprehensive logging
  - Training result reporting

### 12. Caching Layer (`backend/core/cache.py`)
**Status:** Complete ✅

**Components:**
- ✅ CacheManager - Redis connection management
  - Connection pooling and health checks
  - Set/get/delete with TTL support
  - Pattern-based cache clearing
  - Batch operations
  - Connection error handling

- ✅ Specialized caches:
  - ClaimCache - Claim scores, features, network data
  - RAGCache - Explanations, similar cases
  - GraphCache - Node features, statistics, patterns

- ✅ Caching utilities:
  - @cached decorator for functions
  - Cache key generation
  - Serialization/deserialization
  - Cache statistics endpoint

### 13. Batch Processing (`backend/core/batch_processor.py`)
**Status:** Complete ✅

**Components:**
- ✅ BatchProcessor - Parallel claim processing
  - ThreadPoolExecutor for parallel execution
  - Progress tracking with BatchJob
  - Timeout handling per item
  - Partial result support
  - Job cancellation

- ✅ BatchScorer - High-level batch scoring interface
  - Integration with GraphBuilder and FraudScorer
  - Automatic graph building for batch
  - Result retrieval with wait option

### 14. Real-time Updates (`backend/api/websocket.py`)
**Status:** Complete ✅

**Components:**
- ✅ ConnectionManager - WebSocket connection management
  - Client connection/disconnection
  - Broadcasting to all or specific users
  - Topic-based subscriptions
  - Connection cleanup

- ✅ NotificationHelper - Convenience notification functions
  - Claim notifications (submitted, scored, status changes)
  - Fraud alerts (detected, high-risk, fraud rings)
  - Investigation notifications (started, update, completed)
  - Batch job notifications (progress, completed)
  - System notifications

### 15. Tests (`tests/`)
**Status:** Complete ✅

**Unit Tests:**
- ✅ `test_feature_extractor.py` - Feature extraction tests
- ✅ `test_scorer.py` - Fraud scoring tests
- ✅ `test_vector_store.py` - Vector store tests
- ✅ `test_retriever.py` - Retriever tests
- ✅ `test_agents.py` - Agent tests
- ✅ `test_cache.py` - Cache layer tests
- ✅ `test_batch_processor.py` - Batch processing tests
- ✅ `test_websocket.py` - WebSocket tests

**Test Configuration:**
- ✅ `pytest.ini` - Pytest configuration with coverage
- ✅ Coverage target: >80%
- ✅ Asyncio mode for async tests

### 16. Frontend (`frontend/`)
**Status:** Complete ✅

**Configuration:**
- ✅ Vite + TypeScript setup
- ✅ Tailwind CSS with custom theme and dark mode
- ✅ React Router v6
- ✅ TanStack Query for data fetching
- ✅ Environment configuration
- ✅ PostCSS config

**Pages:**
- ✅ `Dashboard.tsx` - Stats overview, recent claims, metrics
- ✅ `ClaimSubmit.tsx` - Multi-step claim submission form
- ✅ `ClaimList.tsx` - Paginated claims with search/filters/export
- ✅ `NetworkViz.tsx` - D3.js network visualization
- ✅ `InvestigationReport.tsx` - AI investigation reports
- ✅ `UserSettings.tsx` - User preferences and settings

**Components:**
- ✅ `Layout.tsx` - App shell with navigation, mobile menu
- ✅ `ThemeToggle.tsx` - Light/dark mode toggle
- ✅ `AdvancedFilters.tsx` - Multi-criteria filtering
- ✅ `contexts/ThemeContext.tsx` - Theme state management
- ✅ `contexts/UserPreferencesContext.tsx` - User preferences persistence

**Utilities:**
- ✅ `utils/export.ts` - CSV/PDF/Print export functions
- ✅ `utils/cn.ts` - className utility
- ✅ `services/api.ts` - Axios client with interceptors

**Types:**
- ✅ Complete TypeScript definitions for all API responses
- ✅ Frontend type safety

### 17. Training Scripts
**Status:** Complete ✅

- ✅ `generate_training_data.py` - Synthetic data generator
  - Configurable claim generation
  - Fraud pattern embedding
  - Fraud ring simulation
  - Multiple output formats

- ✅ `run_training_pipeline.py` - Complete pipeline orchestration
  - Data generation → training → testing
  - Preset configurations
  - Progress reporting

- ✅ `test_model.py` - Model validation script
  - Test data generation
  - Model loading and inference
  - Result display

---

## API Endpoints

### Claims API
| Method | Endpoint | Description | Auth Required |
|--------|----------|-------------|---------------|
| POST | `/api/v1/claims/score` | Score single claim | Yes |
| GET | `/api/v1/claims/{id}` | Get claim details | Yes |
| GET | `/api/v1/claims/{id}/network` | Network visualization data | Yes |
| GET | `/api/v1/claims` | List claims (paginated, filtered) | Yes |
| DELETE | `/api/v1/claims/{id}` | Delete claim | Yes |

### Batch API
| Method | Endpoint | Description | Auth Required |
|--------|----------|-------------|---------------|
| POST | `/api/v1/score/batch` | Submit batch for scoring | Yes |
| GET | `/api/v1/batch/{job_id}` | Get batch job status | Yes |
| GET | `/api/v1/batch/{job_id}/results` | Get batch results | Yes |
| POST | `/api/v1/batch/{job_id}/cancel` | Cancel batch job | Yes |
| GET | `/api/v1/batch` | List batch jobs | Yes |
| DELETE | `/api/v1/batch/{job_id}` | Delete batch job | Yes |
| POST | `/api/v1/batch/cleanup` | Clean up old jobs | Yes |

### WebSocket
| Endpoint | Description | Auth Required |
|----------|-------------|---------------|
| `/api/v1/ws` | Main real-time updates channel | Optional |
| `/api/v1/ws/claims` | Claims-specific updates | Optional |
| `/api/v1/ws/batch/{job_id}` | Batch job progress | Optional |
| `/api/v1/ws/investigation/{claim_id}` | Investigation updates | Optional |
| `GET /api/v1/ws/stats` | Connection statistics | Admin |

### Authentication
| Method | Endpoint | Description | Auth Required |
|--------|----------|-------------|---------------|
| POST | `/api/v1/register` | User registration | No |
| POST | `/api/v1/login` | User login | No |
| POST | `/api/v1/refresh` | Refresh access token | No |
| GET | `/api/v1/users/me` | Get current user | Yes |
| POST | `/api/v1/users/change-password` | Change password | Yes |
| GET | `/api/v1/users` | List users | Admin |
| POST | `/api/v1/users` | Create user | Admin |
| DELETE | `/api/v1/users/{username}` | Delete user | Admin |

### System
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check |
| GET | `/ready` | Readiness probe |
| GET | `/live` | Liveness probe |
| GET | `/api/v1/cache/stats` | Cache statistics |
| POST | `/api/v1/cache/invalidate` | Invalidate cache |
| GET | `/api` | API information |

---

## Quick Start

```bash
cd "/Users/Freelance Project/cash for crash"

# Start infrastructure (all services)
docker-compose up -d

# Install Python dependencies
pip install -r requirements.txt

# Option 1: Generate training data and train model
python run_training_pipeline.py --n_claims 1000 --preset small

# Option 2: Train with existing data
python train_model.py --data_path data/processed/training_claims.json --preset medium

# Option 3: Test trained model
python test_model.py --checkpoint checkpoints/best_model.pt

# Run API server
uvicorn backend.api.main:app --reload --host 0.0.0.0 --port 8000

# Run tests
pytest tests/ -v --cov=backend --cov-report=html

# Frontend (separate terminal)
cd frontend && npm install && npm run dev
```

---

## Project Structure

```
cash for crash/
├── backend/
│   ├── api/
│   │   ├── main.py                    # FastAPI app ✅
│   │   ├── routes/
│   │   │   ├── claims.py              # Claims endpoints ✅
│   │   │   ├── auth.py                # Auth endpoints ✅
│   │   │   ├── batch.py               # Batch endpoints ✅
│   │   │   └── websocket.py          # WebSocket routes ✅
│   │   └── schemas/
│   │       └── claim.py               # Pydantic schemas ✅
│   ├── core/
│   │   ├── graph_builder.py           # Graph construction ✅
│   │   ├── gnn_model.py               # GNN models ✅
│   │   ├── feature_extractor.py       # 33 graph features ✅
│   │   ├── scorer.py                  # Fraud scoring ✅
│   │   ├── cache.py                   # Redis caching ✅
│   │   └── batch_processor.py         # Batch processing ✅
│   ├── agents/
│   │   ├── orchestrator.py            # Agent coordination ✅
│   │   ├── network_analyst.py         # Graph patterns ✅
│   │   ├── pattern_matcher.py         # Fraud patterns ✅
│   │   ├── evidence_gatherer.py       # Evidence collection ✅
│   │   └── report_generator.py        # Investigation reports ✅
│   ├── rag/
│   │   ├── vector_store.py            # Vector DB wrapper ✅
│   │   ├── retriever.py               # Case retrieval ✅
│   │   └── explainer.py               # LLM explanations ✅
│   └── data/
│       ├── schema.py                   # Data models ✅
│       ├── loader.py                   # Data loading ✅
│       ├── preprocessor.py             # Data cleaning ✅
│       └── neo4j_persistence.py        # Neo4j persistence ✅
├── models/gnn/
│   ├── config.py                       # Training config ✅
│   ├── data_utils.py                   # Data prep ✅
│   ├── training.py                     # Training pipeline ✅
│   └── optimization.py                 # Model optimization ✅
├── frontend/
│   ├── src/
│   │   ├── pages/                      # React pages ✅
│   │   ├── components/                 # UI components ✅
│   │   ├── contexts/                   # Context providers ✅
│   │   ├── services/                   # API client ✅
│   │   └── types/                      # TypeScript types ✅
│   └── package.json                   # Frontend deps ✅
├── data/
│   └── raw/
│       └── fraud_cases.json            # 50 sample fraud cases ✅
├── tests/
│   ├── test_feature_extractor.py       # Feature tests ✅
│   ├── test_scorer.py                  # Scorer tests ✅
│   ├── test_vector_store.py           # Vector store tests ✅
│   ├── test_retriever.py              # Retriever tests ✅
│   ├── test_agents.py                  # Agent tests ✅
│   ├── test_cache.py                   # Cache tests ✅
│   ├── test_batch_processor.py         # Batch tests ✅
│   └── test_websocket.py              # WebSocket tests ✅
├── generate_training_data.py           # Data generator ✅
├── run_training_pipeline.py            # Training pipeline ✅
├── train_model.py                      # Training CLI ✅
├── test_model.py                       # Model testing ✅
├── requirements.txt                     # Python deps ✅
├── pytest.ini                          # Test config ✅
└── docker-compose.yml                    # Infrastructure ✅
```

---

## Technology Stack

**Backend:**
- Python 3.11+
- FastAPI, Uvicorn
- PyTorch Geometric
- NetworkX, scikit-learn
- LangGraph, LangChain
- ChromaDB/Weaviate
- Redis, Neo4j
- PyJWT, bcrypt

**Frontend:**
- React 18, TypeScript
- Vite, Tailwind CSS
- D3.js, Lucide icons
- TanStack Query, React Router
- Axios

**Infrastructure:**
- PostgreSQL, Redis
- Neo4j, ChromaDB
- Docker Compose

---

## Remaining Work 🚧

All major features are complete. The following are optional enhancements for future iterations:

### Optional Enhancements (Low Priority)

1. **Advanced Frontend Features**
   - Investigation workflow UI for SIU agents
   - Analytics dashboard with custom charts
   - Real-time investigation progress tracking
   - Advanced network visualization controls

2. **Additional ML Features**
   - Online learning for continuous model updates
   - Drift detection for model performance monitoring
   - SHAP values for explainability improvements
   - Attention visualization for GNN models

3. **Production Hardening**
   - Application performance monitoring (APM)
   - Error tracking (Sentry integration)
   - Metrics dashboard (Prometheus/Grafana)
   - Rate limiting enhancements
   - API key rotation system

4. **Data Pipeline Enhancements**
   - Automated data refresh from external sources
   - Data quality monitoring and alerting
   - Automated retraining pipeline
   - Model A/B testing infrastructure

---

## Deployment Readiness

The system is production-ready for:
- ✅ Fraud detection on incoming claims
- ✅ Network analysis for fraud ring detection
- ✅ Explainable AI decisions
- ✅ Multi-agent investigation workflow
- ✅ Real-time updates via WebSocket
- ✅ Batch processing capabilities
- ✅ Authentication and authorization
- ✅ Distributed caching
- ✅ Graph persistence
- ✅ Model training and optimization

**Recommended next steps for production:**
1. Deploy infrastructure (docker-compose up -d)
2. Train model on real data (run_training_pipeline.py)
3. Set up monitoring and alerting
4. Configure production database connections
5. Deploy frontend (npm run build)
