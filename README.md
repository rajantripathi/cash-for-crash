# Cash for Crash - Graph-Based Insurance Fraud Detection

<!-- badges-start -->
![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)
![Python](https://img.shields.io/badge/python-3.11-blue.svg)
![Last Commit](https://img.shields.io/github/last-commit/rajantripathi/cash-for-crash)
![Stars](https://img.shields.io/github/stars/rajantripathi/cash-for-crash?style=social)
![Issues](https://img.shields.io/github/issues/rajantripathi/cash-for-crash)
![Code Style: ruff](https://img.shields.io/badge/code%20style-ruff-261230.svg)
![gnn](https://img.shields.io/badge/gnn-informational.svg)
![fraud-detection](https://img.shields.io/badge/fraud--detection-informational.svg)
![multi-agent](https://img.shields.io/badge/multi--agent-informational.svg)
<!-- badges-end -->


Enterprise insurance-fraud detection prototype combining graph analytics, GNN-based risk scoring, retrieval-grounded explanations, and an investigation workflow.

The project is designed around a realistic claims-intelligence pattern: model the relationships between claims, drivers, vehicles, locations, repair shops, and witnesses; score suspicious graph patterns; then generate an evidence-backed investigation summary for a human fraud analyst.

## Enterprise Relevance

- Graph-first modelling for connected insurance entities and implicit relationships
- GNN-oriented fraud scoring for network-aware risk signals
- RAG layer for explanation from historical cases and policy notes
- Multi-agent workflow for analyst-style investigation handoff
- API-first architecture suitable for integration with claims platforms

## Scope

This is a technical prototype, not a regulated fraud decisioning product. A production deployment would require real claims data integration, calibrated thresholds, model-risk review, privacy impact assessment, monitoring, and human approval before adverse action.

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        User Interface                        │
│  Network Visualization (Viz.js) + Risk Dashboard + Chat      │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│                         API Layer                            │
│  FastAPI + WebSocket (real-time updates)                     │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│                    Multi-Agent Orchestrator                  │
│  LangGraph coordinates: Network Analyst + Pattern Matcher    │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│                      Analysis Layer                          │
│  ┌─────────────┐  ┌──────────────┐  ┌──────────────┐        │
│  │ GNN Engine  │  │Graph Database│  │ RAG System   │        │
│  │(PyG)        │  │ (Neo4j)      │  │(ChromaDB)    │        │
│  └─────────────┘  └──────────────┘  └──────────────┘        │
└─────────────────────────────────────────────────────────────┘
```

## Features

- **GNN-based fraud detection**: GraphSAGE/GAT-oriented models for network-aware fraud scoring
- **Implicit link discovery**: Hidden connections between claims, entities, locations, and repair networks
- **RAG-powered explainability**: Contextual explanations from historical case notes and policy evidence
- **Multi-agent investigation**: Automated dossier generation for analyst review
- **Interactive processing path**: API and WebSocket flow for prototype claim scoring and investigation updates
- **Privacy-aware data model**: Hashed identifiers and separation of raw entity attributes from graph features

## Quick Start

### Using Docker Compose

```bash
cp .env.example .env
docker-compose up -d
```

### Local Development

```bash
# Install dependencies
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Start Neo4j (using Docker)
docker run -d \
  --name neo4j \
  -p 7474:7474 -p 7687:7687 \
  -e NEO4J_AUTH=neo4j/change_me \
  neo4j:5.15-community

# Start ChromaDB
docker run -d --name chromadb -p 8001:8000 chromadb/chroma:0.4.22

# Run API
uvicorn backend.api.main:app --reload
```

## API Endpoints

```bash
# Score a claim
curl -X POST http://localhost:8000/api/v1/claims/score \
  -H "Content-Type: application/json" \
  -d @data/sample_claim.json

# Get investigation details
curl http://localhost:8000/api/v1/investigation/{claim_id}

# Get network visualization data
curl http://localhost:8000/api/v1/network/{claim_id}
```

## Graph Schema

**Node Types:**
- Claim (amount, date, type, status)
- Driver (age, license_hash, risk_score)
- Vehicle (make, model, year, vin_hash)
- Location (lat, lon, geohash)
- RepairShop (name_hash, address, tier)
- Witness (contact_hash, relationship)

**Edge Types:**
- Claim → Driver (filed_by)
- Claim → Vehicle (involved)
- Claim → Location (occurred_at)
- Claim → RepairShop (assigned_to)
- Driver → Vehicle (owns)
- RepairShop → RepairShop (implicit similarity)

## Testing

```bash
# Unit tests
pytest tests/ -v

# With coverage
pytest tests/ --cov=backend --cov-report=html

# Integration tests
pytest tests/integration/ -v
```

## Development

```bash
# Format code
black backend/ tests/
ruff check backend/ tests/

# Type check
mypy backend/

# Run Jupyter
docker-compose up jupyter
# Open http://localhost:8888
```

## License

MIT
