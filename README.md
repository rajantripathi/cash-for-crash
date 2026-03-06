# Cash for Crash: Graph-Based Insurance Fraud Detection

A modern fraud detection system using Graph Neural Networks (GNNs), RAG-powered explainability, and multi-agent investigation workflow.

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

- **GNN-based Fraud Detection**: GraphSAGE/GAT models for network-aware fraud scoring
- **Implicit Link Discovery**: Detect hidden connections between entities
- **RAG-Powered Explainability**: Contextual explanations from historical cases
- **Multi-Agent Investigation**: Automated dossier generation
- **Real-time Processing**: <500ms latency per claim
- **Privacy-First**: GDPR/CCPA compliant by design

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
  -e NEO4J_AUTH=neo4j/<strong-password> \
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

## HPC Training

Use the supercomputer for training only. Keep API and frontend development local.

```bash
# 1. Upload repo and processed data to the cluster
bash scripts/isambard/deploy.sh
REMOTE_HOST=user@cluster bash scripts/isambard/upload_data.sh \
  data/processed/training_claims.json \
  '$SCRATCH/ghost-network/data/processed'

# 2. On the cluster, create the training-only environment
cd $SCRATCH/ghost-network/repo
bash scripts/isambard/setup_env.sh

# 3. Submit a single-GPU baseline run
sbatch slurm/train_gpu.slurm

# 4. Submit single-node multi-GPU training
sbatch slurm/train_multi_gpu.slurm
```

Standardized Slurm environment variables:

- `DATA_PATH` - shared dataset path on cluster storage
- `RUN_DIR` - unique run directory
- `CHECKPOINT_DIR` - checkpoint output directory
- `LOG_DIR` - TensorBoard and training logs
- `MODEL_TYPE` - defaults to `graphsage`
- `PRESET` - defaults to `large`
- `NUM_EPOCHS` - defaults to `200`
- `BATCH_SIZE` - defaults to `64`
- `NUM_WORKERS` - defaults to `8`

Each run stores artifacts outside the repo checkout under the run directory and keeps:

- `best_model.pt`
- `final_model.pt`
- `training_result.json`
- TensorBoard logs
- `stdout.log` and `stderr.log`

## Building Training Data

For insurer warehouse exports, first map the joined claim extract into the
repo training schema before sending it to the VM or cluster.

```bash
python scripts/build_training_corpus.py \
  --input data/raw/insurer_joined_claims.json \
  --mapping-config context/insurer_mapping_config.example.json \
  --output data/processed/training_claims.json \
  --summary-output data/processed/training_claims_summary.json
```

Reference material:

- [insurer_training_mapping.md](/Users/Freelance%20Project/cash%20for%20crash/context/insurer_training_mapping.md)
- [insurer_mapping_config.example.json](/Users/Freelance%20Project/cash%20for%20crash/context/insurer_mapping_config.example.json)

## Training

### Local Training

```bash
# Quick test
python train_model.py --data_path data/raw/claims.json --preset quick_test

# Full training
python train_model.py --data_path data/raw/claims.json --preset medium --model_type graphsage
```

## License

MIT
