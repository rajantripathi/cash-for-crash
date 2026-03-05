# LOAD_CONTEXT.md - AI Model Startup Instructions

**READ THIS FIRST: Instructions for any AI model starting work on this project.**

---

## 🚀 Quick Start for New AI Model

You are an AI assistant continuing development on **Ghost Network**, a graph-based insurance fraud detection system. Before making any changes, you MUST:

### Step 1: Read the Context (IN ORDER)

Read these files to understand the project:

```
1. CLAUDE.md                  ← START HERE (coding conventions, architecture rules)
2. architecture.md            ← System architecture and components
3. context/project_overview.md ← Purpose, workflows, capabilities
4. context/technical_decisions.md ← Why we made specific tech choices
5. context/current_state.md   ← What's built, what's missing (CRITICAL)
6. tasks.md                   ← Prioritized next tasks
```

### Step 2: Understand Current State

**Project Status:** ~20% complete - Early Development

**What Works:**
- ✅ Graph schema definitions (`backend/data/schema.py`)
- ✅ Graph builder (`backend/core/graph_builder.py`)
- ✅ GNN models (`backend/core/gnn_model.py`)
- ✅ Project structure and dependencies

**What's Missing (Priority Order):**
1. ⭐ `backend/core/feature_extractor.py` - CREATE THIS NEXT
2. ⭐ `backend/core/scorer.py` - Core scoring logic
3. ⭐ `backend/api/main.py` + routes - API endpoints
4. `backend/rag/` - Entire RAG system
5. `backend/agents/` - Multi-agent system
6. `frontend/` - React UI
7. Tests - Most tests not written

### Step 3: Check Recent Changes

Before making changes, check what was recently modified:

```bash
# List recently modified files
find "/Users/Freelance Project/cash for crash" -type f -name "*.py" -mtime -7
```

### Step 4: Follow Development Rules

**CRITICAL: Read CLAUDE.md before writing any code**

Key rules:
- Use `NodeType` and `EdgeType` enums, never strings
- Hash all PII with `hash_sensitive_value()`
- Use geohash precision-6 for locations
- Follow Google-style docstrings
- No hardcoded config (use environment variables)

### Step 5: Pick a Task from tasks.md

Do NOT pick random tasks. Follow the prioritized order in `tasks.md`:

**Current Priority:**
1. **Task 1.1:** Create `feature_extractor.py` (HIGHEST PRIORITY)
2. **Task 1.2:** Create `scorer.py`
3. **Task 1.3:** Create API endpoints

---

## 📋 Essential Context Summary

### Project Goal
Graph-based insurance fraud detection using:
- **GNNs** (GraphSAGE/GAT) for network-aware fraud scoring
- **RAG** for explainable AI decisions
- **Multi-agent systems** for automated investigation
- **Privacy-first design** for GDPR/CCPA compliance

### Tech Stack
- **AI/ML:** PyTorch Geometric, NetworkX, scikit-learn
- **Graph DB:** Neo4j
- **Vector DB:** ChromaDB (or Weaviate)
- **API:** FastAPI
- **Agents:** LangGraph
- **Frontend:** React (planned)

### Key Files to Know

| File | Purpose | Status |
|------|---------|--------|
| `backend/data/schema.py` | Graph node/edge definitions | ✅ Complete |
| `backend/core/graph_builder.py` | Build graphs from claims | ✅ Complete |
| `backend/core/gnn_model.py` | GraphSAGE/GAT models | ✅ Complete |
| `backend/core/feature_extractor.py` | Graph features | ❌ MISSING - Create this |
| `backend/core/scorer.py` | Fraud scoring logic | ❌ MISSING |
| `backend/api/main.py` | FastAPI app | ❌ MISSING |
| `backend/rag/` | Vector store + explainer | ❌ EMPTY |
| `backend/agents/` | Multi-agent system | ❌ EMPTY |

### Critical Architectural Rules

1. **Privacy First:** Never store raw PII - always hash
   ```python
   from backend.data.schema import hash_sensitive_value
   driver_id = hash_sensitive_value(license_number)
   ```

2. **Use Enums:** Never use string literals for types
   ```python
   # Good
   from backend.data.schema import NodeType
   node_type = NodeType.CLAIM

   # Bad
   node_type = "claim"
   ```

3. **Graph Construction Order:**
   ```python
   builder = GraphBuilder()
   # 1. Add all claims first
   for claim in claims:
       builder.add_claim(claim)
   # 2. THEN generate implicit links
   builder.generate_implicit_links()
   ```

4. **Configuration via Environment:**
   ```python
   from pydantic_settings import BaseSettings
   # All config in .env, never hardcode
   ```

---

## 🎯 What to Work On Next

### Immediate Priority (Do This First)

**Task: Create `backend/core/feature_extractor.py`**

Why: This is the highest priority missing component. The scorer and API both depend on it.

What to implement:
1. `GraphFeatureExtractor` class with:
   - `extract_all_features(claim_id)` - Main extraction
   - Centrality features (degree, betweenness, PageRank)
   - Community features (component size, cliques)
   - Structural features (clustering, cycles)
   - Neighborhood features (neighbor counts)
   - Path features (shortest paths)

2. `FeatureAggregator` class for batch processing

3. `GraphStatistics` class for anomaly detection

See `tasks.md` Task 1.1 for detailed subtasks.

### After Feature Extractor

**Task: Create `backend/core/scorer.py`**

Combines GNN output + graph features for final fraud probability.

**Task: Create API endpoints**

FastAPI routes for claim scoring.

See `tasks.md` for full task list.

---

## 📁 Project Structure

```
ghost-network/
├── CLAUDE.md                 ← READ THIS (coding rules)
├── architecture.md           ← System architecture
├── tasks.md                  ← Prioritized development tasks
├── README.md                 ← Project overview
├── requirements.txt          ← Python dependencies
├── docker-compose.yml        ← All services
├── .env.example              ← Config template
├── context/
│   ├── project_overview.md   ← Purpose and workflows
│   ├── technical_decisions.md← Tech choices and why
│   └── current_state.md      ← Implementation status
├── backend/
│   ├── api/
│   │   ├── main.py           ← TODO: Create this
│   │   ├── routes/
│   │   │   └── claims.py     ← TODO: Create this
│   │   └── schemas/
│   │       └── claim.py      ← TODO: Create this
│   ├── core/
│   │   ├── graph_builder.py  ✅ Complete
│   │   ├── gnn_model.py      ✅ Complete
│   │   ├── feature_extractor.py ← TODO: Create this NEXT
│   │   └── scorer.py         ← TODO: Create this
│   ├── agents/               ← TODO: Entire directory
│   ├── rag/                  ← TODO: Entire directory
│   └── data/
│       └── schema.py         ✅ Complete
├── frontend/                 ← TODO: Entire directory
├── models/
│   ├── gnn/                  ← TODO: Training scripts
│   └── classifiers/          ← TODO: Final classifier
├── data/
│   ├── raw/                  ← Empty, needs data
│   ├── processed/            ← Empty
│   └── embeddings/           ← Empty
├── tests/                    ← TODO: Write tests
└── notebooks/                ← TODO: Analysis notebooks
```

---

## 🔧 Development Setup

```bash
# 1. Navigate to project
cd "/Users/Freelance Project/cash for crash"

# 2. Create .env file
cp .env.example .env
# Edit .env with your API keys (especially OPENAI_API_KEY)

# 3. Start infrastructure
docker-compose up -d postgres redis neo4j chromadb

# 4. Install Python dependencies
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# 5. Verify imports work
python -c "from backend.core.graph_builder import GraphBuilder; print('OK')"
```

---

## ⚠️ Common Pitfalls to Avoid

### 1. Using String Literals for Types
❌ **WRONG:**
```python
if node_data["node_type"] == "claim":
    ...
```

✅ **RIGHT:**
```python
from backend.data.schema import NodeType
if node_data["node_type"] == NodeType.CLAIM.value:
    ...
```

### 2. Not Hashing PII
❌ **WRONG:**
```python
driver_id = driver_data["license_number"]
```

✅ **RIGHT:**
```python
from backend.data.schema import hash_sensitive_value
driver_id = hash_sensitive_value(driver_data["license_number"])
```

### 3. Wrong Graph Construction Order
❌ **WRONG:**
```python
builder.add_claim(claim1)
builder.generate_implicit_links()  # Too early!
builder.add_claim(claim2)
```

✅ **RIGHT:**
```python
builder.add_claim(claim1)
builder.add_claim(claim2)
builder.generate_implicit_links()  # After all claims
```

### 4. Hardcoding Configuration
❌ **WRONG:**
```python
NEO4J_URI = "bolt://localhost:7687"
```

✅ **RIGHT:**
```python
from pydantic_settings import BaseSettings
class Settings(BaseSettings):
    NEO4J_URI: str
    # In .env: NEO4J_URI=bolt://localhost:7687
```

### 5. Skipping Docstrings
❌ **WRONG:**
```python
def extract_features(claim_id):
    features = {...}
    return features
```

✅ **RIGHT:**
```python
def extract_features(claim_id: str) -> Dict[str, float]:
    """Extract graph features for a claim.

    Args:
        claim_id: The claim to extract features for

    Returns:
        Dictionary of feature names to values
    """
    features = {...}
    return features
```

---

## 🔍 How to Find Things

### Looking for a specific function?

```bash
# Search for function definition
grep -r "def add_claim" "/Users/Freelance Project/cash for crash/backend"
```

### Looking for data structures?

```bash
# Find all dataclasses
grep -r "@dataclass" "/Users/Freelance Project/cash for crash/backend"
```

### Looking for enum values?

```bash
# Find all enums
grep -r "class.*Enum" "/Users/Freelance Project/cash for crash/backend"
```

---

## 📝 Making Changes

### Before Writing Code

1. **Check if it already exists:**
   ```bash
   find "/Users/Freelance Project/cash for crash" -name "*.py" | xargs grep -l "ClassName"
   ```

2. **Read the related files:**
   - Adding to graph? Read `graph_builder.py`
   - Creating API endpoint? Read existing routes (if any)
   - Adding GNN code? Read `gnn_model.py`

3. **Follow existing patterns:**
   - Match import ordering (stdlib → third-party → local)
   - Use same naming conventions
   - Match docstring style

### After Writing Code

1. **Format code:**
   ```bash
   black backend/
   ruff check backend/ --fix
   ```

2. **Type check:**
   ```bash
   mypy backend/
   ```

3. **Run tests:**
   ```bash
   pytest tests/ -v
   ```

---

## 🚨 When You're Stuck

### Check These Files (In Order)

1. `context/current_state.md` - What's implemented?
2. `architecture.md` - How components connect?
3. `CLAUDE.md` - Coding rules and patterns
4. `context/technical_decisions.md` - Why we chose X over Y?

### Still Stuck?

1. Look at existing implementations:
   - `graph_builder.py` shows how to build graphs
   - `gnn_model.py` shows how to structure ML code
   - `schema.py` shows dataclass patterns

2. Check dependencies in `requirements.txt`

3. Run existing code to understand behavior:
   ```python
   from backend.core.graph_builder import GraphBuilder
   builder = GraphBuilder()
   # Explore methods with dir() or help()
   ```

---

## ✅ Checklist Before Submitting Changes

- [ ] Read `CLAUDE.md` and followed conventions
- [ ] Used enums (NodeType, EdgeType) not strings
- [ ] Hashed all PII with `hash_sensitive_value()`
- [ ] Added docstrings (Google style)
- [ ] Formatted code with `black`
- [ ] Type-checked with `mypy`
- [ ] Added unit tests (if applicable)
- [ ] Updated `context/current_state.md` if creating new file
- [ ] Verified imports work (`python -c "from backend..."`)

---

## 📊 Current Project Health

**Code Coverage:** ~5% (only scaffolding)

**Test Status:** 0 tests written

**Documentation:** ✅ Comprehensive (you're reading it!)

**Deployment Status:** Development only (not production-ready)

**Known Issues:**
- No training data
- No authentication
- No error handling
- No monitoring
- No frontend

**Blockers:** None - can continue development

---

## 🎓 Domain Knowledge Needed

### Insurance Fraud Types

1. **Staged Accidents:** Deliberately caused accidents
2. **False Injury:** Exaggerated or fake injuries
3. **Repair Shop Fraud:** Inflated repair costs
4. **Witness Fraud:** Paid or fake witnesses
5. **Premium Fraud:** Lying on applications

### Graph Concepts

- **Clique:** Fully connected subgraph (potential fraud ring)
- **Bridge Node:** Connects otherwise disconnected components
- **Centrality:** Importance measure (PageRank, betweenness)
- **Community Detection:** Louvain algorithm for finding groups

### GNN Concepts

- **GraphSAGE:** Sample and aggregate neighbors
- **GAT:** Graph attention (weighted neighbor importance)
- **Node Embedding:** Learned node representation
- **Link Prediction:** Predict edges between nodes

---

## 📞 Need More Help?

The documentation hierarchy:
1. **This file** (LOAD_CONTEXT.md) - Startup guide
2. **CLAUDE.md** - Coding rules and patterns
3. **architecture.md** - System design
4. **context/current_state.md** - What's built
5. **tasks.md** - What to build next

If you still have questions after reading all documentation:
- Check existing code for patterns
- Look at test files (if written)
- Experiment with small examples

---

## 🔄 Last Updated

**Date:** 2025-03-05
**Project Status:** ~20% complete
**Next Task:** Create `backend/core/feature_extractor.py`
**Estimated Time to POC:** 6-8 weeks

---

**Welcome to Ghost Network! Let's build something great. 🚀**
