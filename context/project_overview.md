# Project Overview - Ghost Network

**Purpose, capabilities, and workflows of the Ghost Network fraud detection system.**

---

## Purpose of the System

Ghost Network is an **insurance fraud detection platform** that uses graph intelligence to identify organized professional fraud rings. Unlike traditional systems that catch individual fraudulent claims, Ghost Network detects **networks of fraud** by analyzing connections between claims, drivers, vehicles, locations, and repair shops.

### Problem Being Solved

**Current insurance fraud systems have critical gaps:**
1. **Individual-focused:** Designed to catch individuals, not networks
2. **Late detection:** Fraud rings identified only after massive losses
3. **Black-box decisions:** Lack explainability required for legal cases
4. **High false positives:** Causes "false positive fatigue" for adjusters

**Ghost Network's solution:**
- Detect fraud at the **point of claim** using graph analysis
- Identify **hidden connections** between seemingly unrelated claims
- Provide **explainable decisions** with context from historical cases
- **Fast-track legitimate claims** (<0.05% fraud probability) for auto-payment

---

## User Workflows

### Workflow 1: Claims Adjuster (Real-time Scoring)

```
┌─────────────────────────────────────────────────────────────┐
│ 1. Claim filed via web/mobile/API                           │
└─────────────────────────────────────────────────────────────┘
                         ↓
┌─────────────────────────────────────────────────────────────┐
│ 2. Ghost Network analyzes claim (<500ms)                    │
│    - Builds graph connections                               │
│    - Runs GNN model                                         │
│    - Calculates fraud probability                           │
└─────────────────────────────────────────────────────────────┘
                         ↓
            ┌────────────┴────────────┐
            ↓                         ↓
┌──────────────────────────┐  ┌──────────────────────────┐
│ GREEN (<0.05% prob)      │  │ YELLOW/RED (>0.05% prob) │
│ "Fast-track"             │  │ "Flag for review"        │
│                          │  │                          │
│ • Auto-payment eligible  │  • Investigation required   │
│ • No manual review       │  • Evidence dossier created │
│ • Improved customer CX   │  • Assign to SIU            │
└──────────────────────────┘  └──────────────────────────┘
```

**User value:**
- **Legitimate claims:** Faster payment, better experience
- **Suspicious claims:** Prioritized for investigation with evidence

---

### Workflow 2: SIU Investigator (Network Investigation)

```
┌─────────────────────────────────────────────────────────────┐
│ 1. Alert received: Claim #12345 flagged (73% fraud prob)    │
└─────────────────────────────────────────────────────────────┘
                         ↓
┌─────────────────────────────────────────────────────────────┐
│ 2. Open Investigation Dashboard                             │
│    - View network graph showing Claim #12345 connections    │
│    - See explanation: "Connected to 3 previous claims       │
│      involving same repair shop. Pattern matches fraud       │
│      ring #47 from 2023 case files."                        │
└─────────────────────────────────────────────────────────────┘
                         ↓
┌─────────────────────────────────────────────────────────────┐
│ 3. Review AI-generated Evidence Dossier                     │
│    - Network Analyst: Found 5-node clique                  │
│    - Pattern Matcher: Matches "staged accident" pattern    │
│    - Evidence Gatherer: Collected police report, photos    │
│    - Related claims: Claim #09876, #10234, #11567           │
└─────────────────────────────────────────────────────────────┘
                         ↓
┌─────────────────────────────────────────────────────────────┐
│ 4. Investigator takes action                                │
│    - Download evidence package for legal case               │
│    - Request additional information                         │
│    - Approve denial or request more investigation           │
└─────────────────────────────────────────────────────────────┘
```

**User value:**
- **Visual evidence:** Network graph for collusion proof
- **Context:** Similar historical cases for precedent
- **Automation:** 80% of investigative work done automatically

---

### Workflow 3: Risk Manager (Pattern Discovery)

```
┌─────────────────────────────────────────────────────────────┐
│ 1. Access Analytics Dashboard                               │
└─────────────────────────────────────────────────────────────┘
                         ↓
┌─────────────────────────────────────────────────────────────┐
│ 2. View fraud trends                                        │
│    - New fraud patterns emerging in region X                │
│    - Repair shop Y showing 40% fraud rate                   │
│    - Spike in claims from geohash "abc123"                  │
└─────────────────────────────────────────────────────────────┘
                         ↓
┌─────────────────────────────────────────────────────────────┐
│ 3. Generate new business rules                              │
│    - "Auto-flag claims involving Repair Shop Y"             │
│    - "Investigate all claims from geohash prefix 'abc'"     │
└─────────────────────────────────────────────────────────────┘
                         ↓
┌─────────────────────────────────────────────────────────────┐
│ 4. Deploy rule and monitor impact                           │
└─────────────────────────────────────────────────────────────┘
```

**User value:**
- **Proactive detection:** Identify fraud rings before massive losses
- **Rule automation:** System suggests new detection rules
- **Analytics:** Track fraud patterns across business

---

## Main Capabilities

### 1. Implicit Link Generation

**What:** Automatically discover hidden connections between entities

**How:** Similarity-based linking on non-obvious attributes
- Repair shops in same city with similar claim volumes
- Locations within proximity (geohash-based)
- Vehicles of same category/year range

**Example:** Two repair shops with different names but same address, similar claim volumes → flagged as potentially connected

---

### 2. Graph Feature Extraction

**What:** Calculate real-time network features for each claim

**Features computed:**
- **Clique size:** How many tightly connected claims/entities
- **Connected component size:** Total size of connected network
- **Cycle length:** Circular money-flow patterns (red flag)
- **Centrality measures:** Betweenness (bridge nodes), PageRank
- **Community detection:** Louvain clustering for fraud rings

**Example:** Claim with high betweenness centrality + large component size → likely fraud ring connector

---

### 3. Interpretable Rule Generation

**What:** Generate human-readable decision rules

**Example output:**
```
"Flag if Score > 0.7 AND Claim part of cluster > 5 nodes
 AND connected to repair shop with fraud_rate > 0.3"
```

**Purpose:**
- Adjuster trust (transparent decisions)
- Legal compliance (explainable AI)
- Regulatory requirements (GDPR, EU AI Act)

---

### 4. Calibrated Scoring

**What:** Probability scores reflecting actual fraud risk

**Technical approach:**
- GNN model outputs probability [0.0, 1.0]
- Calibrated using Platt scaling or isotonic regression
- Thresholds optimized for business requirements

**Thresholds:**
- **< 0.05 (5%):** Whitelist - auto-pay
- **0.05 - 0.4:** Yellow flag - review pending
- **0.4 - 0.7:** Orange flag - investigate
- **> 0.7:** Red flag - high priority investigation

---

### 5. Network Visualization

**What:** Interactive graph of claim connections

**Features:**
- Force-directed layout for natural clustering
- Color-coded by risk level
- Expand/collapse for drill-down
- Highlight shortest paths between suspicious claims
- Export as evidence

**Use case:** SIU investigator needs visual proof of collusion for legal denial

---

### 6. Multi-Agent Investigation

**What:** Automated dossier generation for flagged claims

**Agent workflow:**
```
Claim flagged (fraud_prob > 0.4)
    ↓
Network Analyst Agent
    → Identifies: 5-node clique, 3 shared repair shops
    Pattern Matcher Agent
    → Matches: "staged accident pattern #47"
    Evidence Gatherer Agent
    → Collects: police report, photos, witness statements
    Report Generator Agent
    → Creates: PDF dossier with network graph
```

**Output:** Investigation-ready package for SIU reviewer

---

### 7. RAG-Powered Explainability

**What:** Contextual explanations using historical case database

**How it works:**
```
New claim flagged
    ↓
Embed claim features + graph context
    ↓
Query vector DB for similar historical cases
    ↓
Retrieve top-k cases (k=3-5)
    ↓
LLM generates explanation:
"This claim is connected to 3 previous claims involving
the same repair shop. Pattern matches fraud ring #47
from 2023 case files. Those claims were denied due to
staged accident evidence."
```

**User benefit:** Understand WHY a claim was flagged, not just THAT it was flagged

---

### 8. Privacy-First Design

**What:** GDPR/CCPA compliant by default

**Features:**
- **Hashed PII:** License numbers, VINs, contact info SHA-256 hashed
- **Geohash locations:** Precision-6 (~0.6km) instead of exact coordinates
- **Pseudonymization:** Entity IDs separate from identities
- **Data retention:** Automatic cleanup after 7 years (2555 days)
- **Encryption:** At-rest and in-transit encryption

**Compliance:** Supports EU AI Act "high-risk" AI requirements

---

## Success Metrics

### Technical Metrics
| Metric | Target | Purpose |
|--------|--------|---------|
| Fraud Detection Rate | +20% vs. baseline | Better fraud catching |
| False Positive Rate | <5% | Reduce investigator fatigue |
| Response Time | <500ms per claim | Real-time scoring |
| Whitelist Rate | >30% of claims | Auto-payment volume |

### Business Metrics
| Metric | Target | Purpose |
|--------|--------|---------|
| Loss Ratio Reduction | -15% | Fewer fraudulent payouts |
| Customer Satisfaction | +10 NPS points | Faster legitimate claims |
| Investigator Efficiency | +50% cases/investigator | Automated dossier generation |

---

## Target Market

### Primary Users
1. **SIU Investigators** (Special Investigation Unit)
   - Need: Evidence for legal denials
   - Feature: Network visualization + investigation dossiers

2. **Claims Adjusters**
   - Need: Quick fraud flags at claim submission
   - Feature: Real-time scoring + risk dashboard

3. **Risk Managers**
   - Need: Identify emerging fraud patterns
   - Feature: Analytics + rule suggestions

### Target Segment
- **Mid-market insurers** ($100M - $5B premium volume)
- Too small for enterprise solutions (Shift Technology, SAS)
- Too large for manual processes
- Open to API-based solutions vs. heavy enterprise installations

---

## Business Model

### Pricing: Managed Service (SaaS)

**Tier 1: Fast-Track Screening** - $0.10-0.25 per claim
- Automated fraud/no-fraud decision
- 24-hour SLA
- API access

**Tier 2: Investigator Support** - $0.50-1.00 per claim
- Full network analysis
- RAG-generated investigation brief
- Network visualization

**Tier 3: Full Managed Service** - $10K-50K/month minimum
- Dedicated model tuning
- White-labeled solution
- On-premise deployment option

### Revenue Example (Mid-sized insurer)
- 100,000 claims/year
- Tier 1: 80,000 @ $0.15 = $12,000/month
- Tier 2: 20,000 @ $0.75 = $15,000/month
- **Total: $27,000/month = $324,000/year**
- At 10 customers: **$3.24M ARR**
