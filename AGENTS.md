# AGENTS.md

## Goal
Run the application locally, perform authentication and API smoke tests, fix failures, and repeat until everything works.

## Rules
- Prefer the smallest safe fix.
- Do not refactor unrelated code.
- Do not remove security checks to make tests pass.
- After every change, rerun the tests.
- Stop when all checks pass.

## Environment setup
If `.env` does not exist:

Copy `.env.example` to `.env`

If secrets are missing, generate safe development values.

Required variables:

JWT_SECRET_KEY=dev_secret_key_change_me
BOOTSTRAP_ADMIN_PASSWORD=DevAdminPass123

## Startup preference
Prefer Docker if available.

Run:

docker compose up --build -d

If Docker fails:

Backend:

uvicorn main:app --reload --port 8000

Frontend:

npm install
npm run dev

## Required checks

1. Backend starts successfully
2. Frontend starts successfully
3. Register normal user works
4. Login works
5. Registered user cannot become admin
6. Protected route requires token
7. Protected route accepts valid token
8. WebSocket rejects invalid token
9. WebSocket accepts valid token

## Reporting

Return:

- commands executed
- failures found
- fixes applied
- final system status

## Current Handoff State (2026-03-07)

Use this to avoid rediscovering the current working setup in the next AI session.

- Local backend entrypoint:
  - `./.venv/bin/uvicorn backend.api.main:app --host 127.0.0.1 --port 8000`
- Local frontend entrypoint:
  - `cd frontend && npm run dev -- --host 127.0.0.1`
- Local smoke test:
  - `./scripts/smoke_test.sh`
- Working frontend URL:
  - `http://127.0.0.1:3000`
- Working backend URL:
  - `http://127.0.0.1:8000`

Important known-good behavior:

- The frontend now requires login before accessing claims and graph pages.
- Login page path: `/login`
- Default dev credentials used in validation:
  - username: `networkdemo`
  - password: `TestPass123!`
- Claim submission must include `claim_id`; the frontend generates one automatically.
- The graph page is claim-centric and uses `GET /api/v1/claims/{claim_id}/network`.
- The UI graph shows backend network entities, not trained GNN internals.

Important backend fixes already in repo:

- `backend/api/routes/explainability.py`
  - auth dependency import fixed
- `backend/api/schemas/claim.py`
  - naive/aware datetime validation fixed
- `backend/api/routes/claims.py`
  - shared-entity counting fixed for NetworkX multigraph iteration
- `backend/core/feature_extractor.py`
  - multigraph neighbor iteration fixed

Important frontend files for the working local flow:

- `frontend/src/pages/Login.tsx`
- `frontend/src/App.tsx`
- `frontend/src/components/Layout.tsx`
- `frontend/src/pages/ClaimSubmit.tsx`
- `frontend/src/pages/NetworkViz.tsx`

Isambard status as of 2026-03-07:

- Quick GPU training smoke test succeeded on Isambard.
- Successful Slurm job: `2669754`
- Result summary:
  - best epoch: `4`
  - best val loss: `0.5147`
  - test AUC: `0.4817`
- Treat that as a pipeline validation run, not a strong production model.
