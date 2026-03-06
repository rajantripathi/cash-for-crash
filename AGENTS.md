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
