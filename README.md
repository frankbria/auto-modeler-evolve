# AutoModeler

[![CI](https://github.com/frankbria/auto-modeler-evolve/actions/workflows/ci.yml/badge.svg)](https://github.com/frankbria/auto-modeler-evolve/actions/workflows/ci.yml)
[![Backend tests](https://github.com/frankbria/auto-modeler-evolve/actions/workflows/backend-tests.yml/badge.svg)](https://github.com/frankbria/auto-modeler-evolve/actions/workflows/backend-tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

> Upload a spreadsheet, chat about it, train and compare ML models, and serve predictions from your own AutoModeler server. No code required.

Built for **business analysts** who know their data but don't write code. AutoModeler
is a self-hosted web app: a FastAPI backend and a Next.js frontend that you run
yourself. Every user signs up for an account on that instance.

## What it does

1. **Upload** a CSV or Excel (`.xlsx`) file, a public Google Sheets or CSV link, or a
   table from a SQLite database file, or start from one of the bundled sample datasets.
   AutoModeler profiles it on upload: row and column counts, types, summary statistics,
   distributions, outliers and correlations.
2. **Explore** in plain English: "Which products are trending up?" returns charts and
   statistics computed locally with pandas.
3. **Shape** features: say "suggest features" or "apply transformations".
4. **Model**: train and compare several algorithms (see [Tech stack](#tech-stack)),
   with plain-English comparisons, tuning and cross-validation.
5. **Validate**: cross-validation, confusion matrices, feature importance, per-row
   contribution estimates and per-segment performance.
6. **Deploy**: one click publishes a model as a prediction endpoint
   (`/api/predict/{id}`) and a shareable dashboard page (`/predict/{id}`). Both are served
   by the same AutoModeler backend you are running. Nothing is sent to an outside
   hosting service, and deploying costs nothing beyond running your own server. You can
   also export a deployment as a standalone FastAPI service (`.zip`) or download a
   Python or JavaScript client.

### Deployed models are public unless you add a key

Prediction endpoints and dashboard pages need no AutoModeler login. Anyone who can
reach your server and knows a deployment's id can call it, unless you turn on the
per-deployment API key. Per-deployment rate limits are kept in memory.

## AI provider, keys and what is sent

AutoModeler uses one AI provider, **Anthropic**, through the `anthropic` Python SDK.
Every call uses `claude-haiku-4-5-20251001` (the query parser's model can be changed
with `QUERY_MODEL`).

- **Key:** set `ANTHROPIC_API_KEY` in the backend's environment. Calls are billed to
  that Anthropic account. The backend does not read `claude auth login` credentials.
- **Without a key** the app still uploads, profiles, trains, validates and deploys.
  Chat replies with "AI service is not configured", and the other AI-written text
  (upload insights, the data dictionary, project and training narratives) falls back to
  built-in wording.
- **What goes to Anthropic when a key is set:**
  - the project name and description, and the dataset's filename and row and column counts
  - every column's name and type, with summary statistics such as mean and missing %
  - correlation summaries, model metrics and deployment usage counts
  - up to 3 sample values per column, for the data dictionary
  - the last 30 chat messages, plus results the chat computed locally for your
    question, which can include individual values (for example top and bottom rows)

  The app does not upload whole files to Anthropic. Your data is profiled and modelled
  on your own server.

## Tech stack

| Layer | Technology |
|-------|-----------|
| Backend | Python 3.12+, FastAPI, SQLModel on SQLite |
| Auth | Email and password accounts (bcrypt), JWT bearer tokens |
| ML | scikit-learn, XGBoost, LightGBM, imbalanced-learn, pandas, numpy, scipy |
| LLM | Anthropic SDK, Claude Haiku 4.5 |
| Frontend | Next.js 16, React 19, TypeScript |
| UI | shadcn/ui (base-nova style on Base UI), Tailwind CSS 4, Hugeicons |
| Charts / state | Recharts, Zustand |
| Package managers | uv (backend), npm (frontend) |

Algorithms: linear and logistic regression, random forest, gradient boosting, XGBoost,
LightGBM, a small neural network (MLP), and voting and stacking ensembles. XGBoost and
LightGBM are used only when they import successfully.

## Getting started

### Prerequisites

- Python 3.12+ and [uv](https://docs.astral.sh/uv/)
- Node.js 20.9 or later (CI uses Node 22)
- Optional: an Anthropic API key, for chat and AI-written text

### Backend

```bash
cd src/backend
uv sync
export AUTH_SECRET="$(python3 -c 'import secrets; print(secrets.token_urlsafe(48))')"
export ANTHROPIC_API_KEY=sk-ant-...   # optional
uv run uvicorn main:app --reload --port 8000
```

The backend does not load `.env` files on its own: export the variables in your shell
or pass them however you start the process. [`src/backend/.env.example`](src/backend/.env.example)
lists them all. Set `AUTH_SECRET` for any shared or deployed instance: without it the
backend signs tokens with a built-in development secret (and logs a warning), so anyone
could forge a login.

Other settings:

| Variable | Default | Purpose |
|----------|---------|---------|
| `AUTH_TOKEN_EXPIRE_MINUTES` | 10080 (7 days) | Login token lifetime |
| `CORS_ORIGINS` | `http://localhost:3000` | Allowed frontend origins (comma-separated) |
| `MAX_UPLOAD_SIZE_MB` | 100 | Upload size limit (HTTP 413 above it) |
| `WEBHOOK_SECRET_KEY` | `AUTH_SECRET` | Encrypts stored webhook signing secrets |
| `DATA_DIR` | `src/backend/data` | Where uploads, models and deployments are stored |
| `QUERY_MODEL` | `claude-haiku-4-5-20251001` | Model for natural-language queries |
| `LOG_LEVEL` | `INFO` | Log level |

### Frontend

```bash
cd src/frontend
npm install
npm run dev
```

Open `http://localhost:3000` and create an account on the sign-in page. The frontend
expects the backend at `http://localhost:8000`; set `NEXT_PUBLIC_API_URL` to change it.

### What it writes

- A SQLite database at `src/backend/data/automodeler.db`. This path ignores `DATA_DIR`.
- Uploaded files, trained models (`joblib`), deployment pipelines, batch outputs and a
  rotating log (`logs/app.log`) under `DATA_DIR`.
- A background thread checks every minute for scheduled batch predictions and weekly
  digests.

### Outbound requests

The backend makes outbound requests only:
- to Anthropic, when a key is set
- to fetch a Google Sheets or CSV link you import
- for webhooks you register, which receive an HMAC-signed POST, including the weekly digest

Import links and webhook URLs pass a guard that refuses private and loopback
addresses. There is no telemetry.

`python -m core.backup backup|restore <path>` (run from `src/backend`) backs up and
restores the data. See [src/backend/docs/BACKUP.md](src/backend/docs/BACKUP.md).

### Running tests

```bash
# Backend (pytest, pytest-bdd; the Anthropic SDK is mocked)
cd src/backend
uv run pytest

# Frontend unit tests (Jest)
cd src/frontend
npm test

# End-to-end (Playwright, Chromium; starts both servers itself)
npm run test:e2e
```

## API overview

About 260 routes. These are the main ones (`{id}` is a project id unless noted):

| Endpoint | Purpose |
|----------|---------|
| `POST /api/auth/register`, `POST /api/auth/login` | Create an account, sign in |
| `POST /api/chat/{project_id}` | Streamed chat (SSE) |
| `POST /api/data/upload` | CSV or Excel upload and profiling |
| `POST /api/data/upload-url` | Import a public Google Sheets or CSV link |
| `GET /api/data/{id}/profile` | Data quality report |
| `POST /api/data/{id}/query` | Natural-language data queries |
| `GET /api/features/{id}/suggestions` | Feature suggestions |
| `POST /api/features/{id}/apply` | Apply transformations |
| `POST /api/models/{id}/train` | Train models |
| `GET /api/models/{id}/compare` | Compare trained models |
| `GET /api/models/{run_id}/segment-performance` | Per-segment R² or accuracy |
| `GET /api/validate/{run_id}/explain` | Feature importance and contribution estimates (a linear approximation, not SHAP) |
| `GET /api/models/{run_id}/report` | PDF model report |
| `POST /api/deploy/{run_id}` | Deploy a model |
| `POST /api/predict/{deployment_id}` | Make a prediction (public unless an API key is on) |
| `POST /api/predict/{deployment_id}/batch` | Batch predictions from a CSV |
| `GET /health` | Health check |

## Conversational capabilities

Many chat requests run an analysis locally and show the result as a card beside the
reply. Examples:

| Say something like... | What happens |
|-----------------------|-------------|
| "suggest features" / "recommend transformations" | A `FeatureSuggestCard` with transform badges and an Apply All button |
| "apply the feature suggestions" | Applies them and shows a `FeaturesAppliedCard` |
| "how does my model perform by region?" | A `SegmentPerformanceCard` with per-group R² or accuracy |
| "generate a report" / "pdf report" | A `ReportReadyCard` with a download link |

## Project structure

```
src/
├── backend/
│   ├── api/        # FastAPI routers: auth, projects, data, chat, features, models,
│   │               # validation, deploy, templates, analysis_templates
│   ├── auth/       # JWT and password handling, owner checks
│   ├── chat/       # LLM prompts, narration, orchestration
│   ├── core/       # analysis, training, validation, deployment, scheduler,
│   │               # webhooks, backup, SSRF and path guards, storage
│   ├── models/     # SQLModel tables
│   ├── tests/      # pytest and pytest-bdd
│   ├── db.py
│   └── main.py     # app entry point (main:app)
└── frontend/
    ├── app/        # pages: /, /login, /project/[id], /predict/[id]
    ├── components/
    ├── lib/        # API client, Zustand store, types
    ├── __tests__/  # Jest
    └── e2e/        # Playwright
scripts/            # code-evolve orchestration (evolve.sh and helpers)
```

## How it's built

AutoModeler is built with [code-evolve](https://github.com/frankbria/code-evolve), a
framework in which an AI agent reads `vision.md` and `spec.md` and implements features
session by session. `JOURNAL.md` is the build log.

`.github/workflows/evolve.yml` runs a session **every day at 04:00 UTC** (and on manual
dispatch). It runs Claude Code with the repository's `ANTHROPIC_API_KEY` secret, so each
run is billed, and it commits, tags and pushes to `main` and comments on and closes
issues. To run a session locally, use `./scripts/evolve.sh` with the Claude Code CLI
signed in (`claude auth login` or `CLAUDE_CODE_OAUTH_TOKEN`).

## Status

Every item in `spec.md` is checked. Further work comes from code-evolve sessions and
GitHub issues. The backend, frontend and end-to-end suites run in CI on every push and
pull request; see the [Actions tab](https://github.com/frankbria/auto-modeler-evolve/actions)
for current results.

Known gap: `.xls` files are accepted but read with `openpyxl`, which handles only
`.xlsx`, so legacy `.xls` uploads will probably fail. Save as `.xlsx` or CSV.

## Contributing

Open an issue or pull request. Pull requests run the CI, backend, end-to-end and
security-audit workflows. Pull requests from people that touch more than a few lines
also get an automated LLM review. `CLAUDE.md` describes the code's patterns and rules.

## License

[MIT](LICENSE)
