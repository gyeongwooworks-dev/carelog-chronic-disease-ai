<div align="center">

[English](README.md) | [한국어](README.ko.md)

<img src="assets/logo.png" alt="CareLog Logo" width="120" />

# CareLog

### A Lifestyle-Habit Challenge Platform for Chronic Disease Management

**"Everyday care, a record of your health."**

An AI-powered, integrated healthcare platform that predicts the risk of hypertension, diabetes, and dyslipidemia, and helps users improve their lifestyle habits.

> 📌 This is a personal fork, maintained for portfolio purposes, of a team project. Original repository: [AI-HealthCare-03/AH_03_01](https://github.com/AI-HealthCare-03/AH_03_01). All credit for the original team effort belongs to the team listed in [Section 10](#10-team-).

[![Live](https://img.shields.io/badge/Live-carelog.ai.kr-2ea44f?style=flat-square)](https://carelog.ai.kr/)
![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=flat-square&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-async-009688?style=flat-square&logo=fastapi&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-PGVector-336791?style=flat-square&logo=postgresql&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-RAG-1C3C3C?style=flat-square)

🔗 **Live URL**: https://carelog.ai.kr/

</div>

---

## 📑 Table of Contents

1. [Project Overview](#1-project-overview-)
2. [Core Features](#2-core-features-)
3. [Tech Stack](#3-tech-stack-)
4. [System Architecture](#4-system-architecture-)
5. [Implementation Highlights — How It Was Built](#5-implementation-highlights--how-it-was-built-)
6. [Project Structure](#6-project-structure-)
7. [Installation & Setup](#7-installation--setup-)
8. [Testing & Quality Management](#8-testing--quality-management-)
9. [Development Guide](#9-development-guide-)
10. [Team](#10-team-)

---

## 1. Project Overview 📝

Chronic disease is **closely tied to lifestyle habits** — diet, exercise, sleep — yet existing health-management apps are largely record-keeping tools, which limits their ability to drive sustained engagement.

**CareLog** aims to predict chronic disease risk from lifestyle-habit information that users can easily enter, and to complete a self-management loop of **prediction → tracking → challenge** built on those results.

> ⚠️ This service's risk predictions and health information are **not a medical diagnosis**; accurate diagnosis and treatment should be sought from a medical professional. A disclaimer is displayed on every risk/guidance screen.

---

## 2. Core Features ⚒️

| Feature | Description | Implementation |
|---|---|---|
| 🔐 **Authentication** | Sign-up/login, Kakao social login (Korea's dominant messaging-app SNS login) | JWT (Access + Refresh) · bcrypt hashing · Redis blacklist logout · lockout after 5 failed attempts |
| 📊 **Chronic Disease Risk Prediction** | Hypertension, diabetes, and dyslipidemia risk | KNHANES-based CatBoost + LightGBM sex-stratified models · SHAP top-5 contributing factors · 0–100 score |
| 📈 **Health Tracking Dashboard** | Visualizes health/behavioral data, tracks changes in prediction results | 7-step multi-step input form · status assessment based on clinical guidelines · trend graphs · monthly report (PDF) |
| 💬 **AI Chatbot (RAG)** | Health consultation grounded in medical knowledge | LangGraph: Prefilter → hybrid retrieval → 2-stage quality evaluation · real-time SSE streaming |
| 📷 **Challenge Photo Verification** | Automatic photo-based challenge verification | SigLIP2 zero-shot classification · asynchronous processing via Redis queue |
| 🏃 **Lifestyle Challenges** | Individual/group challenges, attendance & quizzes | 8 categories · photo-based/check-based verification · point rewards |
| 🐾 **Community & Pet** | Information-sharing board, pet raising | Posts/comments/likes/leaderboard · points & XP gamification |
| 🔔 **Notifications** | Medication, challenge, and community notifications | FCM (Firebase Cloud Messaging) web push |

---

## 3. Tech Stack 🛠️

| Category | Technologies |
|---|---|
| **Backend** | Python 3.13, FastAPI (async), Tortoise ORM, UV package manager |
| **Database** | PostgreSQL 16 + PGVector (RAG embeddings), Redis (queue · caching · blacklist) |
| **AI / ML** | PyTorch, scikit-learn, CatBoost, LightGBM, SHAP, Optuna |
| **LLM / RAG** | LangGraph, OpenAI GPT-4o / 4o-mini, text-embedding-3, BM25 + Kiwi (Korean morphological analyzer) hybrid retrieval |
| **Vision** | SigLIP2 (zero-shot challenge photo verification) |
| **Frontend** | Next.js, React, TypeScript |
| **Infra / DevOps** | Docker Compose, Nginx (reverse proxy), AWS EC2 + RDS, Certbot (HTTPS), GitHub Actions (CI) |

### Technical Rationale

- **FastAPI (async)** — Favorable for high-volume I/O handling, giving a concurrency advantage over synchronous frameworks.
- **Redis queue + separate workers** — Decouples heavy ML inference from the API server to preserve responsiveness.
- **RAG vs. fine-tuning** — Injects clinical guidelines in real time instead of retraining billions of parameters (low-cost, high-trust).
- **PostgreSQL + PGVector** — Runs relational data and vector search on a single database.

---

## 4. System Architecture 🏗️

![System Architecture](assets/architecture.png)

- **Client (Next.js)** → **Nginx** → **FastAPI** structure. Nginx reverse-proxies on `:80/:443`.
- **FastAPI (Producer)** places heavy ML jobs onto a **Redis queue**, and the **ai-worker / risk-worker (Consumer)** processes them asynchronously via BRPOP polling → results are written to the DB.
- **AWS RDS (PostgreSQL + PGVector)** — Stores business data and RAG embeddings together.
- **FCM** — Background notification push.

### LangGraph Orchestration

The RAG chatbot (stage 1) and the risk-level recommendation (stage 2) are both implemented as LangGraph state graphs, sharing a common medical guard (`R1–R5` rules + LLM 6-criteria evaluation).

<img width="1504" height="811" alt="LangGraph Workflow" src="https://github.com/user-attachments/assets/27d09c16-b506-403a-866a-627d9ca6cb72" /> 

---

## 5. Implementation Highlights — How It Was Built 🔬

### 5.1 Chronic Disease Risk Prediction Model

- **Dataset**: Korea National Health and Nutrition Examination Survey (KNHANES), 9th round, 2022–2024 — 6,997 raw rows → 5,275 rows used for final training.
- **Preprocessing**: Consolidated 3 family-history columns (present/absent/unknown), derived sleep duration from bed/wake times, handled missing values and outliers.
- **Proxy-derived features**: Estimated from lifestyle data alone, without blood tests — e.g. **estimated HbA1c** (a weighted sum of fasting blood glucose plus 16 lifestyle variables, with weights adjusted by glucose range).
- **Model**: CatBoost + LightGBM with **sex-stratified training** → SHAP (15 features) → 50 rounds of Optuna HPO → out-of-fold 5-fold cross-validation.
- **Scoring**: `risk_prob` computed via AHA-weighted scoring, then corrected for a bimodal-distribution issue via a `P(has condition)` mixture → converted to a 0–100 score via KDE percentile.
- **Validation**: well-calibrated across all conditions (ECE 0.03–0.07).
- **Input**: 25 fields for men / 27 for women. **Output**: hypertension (4 stages) · diabetes (3 stages) · dyslipidemia (2 stages) + SHAP contributing factors.

### 5.2 RAG Chatbot (LangGraph)

- **① Heuristic Prefilter** — A rule-based filter before the GPT call (service questions and short greetings get an immediate response).
- **② N1–N4 / R1–R5 Guard** — A medical safety mechanism that force-corrects GPT misclassifications and unsafe answers.
- **③ 2-Stage Quality Evaluation** — Rule-based checks (R1–R5), then GPT 6-criteria evaluation (evidence grounding, safety, personalization, tone, completeness, hallucination) → up to 2 retries on failure.
- **④ Hybrid Retrieval** — Combines vector search (text-embedding-3, 1536 dimensions) with BM25 (Kiwi morphological analysis).
- **Real-time SSE streaming** — `meta → stage → token → done` events deliver stage labels and LLM tokens in real time.

### 5.3 Challenge Photo Verification (Zero-shot CV)

- **Model**: `google/siglip2-base-patch16-224` (Apache 2.0, commercially usable).
- **Zero-shot classification** — Determined purely from text prompts such as `"a photo of drinking water"`, with no dedicated fine-tuning.
- **Positive vs. negative contest structure** — Prevents false verification via the condition `positive_max ≥ threshold AND positive_max > negative_max + 0.05`.

---

## 6. Project Structure 📂

Two Python services share a single repository and `pyproject.toml`.

```text
.
├── app/                # FastAPI HTTP server (auth, users, business logic)
│   ├── apis/v1/        # Routers (v1 versioning, registered in __init__.py)
│   ├── services/       # Business logic
│   ├── repositories/   # DB access (Tortoise models)
│   ├── models/         # Tortoise ORM models
│   ├── dtos/           # Pydantic request/response schemas
│   ├── dependencies/   # FastAPI Depends providers (auth, etc.)
│   ├── graphs/         # LangGraph state graphs (RAG · risk recommendation)
│   ├── core/           # Config, DB, JWT, common utilities
│   └── main.py         # FastAPI entry point (docs: /api/docs)
├── ai_worker/          # ML inference/training workers (Redis queue consumers)
│   ├── main.py         # Challenge photo verification worker (SigLIP2, active)
│   └── risk_inference/ # Risk prediction worker
├── migrations/models/  # aerich migrations
├── infra/              # Operational infra (docker/ · nginx/)
├── scripts/            # Deployment & CI shell scripts
├── docs/               # Planning artifacts · architecture · images
├── web/                # Next.js frontend
├── docker-compose.yml  # Full local dev stack
└── pyproject.toml      # uv-based dependency management
```

---

## 7. Installation & Setup 🚀

### Prerequisites

- **Python** 3.13+
- **UV** ([installation guide](https://github.com/astral-sh/uv))
- **Docker & Docker Compose**

### 1) Install dependencies

```bash
uv sync                 # everything (groups: app, ai, dev)
uv sync --group app     # API server only
uv sync --group ai      # AI worker only
```

### 2) Configure environment variables

```bash
cp envs/example.local.env envs/.local.env   # for local dev (.env symlink target)
cp envs/example.prod.env  envs/.prod.env    # for deployment
```

### 3) Run locally

```bash
# Full stack (PostgreSQL · Redis · FastAPI · ai-worker · risk-worker · Nginx)
docker-compose up -d --build

# Run individually (for development)
uv run uvicorn app.main:app --reload    # FastAPI — http://localhost/api/docs
uv run python -m ai_worker.main         # AI worker
```

### 4) DB migrations (aerich)

```bash
uv run aerich migrate
uv run aerich upgrade
```

### 5) EC2 deployment (production)

`scripts/deployment.sh` automates building the Docker image → pushing to Docker Hub → connecting to EC2 and running the containers. The database uses an external **AWS RDS** instance (`DB_HOST` in `.env`).

```bash
chmod +x scripts/deployment.sh && ./scripts/deployment.sh
chmod +x scripts/certbot.sh    && ./scripts/certbot.sh   # HTTPS (Let's Encrypt)
```

---

## 8. Testing & Quality Management 🧪

CI (`.github/workflows/checks.yml`) runs ruff lint/format and pytest.

```bash
./scripts/ci/code_fommatting.sh   # ruff check --fix + ruff format
./scripts/ci/check_mypy.sh        # mypy .
./scripts/ci/run_test.sh          # pytest + coverage (requires a running PostgreSQL container)

# Single test
uv run pytest app/tests/auth_apis/test_login_api.py::test_name -v
```

---

## 9. Development Guide 📝

- **Adding an API**: Create a router under `app/apis/v1/` and register it in `v1_routers` in `app/apis/v1/__init__.py`.
- **Adding a DB model**: Define the Tortoise model under `app/models/`, then add it to `TORTOISE_APP_MODELS` in `app/core/db/databases.py` (omitting this means it won't be migrated).
- **Adding AI logic**: Write the worker/task under `ai_worker/` and invoke it from `ai_worker/main.py`.
- **Commit convention**: gitmoji + Korean (see `/.github/commit_template.txt`).

---

## 10. Team 👥

**Oz Coding School (Nextrunners, a Korean coding bootcamp) · AI Healthcare Cohort 3 · Team 1**

| Name | Role |
|---|---|
| Jeonghwa Jeong (Team Lead) | Requirements & API spec, architecture design, LangGraph implementation, backend/DB/EC2 deployment, web service features |
| Gyeongwoo Lee | Requirements & API spec, LLM · RAG chatbot development, web service features |
| Yunsu Park | ERD design, EDA & data analysis, risk prediction model (ML) development, web service features |
| Jinyoung Park | Service UI design, EDA & data analysis, web service features implementation/fixes |

**Mentor**: Kyungsoo Kim (Signum Health)
