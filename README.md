# Agent-based ML Platform

Production-ready ML pipeline automation system with intelligent agents.

## Quick Start

### 1. Prerequisites
- Python 3.10+
- PostgreSQL 14+
- MLflow server (optional)

### 2. Installation

```bash
# Clone and navigate
cd ml-platform-backend

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or: venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

### 3. Configuration

```bash
# Copy environment file
cp .env.example .env

# Edit .env with your settings
# IMPORTANT: Add your MISTRAL_API_KEY
```

### 4. Database Setup

```bash
# Start PostgreSQL (if using Docker)
docker run -d --name ml-postgres \
  -e POSTGRES_PASSWORD=postgres \
  -e POSTGRES_DB=ml_platform \
  -p 5432:5432 postgres:14

# Tables are created automatically on startup
```

### 5. Start MLflow (Optional)

```bash
mlflow server --host 0.0.0.0 --port 5000
```

### 6. Run the Server

```bash
# Development
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

# Production
uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 4
```

### 7. Test the API

```bash
# Health check
curl http://localhost:8000/health

# API docs
open http://localhost:8000/docs
```

## API Usage

### Upload Dataset
```bash
curl -X POST "http://localhost:8000/api/v1/datasets/upload" \
  -F "file=@your_dataset.csv"
```

### Create Workflow
```bash
curl -X POST "http://localhost:8000/api/v1/workflows" \
  -H "Content-Type: application/json" \
  -d '{
    "dataset_id": "YOUR_DATASET_ID",
    "workflow_name": "My ML Pipeline",
    "target_column": "target"
  }'
```

### Run Pipeline
```bash
curl -X POST "http://localhost:8000/api/v1/workflows/WORKFLOW_ID/run" \
  -H "Content-Type: application/json" \
  -d '{"interactive_mode": true}'
```

## Project Structure

```
ml-platform-backend/
├── app/
│   ├── agents/          # ML pipeline agents
│   ├── llm/             # Mistral AI client
│   ├── orchestration/   # LangGraph workflow
│   ├── services/        # Business logic
│   ├── config.py        # Settings
│   ├── database.py      # DB models
│   ├── main.py          # FastAPI app
│   └── schemas.py       # Pydantic models
├── config/
│   └── agents.yaml      # Agent configuration
├── requirements.txt
└── .env.example
```

## Docker Deployment

```bash
docker build -t ml-platform .
docker run -p 8000:8000 --env-file .env ml-platform
```
