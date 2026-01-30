# Agent-based ML Platform - Complete Documentation

## Overview

The Agent-based ML Platform is a production-ready, metadata-driven automation system that orchestrates end-to-end machine learning workflows. Built with FastAPI, LangGraph, and Mistral AI, it automates all stages of ML model development from data ingestion through deployment.

---

## Architecture

### Components

| Component | Technology | Purpose |
|-----------|------------|---------|
| API Server | FastAPI | REST API endpoints |
| Orchestration | LangGraph | Workflow coordination |
| LLM | Mistral AI | Intelligent recommendations |
| Database | PostgreSQL | Metadata storage |
| Experiment Tracking | MLflow | Model registry |
| Storage | File System | Dataset/artifact storage |

### Agent Pipeline

```
Dataset Upload → Ingestion → EDA → Labeling → Feature Engineering → Model Building → Training → Deployment
```

---

## Agents

### 1. Ingestion Agent
- Loads CSV, Excel, Parquet, JSON files
- Removes duplicates and empty rows/columns
- Validates data schema

### 2. EDA Agent  
- Generates statistical summaries
- Detects outliers using IQR method
- Calculates feature correlations
- Produces data quality score

### 3. Labeling Agent
- Analyzes existing labels
- Determines problem type (classification/regression/clustering)
- Detects class imbalance

### 4. Feature Engineering Agent
- Handles missing values (median/mode imputation)
- Encodes categorical features (label/one-hot)
- Scales numeric features (standard scaling)
- Tracks feature lineage

### 5. Model Building Agent
- Selects candidate models based on problem type
- Configures hyperparameter grids
- Uses LLM for recommendations

### 6. Model Training Agent
- Trains multiple models with GridSearchCV
- Evaluates using appropriate metrics
- Logs experiments to MLflow
- Calculates feature importance

### 7. Model Deployment Agent
- Generates inference API script
- Creates Dockerfile for containerization
- Prepares deployment package

---

## API Endpoints

### Dataset Management
- `POST /api/v1/datasets/upload` - Upload dataset file

### Workflow Management
- `POST /api/v1/workflows` - Create new workflow
- `GET /api/v1/workflows` - List all workflows
- `GET /api/v1/workflows/{id}` - Get workflow status

### Pipeline Execution
- `POST /api/v1/workflows/{id}/run` - Start pipeline
- `POST /api/v1/workflows/{id}/agents/{name}/prompt` - Submit user prompt
- `POST /api/v1/workflows/{id}/agents/{name}/skip` - Skip agent prompt

### Results & Inference
- `GET /api/v1/workflows/{id}/results` - Get workflow results
- `GET /api/v1/workflows/{id}/metrics` - Get model metrics
- `POST /api/v1/workflows/{id}/predict` - Run inference
- `GET /api/v1/workflows/{id}/download/{type}` - Download artifacts

---

## Interactive Mode

When `interactive_mode=true`, the pipeline pauses before each agent to ask for user requirements:

1. Pipeline starts and pauses at first agent
2. User can submit prompt/requirements or skip
3. Agent executes with user guidance
4. Process repeats for each agent

Example prompts:
- **Ingestion**: "Only keep rows where status='active'"
- **EDA**: "Focus on correlation between price and sales"
- **Feature Engineering**: "Create interaction features for age and income"
- **Model Building**: "Use only tree-based models"

---

## Configuration

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| MISTRAL_API_KEY | Mistral AI API key | Required |
| DATABASE_URL | PostgreSQL connection | postgresql://... |
| MLFLOW_TRACKING_URI | MLflow server URL | http://localhost:5000 |

### YAML Configuration

See `config/agents.yaml` for agent-specific settings.

---

## Metrics

### Classification
- Accuracy, Precision, Recall, F1-Score, ROC-AUC

### Regression  
- R², RMSE, MAE

### Clustering
- Silhouette Score, Calinski-Harabasz Score

---

## MLflow Integration

All experiments are logged to MLflow:
- Model parameters
- Training metrics
- Trained models
- Feature importance

Access at: `http://localhost:5000`

---

## Deployment

### Docker

```bash
docker build -t ml-platform .
docker run -p 8000:8000 --env-file .env ml-platform
```

### Kubernetes

Deploy to EKS/GKE with provided manifests (see `/deploy` folder).

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| Database connection error | Check DATABASE_URL and PostgreSQL status |
| Mistral API error | Verify MISTRAL_API_KEY is correct |
| MLflow not logging | Ensure MLflow server is running |
| Out of memory | Reduce dataset size or increase resources |

---

## License

MIT License - See LICENSE file for details.
