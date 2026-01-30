"""
Agent-based ML Platform - Main FastAPI Application
Production-ready API server for ML pipeline orchestration
"""

import os
import uuid
from datetime import datetime
from typing import Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from loguru import logger

from app.config import settings
from app.database import engine, get_db, create_tables
from app.schemas import (
    WorkflowCreateRequest,
    WorkflowResponse,
    AgentPromptRequest,
    WorkflowStatusResponse,
    PipelineRunRequest,
)
from app.services.workflow_service import WorkflowService
from app.services.storage_service import StorageService
from app.services.pipeline_orchestrator import PipelineOrchestrator


# Configure logging
logger.add(
    "logs/ml_platform_{time}.log",
    rotation="500 MB",
    retention="10 days",
    level="INFO",
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler for startup/shutdown events"""
    # Startup
    logger.info("Starting Agent-based ML Platform...")
    # await create_tables()
    create_tables()
    logger.info("Database tables initialized")
    
    # Initialize MLflow
    os.makedirs(settings.MLFLOW_ARTIFACT_ROOT, exist_ok=True)
    logger.info(f"MLflow artifacts directory: {settings.MLFLOW_ARTIFACT_ROOT}")
    
    yield
    
    # Shutdown
    logger.info("Shutting down Agent-based ML Platform...")


app = FastAPI(
    title="Agent-based ML Platform",
    description="""
    A metadata-driven automation system that orchestrates end-to-end 
    data science and machine learning workflows.
    
    ## Features
    - Automated data ingestion from various sources
    - Exploratory Data Analysis (EDA)
    - Feature engineering with lineage tracking
    - Data labeling orchestration
    - Model building and training
    - Model deployment and serving
    - Comprehensive observability
    """,
    version="1.0.0",
    lifespan=lifespan,
)

# CORS Configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============== Health Check Endpoints ==============

@app.get("/health")
async def health_check():
    """Health check endpoint for Kubernetes probes"""
    return {"status": "healthy", "timestamp": datetime.utcnow().isoformat()}


@app.get("/ready")
async def readiness_check():
    """Readiness check endpoint for Kubernetes probes"""
    try:
        # Check database connection
        async for db in get_db():
            await db.execute("SELECT 1")
        return {"status": "ready", "timestamp": datetime.utcnow().isoformat()}
    except Exception as e:
        logger.error(f"Readiness check failed: {e}")
        raise HTTPException(status_code=503, detail="Service not ready")


# ============== Dataset Upload Endpoints ==============

@app.post("/api/v1/datasets/upload", response_model=dict)
async def upload_dataset(
    file: UploadFile = File(...),
    workflow_name: Optional[str] = None,
):
    """
    Upload a dataset file to start a new ML workflow.
    
    Supported formats: CSV, Excel, Parquet, JSON
    """
    storage_service = StorageService()
    
    try:
        # Validate file type
        allowed_extensions = {".csv", ".xlsx", ".xls", ".parquet", ".json"}
        file_ext = os.path.splitext(file.filename)[1].lower()
        
        if file_ext not in allowed_extensions:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file format. Allowed: {', '.join(allowed_extensions)}"
            )
        
        # Generate unique dataset ID
        dataset_id = str(uuid.uuid4())
        
        # Save file
        file_path = await storage_service.save_uploaded_file(
            file=file,
            dataset_id=dataset_id,
        )
        
        logger.info(f"Dataset uploaded: {dataset_id} - {file.filename}")
        
        return {
            "dataset_id": dataset_id,
            "filename": file.filename,
            "file_path": file_path,
            "uploaded_at": datetime.utcnow().isoformat(),
            "message": "Dataset uploaded successfully. Ready to start pipeline.",
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error uploading dataset: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ============== Workflow Management Endpoints ==============

@app.post("/api/v1/workflows", response_model=WorkflowResponse)
async def create_workflow(
    request: WorkflowCreateRequest,
    background_tasks: BackgroundTasks,
):
    """
    Create a new ML workflow from an uploaded dataset.
    """
    workflow_service = WorkflowService()
    
    try:
        workflow = await workflow_service.create_workflow(
            dataset_id=request.dataset_id,
            workflow_name=request.workflow_name,
            target_column=request.target_column,
            config=request.config,
        )
        
        logger.info(f"Workflow created: {workflow.id}")
        
        return workflow
        
    except Exception as e:
        logger.error(f"Error creating workflow: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/v1/workflows/{workflow_id}", response_model=WorkflowStatusResponse)
async def get_workflow_status(workflow_id: str):
    """
    Get the current status of a workflow including all agent states.
    """
    workflow_service = WorkflowService()
    
    try:
        status = await workflow_service.get_workflow_status(workflow_id)
        if not status:
            raise HTTPException(status_code=404, detail="Workflow not found")
        return status
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting workflow status: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/v1/workflows")
async def list_workflows(
    skip: int = 0,
    limit: int = 20,
):
    """
    List all workflows with pagination.
    """
    workflow_service = WorkflowService()
    
    try:
        workflows = await workflow_service.list_workflows(skip=skip, limit=limit)
        return workflows
    except Exception as e:
        logger.error(f"Error listing workflows: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ============== Pipeline Execution Endpoints ==============

@app.post("/api/v1/workflows/{workflow_id}/run")
async def run_pipeline(
    workflow_id: str,
    request: PipelineRunRequest,
    background_tasks: BackgroundTasks,
):
    """
    Start running the ML pipeline for a workflow.
    
    The pipeline will execute agents sequentially:
    1. Ingestion Agent
    2. EDA Agent
    3. Labeling Agent
    4. Feature Engineering Agent
    5. Model Building Agent
    6. Model Training Agent
    7. Model Deployment Agent (optional)
    
    If interactive_mode is True, the pipeline will pause after each agent
    and wait for user confirmation/prompts before proceeding.
    """
    orchestrator = PipelineOrchestrator()
    
    try:
        # Start pipeline in background
        background_tasks.add_task(
            orchestrator.run_pipeline,
            workflow_id=workflow_id,
            interactive_mode=request.interactive_mode,
            user_prompts=request.user_prompts,
        )
        
        return {
            "workflow_id": workflow_id,
            "status": "started",
            "interactive_mode": request.interactive_mode,
            "message": "Pipeline execution started. Check status endpoint for progress.",
        }
        
    except Exception as e:
        logger.error(f"Error starting pipeline: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/v1/workflows/{workflow_id}/agents/{agent_name}/prompt")
async def submit_agent_prompt(
    workflow_id: str,
    agent_name: str,
    request: AgentPromptRequest,
):
    """
    Submit a user prompt/requirement for a specific agent.
    
    This is used in interactive mode when the pipeline pauses
    to ask for user input before proceeding with an agent.
    """
    orchestrator = PipelineOrchestrator()
    
    try:
        result = await orchestrator.submit_agent_prompt(
            workflow_id=workflow_id,
            agent_name=agent_name,
            prompt=request.prompt,
            requirements=request.requirements,
        )
        
        return result
        
    except Exception as e:
        logger.error(f"Error submitting agent prompt: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/v1/workflows/{workflow_id}/agents/{agent_name}/skip")
async def skip_agent_prompt(
    workflow_id: str,
    agent_name: str,
):
    """
    Skip the prompt for an agent and proceed with default behavior.
    """
    orchestrator = PipelineOrchestrator()
    
    try:
        result = await orchestrator.skip_agent_prompt(
            workflow_id=workflow_id,
            agent_name=agent_name,
        )
        
        return result
        
    except Exception as e:
        logger.error(f"Error skipping agent prompt: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ============== Results & Artifacts Endpoints ==============

@app.get("/api/v1/workflows/{workflow_id}/results")
async def get_workflow_results(workflow_id: str):
    """
    Get all results and artifacts from a completed workflow.
    """
    workflow_service = WorkflowService()
    
    try:
        results = await workflow_service.get_workflow_results(workflow_id)
        if not results:
            raise HTTPException(status_code=404, detail="Workflow not found")
        return results
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting workflow results: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/v1/workflows/{workflow_id}/download/{artifact_type}")
async def download_artifact(workflow_id: str, artifact_type: str):
    """
    Download a specific artifact from a workflow.
    
    Artifact types: model, metrics, report, processed_data, predictions
    """
    storage_service = StorageService()
    
    try:
        file_path = await storage_service.get_artifact_path(
            workflow_id=workflow_id,
            artifact_type=artifact_type,
        )
        
        if not file_path or not os.path.exists(file_path):
            raise HTTPException(status_code=404, detail="Artifact not found")
        
        return FileResponse(
            path=file_path,
            filename=os.path.basename(file_path),
            media_type="application/octet-stream",
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error downloading artifact: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/v1/workflows/{workflow_id}/metrics")
async def get_workflow_metrics(workflow_id: str):
    """
    Get model metrics and evaluation results for a workflow.
    """
    workflow_service = WorkflowService()
    
    try:
        metrics = await workflow_service.get_workflow_metrics(workflow_id)
        if not metrics:
            raise HTTPException(status_code=404, detail="Metrics not found")
        return metrics
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting metrics: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ============== Inference Endpoints ==============

@app.post("/api/v1/workflows/{workflow_id}/predict")
async def predict(
    workflow_id: str,
    file: UploadFile = File(...),
):
    """
    Run inference on new data using a trained model from a workflow.
    
    Upload a dataset file without the target column.
    Returns predictions in CSV format.
    """
    orchestrator = PipelineOrchestrator()
    
    try:
        predictions = await orchestrator.run_inference(
            workflow_id=workflow_id,
            file=file,
        )
        
        return predictions
        
    except Exception as e:
        logger.error(f"Error running inference: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ============== MLflow Integration Endpoints ==============

@app.get("/api/v1/mlflow/experiments")
async def list_mlflow_experiments():
    """
    List all MLflow experiments.
    """
    import mlflow
    
    try:
        mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
        experiments = mlflow.search_experiments()
        return [
            {
                "experiment_id": exp.experiment_id,
                "name": exp.name,
                "artifact_location": exp.artifact_location,
            }
            for exp in experiments
        ]
    except Exception as e:
        logger.error(f"Error listing MLflow experiments: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/v1/mlflow/runs/{experiment_id}")
async def list_mlflow_runs(experiment_id: str):
    """
    List all runs for an MLflow experiment.
    """
    import mlflow
    
    try:
        mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
        runs = mlflow.search_runs(experiment_ids=[experiment_id])
        return runs.to_dict(orient="records")
    except Exception as e:
        logger.error(f"Error listing MLflow runs: {e}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=settings.DEBUG,
        workers=settings.WORKERS,
    )
