"""
Pydantic Schemas for API Request/Response Validation
"""

from datetime import datetime
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field


# ============== Dataset Schemas ==============

class DatasetUploadResponse(BaseModel):
    """Response after dataset upload"""
    dataset_id: str
    filename: str
    file_path: str
    uploaded_at: str
    message: str


# ============== Workflow Schemas ==============

class WorkflowConfig(BaseModel):
    """Workflow configuration options"""
    test_size: float = Field(default=0.2, ge=0.1, le=0.5)
    random_state: int = Field(default=42)
    enable_cross_validation: bool = True
    cv_folds: int = Field(default=5, ge=2, le=10)
    enable_hyperparameter_tuning: bool = True
    enable_feature_selection: bool = True
    enable_model_explainability: bool = True
    models_to_try: Optional[List[str]] = None
    custom_preprocessing: Optional[Dict[str, Any]] = None


class WorkflowCreateRequest(BaseModel):
    """Request to create a new workflow"""
    dataset_id: str
    workflow_name: str = Field(min_length=1, max_length=255)
    target_column: Optional[str] = None
    config: Optional[WorkflowConfig] = None


class WorkflowResponse(BaseModel):
    """Workflow creation response"""
    id: str
    name: str
    dataset_id: str
    target_column: Optional[str]
    status: str
    created_at: datetime
    
    class Config:
        from_attributes = True


class AgentStatusInfo(BaseModel):
    """Status information for a single agent"""
    agent_type: str
    status: str
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    has_user_prompt: bool = False
    metrics: Dict[str, Any] = {}
    error_message: Optional[str] = None


class WorkflowStatusResponse(BaseModel):
    """Detailed workflow status response"""
    id: str
    name: str
    status: str
    current_agent: Optional[str] = None
    agents: List[AgentStatusInfo] = []
    progress_percentage: float = 0.0
    mlflow_experiment_id: Optional[str] = None
    created_at: datetime
    updated_at: datetime
    completed_at: Optional[datetime] = None
    error_message: Optional[str] = None


# ============== Pipeline Execution Schemas ==============

class AgentUserPrompts(BaseModel):
    """User prompts for each agent"""
    ingestion: Optional[str] = None
    eda: Optional[str] = None
    labeling: Optional[str] = None
    feature_engineering: Optional[str] = None
    model_building: Optional[str] = None
    model_training: Optional[str] = None
    model_deployment: Optional[str] = None


class PipelineRunRequest(BaseModel):
    """Request to run the ML pipeline"""
    interactive_mode: bool = True
    user_prompts: Optional[AgentUserPrompts] = None


class AgentPromptRequest(BaseModel):
    """User prompt submission for an agent"""
    prompt: Optional[str] = None
    requirements: Optional[Dict[str, Any]] = None


# ============== Results Schemas ==============

class EDAResults(BaseModel):
    """EDA agent results"""
    row_count: int
    column_count: int
    columns: List[Dict[str, Any]]
    missing_values: Dict[str, int]
    statistics: Dict[str, Dict[str, Any]]
    correlations: Optional[Dict[str, Dict[str, float]]] = None
    outliers: Dict[str, List[Any]] = {}
    data_quality_score: float


class FeatureEngineeringResults(BaseModel):
    """Feature engineering results"""
    original_columns: List[str]
    engineered_columns: List[str]
    numeric_columns: List[str]
    categorical_columns: List[str]
    transformations_applied: List[Dict[str, Any]]
    dropped_columns: List[str]


class ModelBuildingResults(BaseModel):
    """Model building results"""
    problem_type: str  # classification, regression, clustering
    selected_models: List[str]
    model_configurations: Dict[str, Dict[str, Any]]


class ModelTrainingResults(BaseModel):
    """Model training results"""
    best_model: str
    best_model_metrics: Dict[str, float]
    all_model_results: List[Dict[str, Any]]
    feature_importance: Optional[Dict[str, float]] = None
    model_path: str
    mlflow_run_id: str


class WorkflowResultsResponse(BaseModel):
    """Complete workflow results"""
    workflow_id: str
    workflow_name: str
    status: str
    eda_results: Optional[EDAResults] = None
    feature_engineering_results: Optional[FeatureEngineeringResults] = None
    model_building_results: Optional[ModelBuildingResults] = None
    model_training_results: Optional[ModelTrainingResults] = None
    artifacts: Dict[str, str] = {}
    completed_at: Optional[datetime] = None


# ============== Inference Schemas ==============

class PredictionRequest(BaseModel):
    """Request for batch prediction"""
    data: List[Dict[str, Any]]


class PredictionResponse(BaseModel):
    """Prediction response"""
    predictions: List[Any]
    prediction_column: str
    model_used: str
    confidence_scores: Optional[List[float]] = None


# ============== Agent YAML Config Schema ==============

class AgentYAMLConfig(BaseModel):
    """YAML configuration for agents"""
    name: str
    type: str
    description: Optional[str] = None
    enabled: bool = True
    timeout_seconds: int = 3600
    retry_count: int = 3
    dependencies: List[str] = []
    parameters: Dict[str, Any] = {}
    llm_config: Optional[Dict[str, Any]] = None
