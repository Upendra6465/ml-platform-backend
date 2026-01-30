"""
Database Configuration and Models
PostgreSQL with SQLAlchemy (SYNC – Windows safe)
"""

from datetime import datetime
import uuid
import enum

from sqlalchemy import (
    Column,
    String,
    DateTime,
    Text,
    JSON,
    Enum as SQLEnum,
    ForeignKey,
    create_engine,
)
from sqlalchemy.orm import declarative_base, relationship, sessionmaker

from app.config import settings


# ================= Engine & Session =================

engine = create_engine(
    settings.DATABASE_URL,
    echo=settings.DATABASE_ECHO,
    pool_size=20,
    max_overflow=30,
)

SessionLocal = sessionmaker(
    bind=engine,
    autocommit=False,
    autoflush=False,
)

Base = declarative_base()


# ================= Enums =================

class WorkflowStatus(str, enum.Enum):
    CREATED = "created"
    RUNNING = "running"
    PAUSED = "paused"
    WAITING_INPUT = "waiting_input"
    COMPLETED = "completed"
    FAILED = "failed"


class AgentStatus(str, enum.Enum):
    PENDING = "pending"
    WAITING_INPUT = "waiting_input"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


class AgentType(str, enum.Enum):
    INGESTION = "ingestion"
    EDA = "eda"
    LABELING = "labeling"
    FEATURE_ENGINEERING = "feature_engineering"
    MODEL_BUILDING = "model_building"
    MODEL_TRAINING = "model_training"
    MODEL_DEPLOYMENT = "model_deployment"


# ================= Models =================

class Dataset(Base):
    __tablename__ = "datasets"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    filename = Column(String(255), nullable=False)
    original_filename = Column(String(255), nullable=False)
    file_path = Column(Text, nullable=False)
    file_size = Column(String(50))
    file_type = Column(String(50))
    row_count = Column(String(50))
    column_count = Column(String(50))
    meta = Column("metadata", JSON, default=dict)

    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    workflows = relationship("Workflow", back_populates="dataset")


class Workflow(Base):
    __tablename__ = "workflows"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    name = Column(String(255), nullable=False)
    description = Column(Text)
    dataset_id = Column(String(36), ForeignKey("datasets.id"), nullable=False)
    target_column = Column(String(255))

    status = Column(SQLEnum(WorkflowStatus), default=WorkflowStatus.CREATED)
    current_agent = Column(SQLEnum(AgentType), nullable=True)

    config = Column(JSON, default=dict)
    results = Column(JSON, default=dict)

    mlflow_experiment_id = Column(String(255))
    mlflow_run_id = Column(String(255))
    error_message = Column(Text)

    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    completed_at = Column(DateTime)

    dataset = relationship("Dataset", back_populates="workflows")
    agent_runs = relationship(
        "AgentRun",
        back_populates="workflow",
        order_by="AgentRun.created_at",
    )


class AgentRun(Base):
    __tablename__ = "agent_runs"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    workflow_id = Column(String(36), ForeignKey("workflows.id"), nullable=False)

    agent_type = Column(SQLEnum(AgentType), nullable=False)
    status = Column(SQLEnum(AgentStatus), default=AgentStatus.PENDING)

    user_prompt = Column(Text)
    user_requirements = Column(JSON, default=dict)
    input_data = Column(JSON, default=dict)
    output_data = Column(JSON, default=dict)
    metrics = Column(JSON, default=dict)
    artifacts = Column(JSON, default=list)
    llm_interactions = Column(JSON, default=list)

    error_message = Column(Text)
    started_at = Column(DateTime)
    completed_at = Column(DateTime)
    created_at = Column(DateTime, default=datetime.utcnow)

    workflow = relationship("Workflow", back_populates="agent_runs")


class FeatureRegistry(Base):
    __tablename__ = "feature_registry"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    workflow_id = Column(String(36), ForeignKey("workflows.id"), nullable=False)

    feature_name = Column(String(255), nullable=False)
    original_column = Column(String(255))
    feature_type = Column(String(50))
    transformation = Column(String(255))
    transformation_params = Column(JSON, default=dict)
    statistics = Column(JSON, default=dict)

    created_at = Column(DateTime, default=datetime.utcnow)


class ModelRegistry(Base):
    __tablename__ = "model_registry"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    workflow_id = Column(String(36), ForeignKey("workflows.id"), nullable=False)

    model_name = Column(String(255), nullable=False)
    model_type = Column(String(100))
    algorithm = Column(String(100))
    hyperparameters = Column(JSON, default=dict)
    metrics = Column(JSON, default=dict)

    model_path = Column(Text)
    mlflow_model_uri = Column(Text)

    is_deployed = Column(String(10), default="false")
    deployment_endpoint = Column(Text)

    created_at = Column(DateTime, default=datetime.utcnow)


# ================= DB Helpers =================

def create_tables():
    """Create all tables"""
    Base.metadata.create_all(bind=engine)


def get_db():
    """FastAPI DB dependency (SYNC)"""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
