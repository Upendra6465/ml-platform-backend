"""
Base Agent Class
Abstract base class for all ML pipeline agents
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, List
from datetime import datetime

from loguru import logger


@dataclass
class AgentContext:
    """Shared context passed between agents"""
    
    workflow_id: str
    dataset_path: Optional[str] = None
    processed_data_path: Optional[str] = None
    target_column: Optional[str] = None
    config: Dict[str, Any] = field(default_factory=dict)
    
    # Data passed between agents
    dataframe_info: Dict[str, Any] = field(default_factory=dict)
    column_info: List[Dict[str, Any]] = field(default_factory=list)
    feature_columns: List[str] = field(default_factory=list)
    numeric_columns: List[str] = field(default_factory=list)
    categorical_columns: List[str] = field(default_factory=list)
    
    # Model information
    problem_type: Optional[str] = None  # classification, regression, clustering
    selected_models: List[str] = field(default_factory=list)
    model_path: Optional[str] = None
    
    # Results from each agent
    agent_outputs: Dict[str, Any] = field(default_factory=dict)
    metrics: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    artifacts: Dict[str, List[str]] = field(default_factory=dict)
    llm_interactions: Dict[str, List[Dict]] = field(default_factory=dict)


class BaseAgent(ABC):
    """Abstract base class for ML pipeline agents"""
    
    def __init__(self, llm_client, agent_name: str):
        self.llm_client = llm_client
        self.agent_name = agent_name
        self.logger = logger.bind(agent=agent_name)
    
    @abstractmethod
    async def execute(
        self,
        context: AgentContext,
        user_prompt: Optional[str] = None,
        user_requirements: Optional[Dict[str, Any]] = None,
    ) -> AgentContext:
        """
        Execute the agent's task
        
        Args:
            context: Shared context with data and configuration
            user_prompt: Optional user prompt for customization
            user_requirements: Optional structured requirements
        
        Returns:
            Updated context with agent results
        """
        pass
    
    def log_start(self):
        """Log agent start"""
        self.logger.info(f"Starting {self.agent_name} agent")
    
    def log_complete(self, duration_seconds: float):
        """Log agent completion"""
        self.logger.info(f"Completed {self.agent_name} agent in {duration_seconds:.2f}s")
    
    def log_error(self, error: Exception):
        """Log agent error"""
        self.logger.error(f"Error in {self.agent_name} agent: {error}")
    
    def add_llm_interaction(
        self,
        context: AgentContext,
        prompt: str,
        response: str,
    ):
        """Record LLM interaction for observability"""
        if self.agent_name not in context.llm_interactions:
            context.llm_interactions[self.agent_name] = []
        
        context.llm_interactions[self.agent_name].append({
            "timestamp": datetime.utcnow().isoformat(),
            "prompt": prompt[:500],  # Truncate for storage
            "response": response[:1000],
        })
    
    def add_artifact(self, context: AgentContext, artifact_path: str):
        """Record artifact path"""
        if self.agent_name not in context.artifacts:
            context.artifacts[self.agent_name] = []
        
        context.artifacts[self.agent_name].append(artifact_path)
    
    def set_metrics(self, context: AgentContext, metrics: Dict[str, Any]):
        """Set agent metrics"""
        context.metrics[self.agent_name] = metrics
    
    def set_output(self, context: AgentContext, output: Dict[str, Any]):
        """Set agent output"""
        context.agent_outputs[self.agent_name] = output
