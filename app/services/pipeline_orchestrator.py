"""
Pipeline Orchestrator
Coordinates the execution of ML agents using LangGraph
"""

import asyncio
import json
from typing import Dict, Any, Optional, List
from datetime import datetime

from loguru import logger
from fastapi import UploadFile
import pandas as pd

from app.config import settings
from app.database import (
    async_session_maker,
    Workflow,
    AgentRun,
    WorkflowStatus,
    AgentStatus,
    AgentType,
)
from app.services.workflow_service import WorkflowService
from app.services.storage_service import StorageService
from app.agents import (
    IngestionAgent,
    EDAAgent,
    LabelingAgent,
    FeatureEngineeringAgent,
    ModelBuildingAgent,
    ModelTrainingAgent,
    ModelDeploymentAgent,
)
from app.agents.base_agent import AgentContext
from app.llm.mistral_client import MistralClient


class PipelineOrchestrator:
    """Orchestrates the ML pipeline execution"""
    
    AGENT_ORDER = [
        AgentType.INGESTION,
        AgentType.EDA,
        AgentType.LABELING,
        AgentType.FEATURE_ENGINEERING,
        AgentType.MODEL_BUILDING,
        AgentType.MODEL_TRAINING,
        # AgentType.MODEL_DEPLOYMENT,  # Optional, triggered separately
    ]
    
    def __init__(self):
        self.workflow_service = WorkflowService()
        self.storage_service = StorageService()
        self.llm_client = MistralClient()
        
        # Initialize agents
        self.agents = {
            AgentType.INGESTION: IngestionAgent(self.llm_client),
            AgentType.EDA: EDAAgent(self.llm_client),
            AgentType.LABELING: LabelingAgent(self.llm_client),
            AgentType.FEATURE_ENGINEERING: FeatureEngineeringAgent(self.llm_client),
            AgentType.MODEL_BUILDING: ModelBuildingAgent(self.llm_client),
            AgentType.MODEL_TRAINING: ModelTrainingAgent(self.llm_client),
            AgentType.MODEL_DEPLOYMENT: ModelDeploymentAgent(self.llm_client),
        }
        
        # Store pending prompts for interactive mode
        self._pending_prompts: Dict[str, Dict[str, asyncio.Event]] = {}
        self._user_inputs: Dict[str, Dict[str, Dict[str, Any]]] = {}
    
    async def run_pipeline(
        self,
        workflow_id: str,
        interactive_mode: bool = True,
        user_prompts: Optional[Dict[str, str]] = None,
    ):
        """Execute the ML pipeline for a workflow"""
        
        logger.info(f"Starting pipeline for workflow: {workflow_id}")
        
        try:
            # Update workflow status
            await self.workflow_service.update_workflow_status(
                workflow_id=workflow_id,
                status=WorkflowStatus.RUNNING,
            )
            
            # Initialize context
            context = AgentContext(workflow_id=workflow_id)
            
            # Load dataset
            async with async_session_maker() as session:
                from sqlalchemy import select
                query = select(Workflow).where(Workflow.id == workflow_id)
                result = await session.execute(query)
                workflow = result.scalar_one_or_none()
                
                if not workflow:
                    raise ValueError(f"Workflow not found: {workflow_id}")
                
                context.dataset_path = await self.storage_service.get_dataset_path(
                    workflow.dataset_id
                )
                context.target_column = workflow.target_column
                context.config = workflow.config or {}
            
            # Initialize interactive mode tracking
            if interactive_mode:
                self._pending_prompts[workflow_id] = {}
                self._user_inputs[workflow_id] = {}
            
            # Pre-populate user prompts if provided
            if user_prompts:
                prompt_dict = user_prompts.model_dump() if hasattr(user_prompts, 'model_dump') else user_prompts
                for agent_name, prompt in prompt_dict.items():
                    if prompt:
                        if workflow_id not in self._user_inputs:
                            self._user_inputs[workflow_id] = {}
                        self._user_inputs[workflow_id][agent_name] = {
                            "prompt": prompt,
                            "requirements": {},
                        }
            
            # Execute agents in order
            for agent_type in self.AGENT_ORDER:
                logger.info(f"Executing agent: {agent_type.value}")
                
                # Update current agent
                await self.workflow_service.update_workflow_status(
                    workflow_id=workflow_id,
                    status=WorkflowStatus.RUNNING,
                    current_agent=agent_type,
                )
                
                # Create agent run record
                agent_run_id = await self.workflow_service.create_agent_run(
                    workflow_id=workflow_id,
                    agent_type=agent_type,
                )
                
                # Check for user input in interactive mode
                user_input = None
                if interactive_mode:
                    agent_name = agent_type.value
                    
                    # Check if user already provided input
                    if workflow_id in self._user_inputs and agent_name in self._user_inputs[workflow_id]:
                        user_input = self._user_inputs[workflow_id][agent_name]
                    else:
                        # Wait for user input
                        await self.workflow_service.update_agent_run(
                            agent_run_id=agent_run_id,
                            status=AgentStatus.WAITING_INPUT,
                        )
                        await self.workflow_service.update_workflow_status(
                            workflow_id=workflow_id,
                            status=WorkflowStatus.WAITING_INPUT,
                            current_agent=agent_type,
                        )
                        
                        # Create event for waiting
                        event = asyncio.Event()
                        self._pending_prompts[workflow_id][agent_name] = event
                        
                        # Wait for user input or timeout
                        try:
                            await asyncio.wait_for(
                                event.wait(),
                                timeout=settings.INTERACTIVE_MODE_TIMEOUT,
                            )
                            user_input = self._user_inputs.get(workflow_id, {}).get(agent_name)
                        except asyncio.TimeoutError:
                            logger.info(f"Timeout waiting for user input on {agent_name}, proceeding with defaults")
                        finally:
                            if agent_name in self._pending_prompts.get(workflow_id, {}):
                                del self._pending_prompts[workflow_id][agent_name]
                
                # Update agent run status
                await self.workflow_service.update_agent_run(
                    agent_run_id=agent_run_id,
                    status=AgentStatus.RUNNING,
                    user_prompt=user_input.get("prompt") if user_input else None,
                    user_requirements=user_input.get("requirements") if user_input else None,
                )
                
                # Execute agent
                try:
                    agent = self.agents[agent_type]
                    context = await agent.execute(
                        context=context,
                        user_prompt=user_input.get("prompt") if user_input else None,
                        user_requirements=user_input.get("requirements") if user_input else None,
                    )
                    
                    # Update agent run with results
                    await self.workflow_service.update_agent_run(
                        agent_run_id=agent_run_id,
                        status=AgentStatus.COMPLETED,
                        output_data=context.agent_outputs.get(agent_type.value, {}),
                        metrics=context.metrics.get(agent_type.value, {}),
                        artifacts=context.artifacts.get(agent_type.value, []),
                        llm_interactions=context.llm_interactions.get(agent_type.value, []),
                    )
                    
                except Exception as e:
                    logger.error(f"Agent {agent_type.value} failed: {e}")
                    await self.workflow_service.update_agent_run(
                        agent_run_id=agent_run_id,
                        status=AgentStatus.FAILED,
                        error_message=str(e),
                    )
                    raise
            
            # Pipeline completed successfully
            await self.workflow_service.update_workflow_status(
                workflow_id=workflow_id,
                status=WorkflowStatus.COMPLETED,
            )
            
            logger.info(f"Pipeline completed for workflow: {workflow_id}")
            
        except Exception as e:
            logger.error(f"Pipeline failed for workflow {workflow_id}: {e}")
            await self.workflow_service.update_workflow_status(
                workflow_id=workflow_id,
                status=WorkflowStatus.FAILED,
                error_message=str(e),
            )
            raise
        
        finally:
            # Cleanup
            if workflow_id in self._pending_prompts:
                del self._pending_prompts[workflow_id]
            if workflow_id in self._user_inputs:
                del self._user_inputs[workflow_id]
    
    async def submit_agent_prompt(
        self,
        workflow_id: str,
        agent_name: str,
        prompt: Optional[str] = None,
        requirements: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Submit user prompt for an agent"""
        
        # Store user input
        if workflow_id not in self._user_inputs:
            self._user_inputs[workflow_id] = {}
        
        self._user_inputs[workflow_id][agent_name] = {
            "prompt": prompt,
            "requirements": requirements or {},
        }
        
        # Signal that input is ready
        if (
            workflow_id in self._pending_prompts
            and agent_name in self._pending_prompts[workflow_id]
        ):
            self._pending_prompts[workflow_id][agent_name].set()
        
        return {
            "workflow_id": workflow_id,
            "agent_name": agent_name,
            "status": "prompt_received",
            "message": f"Prompt received for {agent_name}. Agent will proceed.",
        }
    
    async def skip_agent_prompt(
        self,
        workflow_id: str,
        agent_name: str,
    ) -> Dict[str, Any]:
        """Skip prompt for an agent and proceed with defaults"""
        
        # Signal to proceed without input
        if (
            workflow_id in self._pending_prompts
            and agent_name in self._pending_prompts[workflow_id]
        ):
            self._pending_prompts[workflow_id][agent_name].set()
        
        return {
            "workflow_id": workflow_id,
            "agent_name": agent_name,
            "status": "skipped",
            "message": f"Proceeding with default behavior for {agent_name}.",
        }
    
    async def run_inference(
        self,
        workflow_id: str,
        file: UploadFile,
    ) -> Dict[str, Any]:
        """Run inference on new data using trained model"""
        
        import joblib
        
        # Load model
        model_path = await self.storage_service.get_artifact_path(
            workflow_id=workflow_id,
            artifact_type="model",
        )
        
        if not model_path:
            raise ValueError("Model not found for this workflow")
        
        # Load feature registry
        registry_path = await self.storage_service.get_artifact_path(
            workflow_id=workflow_id,
            artifact_type="feature_registry",
        )
        
        # Load model and registry
        model = joblib.load(model_path)
        
        with open(registry_path, "r") as f:
            feature_registry = json.load(f)
        
        # Read input data
        content = await file.read()
        
        file_ext = file.filename.split(".")[-1].lower()
        if file_ext == "csv":
            df = pd.read_csv(pd.io.common.BytesIO(content))
        elif file_ext in ["xlsx", "xls"]:
            df = pd.read_excel(pd.io.common.BytesIO(content))
        else:
            raise ValueError(f"Unsupported file format: {file_ext}")
        
        # Apply same transformations as training
        # This would need the feature engineering pipeline to be serialized
        # For now, we'll assume the data is already processed
        
        # Make predictions
        feature_columns = feature_registry.get("feature_columns", [])
        
        # Ensure columns match
        available_columns = [col for col in feature_columns if col in df.columns]
        X = df[available_columns]
        
        predictions = model.predict(X)
        
        # Get target column name
        target_column = feature_registry.get("target_column", "prediction")
        
        # Add predictions to dataframe
        df[f"predicted_{target_column}"] = predictions
        
        # Save predictions
        predictions_path = await self.storage_service.save_artifact(
            workflow_id=workflow_id,
            artifact_type="predictions",
            content=df.to_csv(index=False).encode(),
            filename="predictions.csv",
        )
        
        return {
            "workflow_id": workflow_id,
            "prediction_count": len(predictions),
            "prediction_column": f"predicted_{target_column}",
            "predictions_file": predictions_path,
            "sample_predictions": predictions[:10].tolist(),
        }
