"""
Workflow Service
Manages workflow lifecycle and database operations
"""

import uuid
from datetime import datetime
from typing import Optional, List, Dict, Any

from sqlalchemy import select, update
from sqlalchemy.orm import selectinload
from loguru import logger

from app.database import async_session_maker, Workflow, Dataset, AgentRun, WorkflowStatus, AgentStatus, AgentType
from app.schemas import WorkflowConfig, WorkflowResponse, WorkflowStatusResponse, AgentStatusInfo


class WorkflowService:
    """Service for workflow management"""
    
    async def create_workflow(
        self,
        dataset_id: str,
        workflow_name: str,
        target_column: Optional[str] = None,
        config: Optional[WorkflowConfig] = None,
    ) -> WorkflowResponse:
        """Create a new workflow"""
        
        async with async_session_maker() as session:
            # Verify dataset exists
            dataset_query = select(Dataset).where(Dataset.id == dataset_id)
            result = await session.execute(dataset_query)
            dataset = result.scalar_one_or_none()
            
            if not dataset:
                raise ValueError(f"Dataset not found: {dataset_id}")
            
            # Create workflow
            workflow = Workflow(
                id=str(uuid.uuid4()),
                name=workflow_name,
                dataset_id=dataset_id,
                target_column=target_column,
                status=WorkflowStatus.CREATED,
                config=config.model_dump() if config else {},
            )
            
            session.add(workflow)
            await session.commit()
            await session.refresh(workflow)
            
            logger.info(f"Created workflow: {workflow.id}")
            
            return WorkflowResponse(
                id=workflow.id,
                name=workflow.name,
                dataset_id=workflow.dataset_id,
                target_column=workflow.target_column,
                status=workflow.status.value,
                created_at=workflow.created_at,
            )
    
    async def get_workflow_status(self, workflow_id: str) -> Optional[WorkflowStatusResponse]:
        """Get detailed workflow status"""
        
        async with async_session_maker() as session:
            query = (
                select(Workflow)
                .options(selectinload(Workflow.agent_runs))
                .where(Workflow.id == workflow_id)
            )
            result = await session.execute(query)
            workflow = result.scalar_one_or_none()
            
            if not workflow:
                return None
            
            # Build agent status list
            agents = []
            agent_order = list(AgentType)
            completed_count = 0
            
            for agent_type in agent_order:
                # Find agent run for this type
                agent_run = next(
                    (ar for ar in workflow.agent_runs if ar.agent_type == agent_type),
                    None
                )
                
                if agent_run:
                    agents.append(AgentStatusInfo(
                        agent_type=agent_type.value,
                        status=agent_run.status.value,
                        started_at=agent_run.started_at,
                        completed_at=agent_run.completed_at,
                        has_user_prompt=bool(agent_run.user_prompt),
                        metrics=agent_run.metrics or {},
                        error_message=agent_run.error_message,
                    ))
                    if agent_run.status == AgentStatus.COMPLETED:
                        completed_count += 1
                else:
                    agents.append(AgentStatusInfo(
                        agent_type=agent_type.value,
                        status="pending",
                    ))
            
            # Calculate progress
            total_agents = len(agent_order)
            progress = (completed_count / total_agents) * 100
            
            return WorkflowStatusResponse(
                id=workflow.id,
                name=workflow.name,
                status=workflow.status.value,
                current_agent=workflow.current_agent.value if workflow.current_agent else None,
                agents=agents,
                progress_percentage=progress,
                mlflow_experiment_id=workflow.mlflow_experiment_id,
                created_at=workflow.created_at,
                updated_at=workflow.updated_at,
                completed_at=workflow.completed_at,
                error_message=workflow.error_message,
            )
    
    async def list_workflows(
        self,
        skip: int = 0,
        limit: int = 20,
    ) -> List[Dict[str, Any]]:
        """List all workflows with pagination"""
        
        async with async_session_maker() as session:
            query = (
                select(Workflow)
                .order_by(Workflow.created_at.desc())
                .offset(skip)
                .limit(limit)
            )
            result = await session.execute(query)
            workflows = result.scalars().all()
            
            return [
                {
                    "id": w.id,
                    "name": w.name,
                    "status": w.status.value,
                    "current_agent": w.current_agent.value if w.current_agent else None,
                    "created_at": w.created_at.isoformat(),
                    "updated_at": w.updated_at.isoformat(),
                }
                for w in workflows
            ]
    
    async def update_workflow_status(
        self,
        workflow_id: str,
        status: WorkflowStatus,
        current_agent: Optional[AgentType] = None,
        error_message: Optional[str] = None,
    ):
        """Update workflow status"""
        
        async with async_session_maker() as session:
            update_data = {
                "status": status,
                "updated_at": datetime.utcnow(),
            }
            
            if current_agent is not None:
                update_data["current_agent"] = current_agent
            
            if error_message is not None:
                update_data["error_message"] = error_message
            
            if status == WorkflowStatus.COMPLETED:
                update_data["completed_at"] = datetime.utcnow()
            
            stmt = (
                update(Workflow)
                .where(Workflow.id == workflow_id)
                .values(**update_data)
            )
            await session.execute(stmt)
            await session.commit()
    
    async def create_agent_run(
        self,
        workflow_id: str,
        agent_type: AgentType,
    ) -> str:
        """Create a new agent run record"""
        
        async with async_session_maker() as session:
            agent_run = AgentRun(
                id=str(uuid.uuid4()),
                workflow_id=workflow_id,
                agent_type=agent_type,
                status=AgentStatus.PENDING,
            )
            
            session.add(agent_run)
            await session.commit()
            
            return agent_run.id
    
    async def update_agent_run(
        self,
        agent_run_id: str,
        status: Optional[AgentStatus] = None,
        user_prompt: Optional[str] = None,
        user_requirements: Optional[Dict] = None,
        input_data: Optional[Dict] = None,
        output_data: Optional[Dict] = None,
        metrics: Optional[Dict] = None,
        artifacts: Optional[List] = None,
        llm_interactions: Optional[List] = None,
        error_message: Optional[str] = None,
    ):
        """Update an agent run record"""
        
        async with async_session_maker() as session:
            update_data = {}
            
            if status is not None:
                update_data["status"] = status
                if status == AgentStatus.RUNNING:
                    update_data["started_at"] = datetime.utcnow()
                elif status in [AgentStatus.COMPLETED, AgentStatus.FAILED]:
                    update_data["completed_at"] = datetime.utcnow()
            
            if user_prompt is not None:
                update_data["user_prompt"] = user_prompt
            if user_requirements is not None:
                update_data["user_requirements"] = user_requirements
            if input_data is not None:
                update_data["input_data"] = input_data
            if output_data is not None:
                update_data["output_data"] = output_data
            if metrics is not None:
                update_data["metrics"] = metrics
            if artifacts is not None:
                update_data["artifacts"] = artifacts
            if llm_interactions is not None:
                update_data["llm_interactions"] = llm_interactions
            if error_message is not None:
                update_data["error_message"] = error_message
            
            if update_data:
                stmt = (
                    update(AgentRun)
                    .where(AgentRun.id == agent_run_id)
                    .values(**update_data)
                )
                await session.execute(stmt)
                await session.commit()
    
    async def get_workflow_results(self, workflow_id: str) -> Optional[Dict[str, Any]]:
        """Get all results from a completed workflow"""
        
        async with async_session_maker() as session:
            query = (
                select(Workflow)
                .options(selectinload(Workflow.agent_runs))
                .where(Workflow.id == workflow_id)
            )
            result = await session.execute(query)
            workflow = result.scalar_one_or_none()
            
            if not workflow:
                return None
            
            # Aggregate results from all agents
            results = {
                "workflow_id": workflow.id,
                "workflow_name": workflow.name,
                "status": workflow.status.value,
                "agents": {},
                "artifacts": workflow.results.get("artifacts", {}),
                "completed_at": workflow.completed_at.isoformat() if workflow.completed_at else None,
            }
            
            for agent_run in workflow.agent_runs:
                results["agents"][agent_run.agent_type.value] = {
                    "status": agent_run.status.value,
                    "output_data": agent_run.output_data,
                    "metrics": agent_run.metrics,
                    "artifacts": agent_run.artifacts,
                }
            
            return results
    
    async def get_workflow_metrics(self, workflow_id: str) -> Optional[Dict[str, Any]]:
        """Get model metrics for a workflow"""
        
        async with async_session_maker() as session:
            query = (
                select(AgentRun)
                .where(
                    AgentRun.workflow_id == workflow_id,
                    AgentRun.agent_type == AgentType.MODEL_TRAINING,
                )
            )
            result = await session.execute(query)
            agent_run = result.scalar_one_or_none()
            
            if not agent_run:
                return None
            
            return {
                "workflow_id": workflow_id,
                "metrics": agent_run.metrics,
                "output_data": agent_run.output_data,
            }
