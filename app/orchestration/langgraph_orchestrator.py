"""
LangGraph Workflow Orchestrator
Advanced workflow orchestration using LangGraph
"""

from typing import Dict, Any, Optional, TypedDict, Annotated, Sequence
from datetime import datetime
import asyncio
import operator

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from loguru import logger

from app.database import AgentType, WorkflowStatus, AgentStatus
from app.services.workflow_service import WorkflowService
from app.agents import (
    IngestionAgent,
    EDAAgent,
    LabelingAgent,
    FeatureEngineeringAgent,
    ModelBuildingAgent,
    ModelTrainingAgent,
    ModelDeploymentAgent,
    AgentContext,
)
from app.llm.mistral_client import MistralClient


class WorkflowState(TypedDict):
    """State passed through the workflow graph"""
    workflow_id: str
    context: AgentContext
    current_agent: str
    completed_agents: Annotated[Sequence[str], operator.add]
    user_prompts: Dict[str, str]
    user_requirements: Dict[str, Dict[str, Any]]
    interactive_mode: bool
    waiting_for_input: bool
    error: Optional[str]
    status: str


class LangGraphOrchestrator:
    """Orchestrator using LangGraph for complex workflow management"""
    
    def __init__(self):
        self.workflow_service = WorkflowService()
        self.llm_client = MistralClient()
        self.memory = MemorySaver()
        
        # Initialize agents
        self.agents = {
            "ingestion": IngestionAgent(self.llm_client),
            "eda": EDAAgent(self.llm_client),
            "labeling": LabelingAgent(self.llm_client),
            "feature_engineering": FeatureEngineeringAgent(self.llm_client),
            "model_building": ModelBuildingAgent(self.llm_client),
            "model_training": ModelTrainingAgent(self.llm_client),
            "model_deployment": ModelDeploymentAgent(self.llm_client),
        }
        
        # Build the workflow graph
        self.graph = self._build_graph()
    
    def _build_graph(self) -> StateGraph:
        """Build the LangGraph workflow"""
        
        workflow = StateGraph(WorkflowState)
        
        # Add nodes for each agent
        workflow.add_node("ingestion", self._run_ingestion)
        workflow.add_node("eda", self._run_eda)
        workflow.add_node("labeling", self._run_labeling)
        workflow.add_node("feature_engineering", self._run_feature_engineering)
        workflow.add_node("model_building", self._run_model_building)
        workflow.add_node("model_training", self._run_model_training)
        workflow.add_node("model_deployment", self._run_model_deployment)
        
        # Add user input nodes for interactive mode
        workflow.add_node("wait_for_input", self._wait_for_user_input)
        
        # Set entry point
        workflow.set_entry_point("ingestion")
        
        # Add edges with conditional routing
        workflow.add_conditional_edges(
            "ingestion",
            self._should_wait_for_input,
            {
                "wait": "wait_for_input",
                "continue": "eda",
            }
        )
        
        workflow.add_conditional_edges(
            "eda",
            self._should_wait_for_input,
            {
                "wait": "wait_for_input",
                "continue": "labeling",
            }
        )
        
        workflow.add_conditional_edges(
            "labeling",
            self._should_wait_for_input,
            {
                "wait": "wait_for_input",
                "continue": "feature_engineering",
            }
        )
        
        workflow.add_conditional_edges(
            "feature_engineering",
            self._should_wait_for_input,
            {
                "wait": "wait_for_input",
                "continue": "model_building",
            }
        )
        
        workflow.add_conditional_edges(
            "model_building",
            self._should_wait_for_input,
            {
                "wait": "wait_for_input",
                "continue": "model_training",
            }
        )
        
        workflow.add_conditional_edges(
            "model_training",
            self._should_continue_to_deployment,
            {
                "deploy": "model_deployment",
                "end": END,
            }
        )
        
        workflow.add_edge("model_deployment", END)
        
        # Wait for input routes back to current agent
        workflow.add_conditional_edges(
            "wait_for_input",
            self._route_after_input,
            {
                "eda": "eda",
                "labeling": "labeling",
                "feature_engineering": "feature_engineering",
                "model_building": "model_building",
                "model_training": "model_training",
                "model_deployment": "model_deployment",
            }
        )
        
        return workflow.compile(checkpointer=self.memory)
    
    async def _run_ingestion(self, state: WorkflowState) -> Dict[str, Any]:
        """Run ingestion agent"""
        return await self._run_agent("ingestion", state)
    
    async def _run_eda(self, state: WorkflowState) -> Dict[str, Any]:
        """Run EDA agent"""
        return await self._run_agent("eda", state)
    
    async def _run_labeling(self, state: WorkflowState) -> Dict[str, Any]:
        """Run labeling agent"""
        return await self._run_agent("labeling", state)
    
    async def _run_feature_engineering(self, state: WorkflowState) -> Dict[str, Any]:
        """Run feature engineering agent"""
        return await self._run_agent("feature_engineering", state)
    
    async def _run_model_building(self, state: WorkflowState) -> Dict[str, Any]:
        """Run model building agent"""
        return await self._run_agent("model_building", state)
    
    async def _run_model_training(self, state: WorkflowState) -> Dict[str, Any]:
        """Run model training agent"""
        return await self._run_agent("model_training", state)
    
    async def _run_model_deployment(self, state: WorkflowState) -> Dict[str, Any]:
        """Run model deployment agent"""
        return await self._run_agent("model_deployment", state)
    
    async def _run_agent(self, agent_name: str, state: WorkflowState) -> Dict[str, Any]:
        """Generic agent runner"""
        
        logger.info(f"Running agent: {agent_name}")
        
        try:
            agent = self.agents[agent_name]
            context = state["context"]
            
            # Get user prompts for this agent
            user_prompt = state["user_prompts"].get(agent_name)
            user_requirements = state["user_requirements"].get(agent_name, {})
            
            # Execute agent
            updated_context = await agent.execute(
                context=context,
                user_prompt=user_prompt,
                user_requirements=user_requirements,
            )
            
            return {
                "context": updated_context,
                "current_agent": agent_name,
                "completed_agents": [agent_name],
                "status": "running",
                "error": None,
            }
            
        except Exception as e:
            logger.error(f"Agent {agent_name} failed: {e}")
            return {
                "current_agent": agent_name,
                "error": str(e),
                "status": "failed",
            }
    
    async def _wait_for_user_input(self, state: WorkflowState) -> Dict[str, Any]:
        """Wait for user input node"""
        
        # This node is used in interactive mode
        # In practice, the workflow would be paused here
        # and resumed when user provides input
        
        return {
            "waiting_for_input": True,
            "status": "waiting_input",
        }
    
    def _should_wait_for_input(self, state: WorkflowState) -> str:
        """Determine if we should wait for user input"""
        
        if state.get("error"):
            return "continue"  # Skip to end on error
        
        if not state.get("interactive_mode", False):
            return "continue"
        
        # Check if next agent has pre-provided input
        next_agent = self._get_next_agent(state["current_agent"])
        if next_agent and next_agent not in state.get("user_prompts", {}):
            return "wait"
        
        return "continue"
    
    def _should_continue_to_deployment(self, state: WorkflowState) -> str:
        """Determine if we should proceed to deployment"""
        
        if state.get("error"):
            return "end"
        
        # Check if deployment was requested
        requirements = state.get("user_requirements", {})
        if requirements.get("model_deployment", {}).get("deploy", False):
            return "deploy"
        
        return "end"
    
    def _route_after_input(self, state: WorkflowState) -> str:
        """Route to next agent after receiving input"""
        
        return self._get_next_agent(state["current_agent"]) or "model_training"
    
    def _get_next_agent(self, current_agent: str) -> Optional[str]:
        """Get the next agent in sequence"""
        
        agent_order = [
            "ingestion",
            "eda",
            "labeling",
            "feature_engineering",
            "model_building",
            "model_training",
            "model_deployment",
        ]
        
        try:
            current_index = agent_order.index(current_agent)
            if current_index < len(agent_order) - 1:
                return agent_order[current_index + 1]
        except ValueError:
            pass
        
        return None
    
    async def run_workflow(
        self,
        workflow_id: str,
        context: AgentContext,
        interactive_mode: bool = True,
        user_prompts: Optional[Dict[str, str]] = None,
        user_requirements: Optional[Dict[str, Dict]] = None,
    ) -> Dict[str, Any]:
        """Run the complete workflow"""
        
        initial_state: WorkflowState = {
            "workflow_id": workflow_id,
            "context": context,
            "current_agent": "",
            "completed_agents": [],
            "user_prompts": user_prompts or {},
            "user_requirements": user_requirements or {},
            "interactive_mode": interactive_mode,
            "waiting_for_input": False,
            "error": None,
            "status": "running",
        }
        
        config = {"configurable": {"thread_id": workflow_id}}
        
        try:
            # Run the graph
            final_state = await self.graph.ainvoke(initial_state, config)
            
            return {
                "workflow_id": workflow_id,
                "status": "completed" if not final_state.get("error") else "failed",
                "completed_agents": final_state.get("completed_agents", []),
                "error": final_state.get("error"),
                "context": final_state.get("context"),
            }
            
        except Exception as e:
            logger.error(f"Workflow failed: {e}")
            return {
                "workflow_id": workflow_id,
                "status": "failed",
                "error": str(e),
            }
    
    async def resume_workflow(
        self,
        workflow_id: str,
        agent_name: str,
        user_prompt: Optional[str] = None,
        user_requirements: Optional[Dict] = None,
    ) -> Dict[str, Any]:
        """Resume a paused workflow with user input"""
        
        config = {"configurable": {"thread_id": workflow_id}}
        
        # Get current state
        state = await self.graph.aget_state(config)
        
        if state and state.values:
            # Update state with user input
            current_state = state.values
            current_state["user_prompts"][agent_name] = user_prompt
            current_state["user_requirements"][agent_name] = user_requirements or {}
            current_state["waiting_for_input"] = False
            
            # Resume workflow
            final_state = await self.graph.ainvoke(current_state, config)
            
            return {
                "workflow_id": workflow_id,
                "status": final_state.get("status"),
                "completed_agents": final_state.get("completed_agents", []),
            }
        
        return {"workflow_id": workflow_id, "status": "not_found"}
