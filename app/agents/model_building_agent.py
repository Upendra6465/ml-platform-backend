"""
Model Building Agent
Handles model selection and configuration
"""

import os
import time
import json
from typing import Optional, Dict, Any, List

import pandas as pd
import numpy as np
from loguru import logger

from app.agents.base_agent import BaseAgent, AgentContext
from app.config import settings


class ModelBuildingAgent(BaseAgent):
    """Agent for model selection and building"""
    
    # Default models by problem type
    DEFAULT_MODELS = {
        "classification": [
            "LogisticRegression",
            "RandomForestClassifier",
            "GradientBoostingClassifier",
            "XGBClassifier",
        ],
        "regression": [
            "LinearRegression",
            "RandomForestRegressor",
            "GradientBoostingRegressor",
            "XGBRegressor",
        ],
        "clustering": [
            "KMeans",
            "DBSCAN",
            "AgglomerativeClustering",
        ],
    }
    
    # Default hyperparameter grids
    DEFAULT_HYPERPARAMS = {
        "LogisticRegression": {
            "C": [0.1, 1.0, 10.0],
            "max_iter": [1000],
        },
        "RandomForestClassifier": {
            "n_estimators": [50, 100, 200],
            "max_depth": [5, 10, None],
            "min_samples_split": [2, 5],
        },
        "GradientBoostingClassifier": {
            "n_estimators": [50, 100],
            "learning_rate": [0.05, 0.1, 0.2],
            "max_depth": [3, 5],
        },
        "XGBClassifier": {
            "n_estimators": [50, 100],
            "learning_rate": [0.05, 0.1],
            "max_depth": [3, 5, 7],
        },
        "LinearRegression": {},
        "RandomForestRegressor": {
            "n_estimators": [50, 100, 200],
            "max_depth": [5, 10, None],
        },
        "GradientBoostingRegressor": {
            "n_estimators": [50, 100],
            "learning_rate": [0.05, 0.1, 0.2],
            "max_depth": [3, 5],
        },
        "XGBRegressor": {
            "n_estimators": [50, 100],
            "learning_rate": [0.05, 0.1],
            "max_depth": [3, 5, 7],
        },
        "KMeans": {
            "n_clusters": [3, 5, 7, 10],
            "init": ["k-means++", "random"],
        },
    }
    
    def __init__(self, llm_client):
        super().__init__(llm_client, "model_building")
    
    async def execute(
        self,
        context: AgentContext,
        user_prompt: Optional[str] = None,
        user_requirements: Optional[Dict[str, Any]] = None,
    ) -> AgentContext:
        """Execute model building/selection"""
        
        self.log_start()
        start_time = time.time()
        
        try:
            # Load data to get info
            df = pd.read_csv(context.processed_data_path)
            
            # Determine problem type if not set
            if not context.problem_type:
                context.problem_type = await self._infer_problem_type(
                    df, context.target_column
                )
            
            # Get data info for model selection
            data_info = {
                "rows": df.shape[0],
                "features": len(context.feature_columns),
                "problem_type": context.problem_type,
                "target_column": context.target_column,
                "numeric_features": len(context.numeric_columns),
            }
            
            # Get LLM recommendations
            llm_recommendations = None
            if self.llm_client:
                llm_recommendations = await self.llm_client.recommend_model_selection(
                    data_info=data_info,
                    problem_type=context.problem_type,
                    user_prompt=user_prompt,
                )
                
                self.add_llm_interaction(
                    context,
                    f"Model selection for {context.problem_type}: {data_info}",
                    str(llm_recommendations)[:1000],
                )
            
            # Select models
            selected_models = await self._select_models(
                problem_type=context.problem_type,
                data_info=data_info,
                user_requirements=user_requirements,
                llm_recommendations=llm_recommendations,
            )
            
            # Build model configurations
            model_configs = await self._build_model_configs(
                selected_models=selected_models,
                user_requirements=user_requirements,
                llm_recommendations=llm_recommendations,
            )
            
            # Determine evaluation metrics
            eval_metrics = await self._get_evaluation_metrics(
                context.problem_type,
                llm_recommendations,
            )
            
            # Update context
            context.selected_models = selected_models
            
            # Save model plan
            model_plan = {
                "problem_type": context.problem_type,
                "selected_models": selected_models,
                "model_configs": model_configs,
                "evaluation_metrics": eval_metrics,
                "data_info": data_info,
                "llm_recommendations": llm_recommendations,
            }
            
            plan_path = await self._save_model_plan(model_plan, context.workflow_id)
            
            # Set output and metrics
            self.set_output(context, model_plan)
            
            self.set_metrics(context, {
                "problem_type": context.problem_type,
                "models_selected": len(selected_models),
                "execution_time_seconds": time.time() - start_time,
            })
            
            self.add_artifact(context, plan_path)
            
            self.log_complete(time.time() - start_time)
            return context
            
        except Exception as e:
            self.log_error(e)
            raise
    
    async def _infer_problem_type(
        self,
        df: pd.DataFrame,
        target_column: Optional[str],
    ) -> str:
        """Infer problem type from data"""
        
        if not target_column or target_column not in df.columns:
            return "clustering"
        
        target = df[target_column]
        
        if pd.api.types.is_numeric_dtype(target):
            unique_ratio = target.nunique() / len(target)
            if unique_ratio < 0.05 or target.nunique() <= 10:
                return "classification"
            else:
                return "regression"
        else:
            return "classification"
    
    async def _select_models(
        self,
        problem_type: str,
        data_info: Dict[str, Any],
        user_requirements: Optional[Dict] = None,
        llm_recommendations: Optional[Dict] = None,
    ) -> List[str]:
        """Select models to try"""
        
        # Start with default models
        models = self.DEFAULT_MODELS.get(problem_type, []).copy()
        
        # Apply user requirements
        if user_requirements and "models" in user_requirements:
            models = user_requirements["models"]
        
        # Apply LLM recommendations
        if llm_recommendations and "recommended_models" in llm_recommendations:
            llm_models = llm_recommendations["recommended_models"]
            # Add recommended models that aren't already in list
            for model in llm_models:
                if model not in models:
                    models.append(model)
        
        # Limit based on dataset size (smaller datasets = simpler models)
        if data_info["rows"] < 1000:
            # Prefer simpler models for small datasets
            simple_models = ["LogisticRegression", "LinearRegression", "RandomForestClassifier", "RandomForestRegressor"]
            models = [m for m in models if m in simple_models] or models[:2]
        
        return models[:5]  # Limit to 5 models max
    
    async def _build_model_configs(
        self,
        selected_models: List[str],
        user_requirements: Optional[Dict] = None,
        llm_recommendations: Optional[Dict] = None,
    ) -> Dict[str, Dict]:
        """Build configuration for each model"""
        
        configs = {}
        
        for model_name in selected_models:
            # Start with defaults
            config = self.DEFAULT_HYPERPARAMS.get(model_name, {}).copy()
            
            # Override with LLM recommendations
            if llm_recommendations and "model_configs" in llm_recommendations:
                llm_config = llm_recommendations["model_configs"].get(model_name, {})
                config.update(llm_config)
            
            # Override with user requirements
            if user_requirements and "hyperparameters" in user_requirements:
                user_config = user_requirements["hyperparameters"].get(model_name, {})
                config.update(user_config)
            
            configs[model_name] = config
        
        return configs
    
    async def _get_evaluation_metrics(
        self,
        problem_type: str,
        llm_recommendations: Optional[Dict] = None,
    ) -> List[str]:
        """Get evaluation metrics for problem type"""
        
        default_metrics = {
            "classification": ["accuracy", "precision", "recall", "f1", "roc_auc"],
            "regression": ["r2", "rmse", "mae", "mape"],
            "clustering": ["silhouette_score", "calinski_harabasz_score"],
        }
        
        metrics = default_metrics.get(problem_type, ["accuracy"])
        
        # Add LLM recommended metrics
        if llm_recommendations and "evaluation_metrics" in llm_recommendations:
            for metric in llm_recommendations["evaluation_metrics"]:
                if metric not in metrics:
                    metrics.append(metric)
        
        return metrics
    
    async def _save_model_plan(
        self,
        model_plan: Dict[str, Any],
        workflow_id: str,
    ) -> str:
        """Save model plan to disk"""
        
        output_dir = os.path.join(settings.ARTIFACTS_DIR, workflow_id)
        os.makedirs(output_dir, exist_ok=True)
        
        output_path = os.path.join(output_dir, "model_plan.json")
        
        with open(output_path, "w") as f:
            json.dump(model_plan, f, indent=2, default=str)
        
        self.logger.info(f"Saved model plan: {output_path}")
        return output_path
