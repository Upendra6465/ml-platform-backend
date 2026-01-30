"""
Labeling Agent
Handles data labeling for supervised learning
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


class LabelingAgent(BaseAgent):
    """Agent for data labeling"""
    
    def __init__(self, llm_client):
        super().__init__(llm_client, "labeling")
    
    async def execute(
        self,
        context: AgentContext,
        user_prompt: Optional[str] = None,
        user_requirements: Optional[Dict[str, Any]] = None,
    ) -> AgentContext:
        """Execute labeling operations"""
        
        self.log_start()
        start_time = time.time()
        
        try:
            # Load data
            df = pd.read_csv(context.processed_data_path)
            
            # Check if target column exists and has labels
            has_labels = False
            if context.target_column and context.target_column in df.columns:
                # Check if target has meaningful values
                non_null_count = df[context.target_column].notna().sum()
                if non_null_count > 0:
                    has_labels = True
                    self.logger.info(f"Target column '{context.target_column}' found with {non_null_count} labels")
            
            labeling_summary = {}
            
            if has_labels:
                # Analyze existing labels
                labeling_summary = await self._analyze_labels(df, context.target_column)
            else:
                # Generate labeling rules/suggestions using LLM
                if self.llm_client:
                    labeling_rules = await self.llm_client.generate_labeling_rules(
                        column_info=context.column_info,
                        target_description=user_prompt,
                        user_prompt=user_prompt,
                    )
                    
                    self.add_llm_interaction(
                        context,
                        f"Generate labeling rules: {user_prompt}",
                        str(labeling_rules)[:1000],
                    )
                    
                    # Apply rule-based labeling if rules are provided
                    if user_requirements and "labeling_rules" in user_requirements:
                        df = await self._apply_labeling_rules(
                            df, user_requirements["labeling_rules"]
                        )
                    
                    labeling_summary = {
                        "has_labels": False,
                        "labeling_suggestions": labeling_rules,
                        "message": "No target column found. Consider manual labeling or rule-based labeling.",
                    }
                else:
                    labeling_summary = {
                        "has_labels": False,
                        "message": "No target column found and no LLM available for suggestions.",
                    }
            
            # Determine problem type
            if has_labels:
                problem_type = await self._determine_problem_type(df, context.target_column)
                context.problem_type = problem_type
                labeling_summary["problem_type"] = problem_type
            
            # Save labeled data
            labeled_path = await self._save_labeled_data(df, context.workflow_id)
            
            # Update context
            context.processed_data_path = labeled_path
            
            # Set output and metrics
            self.set_output(context, labeling_summary)
            
            self.set_metrics(context, {
                "has_labels": has_labels,
                "label_count": int(df[context.target_column].notna().sum()) if has_labels else 0,
                "problem_type": context.problem_type,
                "execution_time_seconds": time.time() - start_time,
            })
            
            self.add_artifact(context, labeled_path)
            
            self.log_complete(time.time() - start_time)
            return context
            
        except Exception as e:
            self.log_error(e)
            raise
    
    async def _analyze_labels(
        self,
        df: pd.DataFrame,
        target_column: str,
    ) -> Dict[str, Any]:
        """Analyze existing labels"""
        
        target = df[target_column]
        
        analysis = {
            "has_labels": True,
            "target_column": target_column,
            "total_samples": len(df),
            "labeled_samples": int(target.notna().sum()),
            "unlabeled_samples": int(target.isna().sum()),
            "label_coverage": float(target.notna().sum() / len(df) * 100),
        }
        
        # Check if classification or regression
        if pd.api.types.is_numeric_dtype(target):
            unique_values = target.nunique()
            if unique_values <= 10:
                # Likely classification
                analysis["label_type"] = "categorical"
                analysis["unique_labels"] = unique_values
                analysis["label_distribution"] = target.value_counts().to_dict()
            else:
                # Likely regression
                analysis["label_type"] = "continuous"
                analysis["statistics"] = {
                    "mean": float(target.mean()),
                    "std": float(target.std()),
                    "min": float(target.min()),
                    "max": float(target.max()),
                }
        else:
            # Categorical
            analysis["label_type"] = "categorical"
            analysis["unique_labels"] = int(target.nunique())
            analysis["label_distribution"] = target.value_counts().to_dict()
        
        # Check for class imbalance
        if analysis["label_type"] == "categorical":
            value_counts = target.value_counts()
            if len(value_counts) >= 2:
                max_count = value_counts.max()
                min_count = value_counts.min()
                imbalance_ratio = max_count / min_count if min_count > 0 else float("inf")
                analysis["imbalance_ratio"] = float(imbalance_ratio)
                analysis["is_imbalanced"] = imbalance_ratio > 3
        
        return analysis
    
    async def _apply_labeling_rules(
        self,
        df: pd.DataFrame,
        rules: List[Dict[str, Any]],
    ) -> pd.DataFrame:
        """Apply rule-based labeling"""
        
        if "label_column" not in df.columns:
            df["label_column"] = None
        
        for rule in rules:
            condition = rule.get("condition")
            label = rule.get("label")
            column = rule.get("column")
            operator = rule.get("operator")
            value = rule.get("value")
            
            if all([column, operator, value, label]):
                if column in df.columns:
                    if operator == ">":
                        mask = df[column] > value
                    elif operator == "<":
                        mask = df[column] < value
                    elif operator == "==":
                        mask = df[column] == value
                    elif operator == ">=":
                        mask = df[column] >= value
                    elif operator == "<=":
                        mask = df[column] <= value
                    elif operator == "contains":
                        mask = df[column].astype(str).str.contains(str(value), na=False)
                    else:
                        continue
                    
                    df.loc[mask, "label_column"] = label
                    self.logger.info(f"Applied rule: {column} {operator} {value} -> {label}")
        
        return df
    
    async def _determine_problem_type(
        self,
        df: pd.DataFrame,
        target_column: str,
    ) -> str:
        """Determine ML problem type based on target"""
        
        target = df[target_column]
        
        if pd.api.types.is_numeric_dtype(target):
            unique_values = target.nunique()
            total_values = target.count()
            
            # If few unique values relative to total, likely classification
            if unique_values <= 10 or unique_values / total_values < 0.05:
                return "classification"
            else:
                return "regression"
        else:
            # Non-numeric target is classification
            return "classification"
    
    async def _save_labeled_data(
        self,
        df: pd.DataFrame,
        workflow_id: str,
    ) -> str:
        """Save labeled data"""
        
        output_dir = os.path.join(settings.PROCESSED_DIR, workflow_id)
        os.makedirs(output_dir, exist_ok=True)
        
        output_path = os.path.join(output_dir, "labeled_data.csv")
        df.to_csv(output_path, index=False)
        
        self.logger.info(f"Saved labeled data: {output_path}")
        return output_path
