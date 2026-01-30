"""
EDA Agent
Performs Exploratory Data Analysis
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


class EDAAgent(BaseAgent):
    """Agent for Exploratory Data Analysis"""
    
    def __init__(self, llm_client):
        super().__init__(llm_client, "eda")
    
    async def execute(
        self,
        context: AgentContext,
        user_prompt: Optional[str] = None,
        user_requirements: Optional[Dict[str, Any]] = None,
    ) -> AgentContext:
        """Execute EDA"""
        
        self.log_start()
        start_time = time.time()
        
        try:
            # Load processed data
            df = pd.read_csv(context.processed_data_path)
            
            # Generate statistics
            stats = await self._generate_statistics(df)
            
            # Analyze columns
            column_info = await self._analyze_columns(df)
            
            # Detect outliers
            outliers = await self._detect_outliers(df)
            
            # Calculate correlations
            correlations = await self._calculate_correlations(df)
            
            # Get LLM insights if available
            llm_insights = None
            if self.llm_client:
                data_summary = {
                    "shape": {"rows": df.shape[0], "columns": df.shape[1]},
                    "columns": column_info,
                    "statistics": stats,
                }
                
                llm_insights = await self.llm_client.analyze_data_for_eda(
                    data_summary=data_summary,
                    user_prompt=user_prompt,
                )
                
                self.add_llm_interaction(
                    context,
                    f"Analyze data for EDA: {json.dumps(data_summary)[:500]}",
                    str(llm_insights)[:1000],
                )
            
            # Calculate data quality score
            quality_score = await self._calculate_quality_score(df, column_info)
            
            # Update context
            context.column_info = column_info
            context.numeric_columns = [
                col["name"] for col in column_info if col["type"] == "numeric"
            ]
            context.categorical_columns = [
                col["name"] for col in column_info if col["type"] == "categorical"
            ]
            
            # Prepare EDA report
            eda_report = {
                "dataset_shape": {"rows": df.shape[0], "columns": df.shape[1]},
                "columns": column_info,
                "statistics": stats,
                "outliers": outliers,
                "correlations": correlations,
                "data_quality_score": quality_score,
                "llm_insights": llm_insights,
            }
            
            # Save EDA report
            report_path = await self._save_eda_report(
                eda_report, context.workflow_id
            )
            
            # Set output and metrics
            self.set_output(context, eda_report)
            
            self.set_metrics(context, {
                "row_count": df.shape[0],
                "column_count": df.shape[1],
                "numeric_columns": len(context.numeric_columns),
                "categorical_columns": len(context.categorical_columns),
                "missing_value_percentage": float(df.isnull().sum().sum() / (df.shape[0] * df.shape[1]) * 100),
                "data_quality_score": quality_score,
                "execution_time_seconds": time.time() - start_time,
            })
            
            self.add_artifact(context, report_path)
            
            self.log_complete(time.time() - start_time)
            return context
            
        except Exception as e:
            self.log_error(e)
            raise
    
    async def _generate_statistics(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Generate descriptive statistics"""
        
        stats = {}
        
        # Numeric columns
        numeric_df = df.select_dtypes(include=[np.number])
        if not numeric_df.empty:
            desc = numeric_df.describe()
            for col in numeric_df.columns:
                stats[col] = {
                    "count": int(desc.loc["count", col]),
                    "mean": float(desc.loc["mean", col]),
                    "std": float(desc.loc["std", col]),
                    "min": float(desc.loc["min", col]),
                    "25%": float(desc.loc["25%", col]),
                    "50%": float(desc.loc["50%", col]),
                    "75%": float(desc.loc["75%", col]),
                    "max": float(desc.loc["max", col]),
                }
        
        # Categorical columns
        cat_df = df.select_dtypes(include=["object", "category"])
        for col in cat_df.columns:
            value_counts = cat_df[col].value_counts()
            stats[col] = {
                "count": int(cat_df[col].count()),
                "unique": int(cat_df[col].nunique()),
                "top": str(value_counts.index[0]) if len(value_counts) > 0 else None,
                "freq": int(value_counts.iloc[0]) if len(value_counts) > 0 else 0,
            }
        
        return stats
    
    async def _analyze_columns(self, df: pd.DataFrame) -> List[Dict[str, Any]]:
        """Analyze each column in detail"""
        
        column_info = []
        
        for col in df.columns:
            info = {
                "name": col,
                "dtype": str(df[col].dtype),
                "null_count": int(df[col].isnull().sum()),
                "null_percentage": float(df[col].isnull().sum() / len(df) * 100),
                "unique_count": int(df[col].nunique()),
                "unique_percentage": float(df[col].nunique() / len(df) * 100),
            }
            
            # Determine column type
            if pd.api.types.is_numeric_dtype(df[col]):
                info["type"] = "numeric"
                info["mean"] = float(df[col].mean()) if not df[col].isnull().all() else None
                info["median"] = float(df[col].median()) if not df[col].isnull().all() else None
                info["std"] = float(df[col].std()) if not df[col].isnull().all() else None
            elif pd.api.types.is_datetime64_any_dtype(df[col]):
                info["type"] = "datetime"
                info["min_date"] = str(df[col].min())
                info["max_date"] = str(df[col].max())
            else:
                info["type"] = "categorical"
                info["sample_values"] = df[col].dropna().head(5).tolist()
            
            column_info.append(info)
        
        return column_info
    
    async def _detect_outliers(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Detect outliers using IQR method"""
        
        outliers = {}
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            outlier_mask = (df[col] < lower_bound) | (df[col] > upper_bound)
            outlier_count = outlier_mask.sum()
            
            if outlier_count > 0:
                outliers[col] = {
                    "count": int(outlier_count),
                    "percentage": float(outlier_count / len(df) * 100),
                    "lower_bound": float(lower_bound),
                    "upper_bound": float(upper_bound),
                }
        
        return outliers
    
    async def _calculate_correlations(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Calculate correlation matrix for numeric columns"""
        
        numeric_df = df.select_dtypes(include=[np.number])
        
        if numeric_df.shape[1] < 2:
            return {}
        
        corr_matrix = numeric_df.corr()
        
        # Find high correlations (excluding self-correlation)
        high_correlations = []
        for i, col1 in enumerate(corr_matrix.columns):
            for j, col2 in enumerate(corr_matrix.columns):
                if i < j:
                    corr_val = corr_matrix.loc[col1, col2]
                    if abs(corr_val) > 0.7:
                        high_correlations.append({
                            "column1": col1,
                            "column2": col2,
                            "correlation": float(corr_val),
                        })
        
        return {
            "matrix": corr_matrix.to_dict(),
            "high_correlations": high_correlations,
        }
    
    async def _calculate_quality_score(
        self,
        df: pd.DataFrame,
        column_info: List[Dict[str, Any]],
    ) -> float:
        """Calculate overall data quality score (0-100)"""
        
        scores = []
        
        # Completeness score (inverse of missing values)
        missing_ratio = df.isnull().sum().sum() / (df.shape[0] * df.shape[1])
        completeness_score = (1 - missing_ratio) * 100
        scores.append(completeness_score)
        
        # Uniqueness score (no duplicates)
        duplicate_ratio = df.duplicated().sum() / len(df)
        uniqueness_score = (1 - duplicate_ratio) * 100
        scores.append(uniqueness_score)
        
        # Consistency score (based on data types being consistent)
        consistency_score = 100  # Assume consistent if loaded successfully
        scores.append(consistency_score)
        
        # Calculate weighted average
        quality_score = sum(scores) / len(scores)
        
        return round(quality_score, 2)
    
    async def _save_eda_report(
        self,
        report: Dict[str, Any],
        workflow_id: str,
    ) -> str:
        """Save EDA report to disk"""
        
        output_dir = os.path.join(settings.ARTIFACTS_DIR, workflow_id)
        os.makedirs(output_dir, exist_ok=True)
        
        output_path = os.path.join(output_dir, "eda_report.json")
        
        with open(output_path, "w") as f:
            json.dump(report, f, indent=2, default=str)
        
        self.logger.info(f"Saved EDA report: {output_path}")
        return output_path
