"""
Ingestion Agent
Handles data loading, validation, and initial cleaning
"""

import os
import time
from typing import Optional, Dict, Any

import pandas as pd
from loguru import logger

from app.agents.base_agent import BaseAgent, AgentContext
from app.config import settings


class IngestionAgent(BaseAgent):
    """Agent for data ingestion and initial processing"""
    
    def __init__(self, llm_client):
        super().__init__(llm_client, "ingestion")
    
    async def execute(
        self,
        context: AgentContext,
        user_prompt: Optional[str] = None,
        user_requirements: Optional[Dict[str, Any]] = None,
    ) -> AgentContext:
        """Execute data ingestion"""
        
        self.log_start()
        start_time = time.time()
        
        try:
            # Load dataset
            df = await self._load_dataset(context.dataset_path)
            
            # Get initial info
            initial_shape = df.shape
            
            # Apply user requirements if any
            if user_requirements:
                df = await self._apply_requirements(df, user_requirements)
            
            # Clean data
            df = await self._clean_data(df, user_prompt)
            
            # Save processed data
            processed_path = await self._save_processed_data(
                df, context.workflow_id
            )
            
            # Update context
            context.processed_data_path = processed_path
            context.dataframe_info = {
                "initial_rows": initial_shape[0],
                "initial_columns": initial_shape[1],
                "final_rows": df.shape[0],
                "final_columns": df.shape[1],
                "columns": df.columns.tolist(),
                "dtypes": df.dtypes.astype(str).to_dict(),
            }
            
            # Set output and metrics
            self.set_output(context, {
                "processed_data_path": processed_path,
                "rows_processed": df.shape[0],
                "columns_processed": df.shape[1],
                "rows_removed": initial_shape[0] - df.shape[0],
            })
            
            self.set_metrics(context, {
                "initial_row_count": initial_shape[0],
                "final_row_count": df.shape[0],
                "duplicate_rows_removed": initial_shape[0] - df.shape[0],
                "execution_time_seconds": time.time() - start_time,
            })
            
            self.add_artifact(context, processed_path)
            
            self.log_complete(time.time() - start_time)
            return context
            
        except Exception as e:
            self.log_error(e)
            raise
    
    async def _load_dataset(self, file_path: str) -> pd.DataFrame:
        """Load dataset from file"""
        
        file_ext = os.path.splitext(file_path)[1].lower()
        
        if file_ext == ".csv":
            df = pd.read_csv(file_path)
        elif file_ext in [".xlsx", ".xls"]:
            df = pd.read_excel(file_path)
        elif file_ext == ".parquet":
            df = pd.read_parquet(file_path)
        elif file_ext == ".json":
            df = pd.read_json(file_path)
        else:
            raise ValueError(f"Unsupported file format: {file_ext}")
        
        self.logger.info(f"Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")
        return df
    
    async def _apply_requirements(
        self,
        df: pd.DataFrame,
        requirements: Dict[str, Any],
    ) -> pd.DataFrame:
        """Apply user-specified requirements"""
        
        # Select specific columns
        if "columns" in requirements:
            columns = requirements["columns"]
            available_cols = [c for c in columns if c in df.columns]
            df = df[available_cols]
            self.logger.info(f"Selected {len(available_cols)} columns")
        
        # Filter rows
        if "row_filter" in requirements:
            # Example: {"column": "age", "operator": ">", "value": 18}
            filter_spec = requirements["row_filter"]
            col = filter_spec.get("column")
            op = filter_spec.get("operator")
            val = filter_spec.get("value")
            
            if col and op and val is not None:
                if op == ">":
                    df = df[df[col] > val]
                elif op == "<":
                    df = df[df[col] < val]
                elif op == "==":
                    df = df[df[col] == val]
                elif op == "!=":
                    df = df[df[col] != val]
                
                self.logger.info(f"Applied filter: {col} {op} {val}")
        
        # Sample data
        if "sample_size" in requirements:
            sample_size = min(requirements["sample_size"], len(df))
            df = df.sample(n=sample_size, random_state=42)
            self.logger.info(f"Sampled {sample_size} rows")
        
        return df
    
    async def _clean_data(
        self,
        df: pd.DataFrame,
        user_prompt: Optional[str] = None,
    ) -> pd.DataFrame:
        """Clean data - remove duplicates, handle basic issues"""
        
        # Remove exact duplicates
        initial_rows = len(df)
        df = df.drop_duplicates()
        duplicates_removed = initial_rows - len(df)
        
        if duplicates_removed > 0:
            self.logger.info(f"Removed {duplicates_removed} duplicate rows")
        
        # Remove rows where all values are null
        df = df.dropna(how="all")
        
        # Remove columns where all values are null
        null_cols = df.columns[df.isnull().all()].tolist()
        if null_cols:
            df = df.drop(columns=null_cols)
            self.logger.info(f"Removed {len(null_cols)} empty columns: {null_cols}")
        
        # If user prompt asks for specific cleaning, use LLM
        if user_prompt and self.llm_client:
            # Get LLM recommendations for cleaning
            column_info = [
                {
                    "name": col,
                    "dtype": str(df[col].dtype),
                    "null_count": int(df[col].isnull().sum()),
                    "unique_count": int(df[col].nunique()),
                }
                for col in df.columns
            ]
            
            # This would be used for advanced cleaning based on LLM recommendations
            # For now, we'll stick with basic cleaning
        
        return df
    
    async def _save_processed_data(
        self,
        df: pd.DataFrame,
        workflow_id: str,
    ) -> str:
        """Save processed data to disk"""
        
        output_dir = os.path.join(settings.PROCESSED_DIR, workflow_id)
        os.makedirs(output_dir, exist_ok=True)
        
        output_path = os.path.join(output_dir, "ingested_data.csv")
        df.to_csv(output_path, index=False)
        
        self.logger.info(f"Saved processed data: {output_path}")
        return output_path
