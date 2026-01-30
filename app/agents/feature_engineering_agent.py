"""
Feature Engineering Agent
Handles feature transformations and engineering
"""

import os
import time
import json
from typing import Optional, Dict, Any, List

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer
import joblib
from loguru import logger

from app.agents.base_agent import BaseAgent, AgentContext
from app.config import settings


class FeatureEngineeringAgent(BaseAgent):
    """Agent for feature engineering"""
    
    def __init__(self, llm_client):
        super().__init__(llm_client, "feature_engineering")
    
    async def execute(
        self,
        context: AgentContext,
        user_prompt: Optional[str] = None,
        user_requirements: Optional[Dict[str, Any]] = None,
    ) -> AgentContext:
        """Execute feature engineering"""
        
        self.log_start()
        start_time = time.time()
        
        try:
            # Load data
            df = pd.read_csv(context.processed_data_path)
            original_columns = df.columns.tolist()
            
            # Get LLM recommendations
            llm_recommendations = None
            if self.llm_client:
                llm_recommendations = await self.llm_client.recommend_feature_engineering(
                    column_info=context.column_info,
                    target_column=context.target_column,
                    user_prompt=user_prompt,
                )
                
                self.add_llm_interaction(
                    context,
                    f"Feature engineering recommendations for: {context.column_info}",
                    str(llm_recommendations)[:1000],
                )
            
            # Identify column types
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
            
            # Remove target from feature columns
            if context.target_column:
                if context.target_column in numeric_cols:
                    numeric_cols.remove(context.target_column)
                if context.target_column in categorical_cols:
                    categorical_cols.remove(context.target_column)
            
            # Track transformations
            transformations = []
            encoders = {}
            scalers = {}
            
            # Handle missing values
            df, missing_transforms = await self._handle_missing_values(
                df, numeric_cols, categorical_cols
            )
            transformations.extend(missing_transforms)
            
            # Drop columns with high cardinality or ID-like columns
            columns_to_drop = await self._identify_columns_to_drop(
                df, categorical_cols, llm_recommendations
            )
            
            if columns_to_drop:
                df = df.drop(columns=columns_to_drop)
                categorical_cols = [c for c in categorical_cols if c not in columns_to_drop]
                transformations.append({
                    "type": "drop_columns",
                    "columns": columns_to_drop,
                    "reason": "High cardinality or ID-like columns",
                })
            
            # Encode categorical features
            df, cat_transforms, encoders = await self._encode_categorical(
                df, categorical_cols, context.target_column
            )
            transformations.extend(cat_transforms)
            
            # Scale numeric features
            df, scale_transforms, scalers = await self._scale_numeric(df, numeric_cols)
            transformations.extend(scale_transforms)
            
            # Apply user requirements if any
            if user_requirements:
                df, req_transforms = await self._apply_requirements(df, user_requirements)
                transformations.extend(req_transforms)
            
            # Update feature columns
            feature_columns = [c for c in df.columns if c != context.target_column]
            
            # Save processed data and artifacts
            processed_path, registry_path, pipeline_path = await self._save_artifacts(
                df=df,
                workflow_id=context.workflow_id,
                encoders=encoders,
                scalers=scalers,
                feature_columns=feature_columns,
                target_column=context.target_column,
            )
            
            # Update context
            context.processed_data_path = processed_path
            context.feature_columns = feature_columns
            context.numeric_columns = [c for c in feature_columns if c in df.select_dtypes(include=[np.number]).columns]
            context.categorical_columns = []  # All encoded now
            
            # Prepare output
            output = {
                "original_columns": original_columns,
                "final_columns": df.columns.tolist(),
                "feature_columns": feature_columns,
                "transformations": transformations,
                "columns_dropped": columns_to_drop,
                "llm_recommendations": llm_recommendations,
            }
            
            self.set_output(context, output)
            
            self.set_metrics(context, {
                "original_column_count": len(original_columns),
                "final_column_count": len(df.columns),
                "feature_count": len(feature_columns),
                "transformations_applied": len(transformations),
                "execution_time_seconds": time.time() - start_time,
            })
            
            self.add_artifact(context, processed_path)
            self.add_artifact(context, registry_path)
            self.add_artifact(context, pipeline_path)
            
            self.log_complete(time.time() - start_time)
            return context
            
        except Exception as e:
            self.log_error(e)
            raise
    
    async def _handle_missing_values(
        self,
        df: pd.DataFrame,
        numeric_cols: List[str],
        categorical_cols: List[str],
    ) -> tuple:
        """Handle missing values"""
        
        transformations = []
        
        # Numeric: impute with median
        if numeric_cols:
            num_missing = df[numeric_cols].isnull().sum().sum()
            if num_missing > 0:
                imputer = SimpleImputer(strategy="median")
                df[numeric_cols] = imputer.fit_transform(df[numeric_cols])
                transformations.append({
                    "type": "impute",
                    "columns": numeric_cols,
                    "strategy": "median",
                    "missing_count": int(num_missing),
                })
        
        # Categorical: impute with mode
        if categorical_cols:
            cat_missing = df[categorical_cols].isnull().sum().sum()
            if cat_missing > 0:
                imputer = SimpleImputer(strategy="most_frequent")
                df[categorical_cols] = imputer.fit_transform(df[categorical_cols])
                transformations.append({
                    "type": "impute",
                    "columns": categorical_cols,
                    "strategy": "most_frequent",
                    "missing_count": int(cat_missing),
                })
        
        return df, transformations
    
    async def _identify_columns_to_drop(
        self,
        df: pd.DataFrame,
        categorical_cols: List[str],
        llm_recommendations: Optional[Dict] = None,
    ) -> List[str]:
        """Identify columns to drop"""
        
        columns_to_drop = []
        
        for col in categorical_cols:
            # Drop high cardinality columns (>50% unique values)
            if df[col].nunique() / len(df) > 0.5:
                columns_to_drop.append(col)
                continue
            
            # Drop ID-like columns
            if any(id_pattern in col.lower() for id_pattern in ["id", "uuid", "guid", "key"]):
                if df[col].nunique() == len(df):
                    columns_to_drop.append(col)
        
        # Add LLM recommended drops
        if llm_recommendations and "columns_to_drop" in llm_recommendations:
            for col in llm_recommendations["columns_to_drop"]:
                if col in df.columns and col not in columns_to_drop:
                    columns_to_drop.append(col)
        
        return columns_to_drop
    
    async def _encode_categorical(
        self,
        df: pd.DataFrame,
        categorical_cols: List[str],
        target_column: Optional[str],
    ) -> tuple:
        """Encode categorical features"""
        
        transformations = []
        encoders = {}
        
        for col in categorical_cols:
            if col == target_column:
                continue
            
            unique_count = df[col].nunique()
            
            if unique_count == 2:
                # Binary encoding
                encoder = LabelEncoder()
                df[col] = encoder.fit_transform(df[col].astype(str))
                encoders[col] = {"type": "label", "encoder": encoder}
                transformations.append({
                    "type": "label_encode",
                    "column": col,
                    "unique_values": unique_count,
                })
            elif unique_count <= 10:
                # One-hot encoding for low cardinality
                dummies = pd.get_dummies(df[col], prefix=col, drop_first=True)
                df = pd.concat([df.drop(col, axis=1), dummies], axis=1)
                encoders[col] = {"type": "onehot", "columns": dummies.columns.tolist()}
                transformations.append({
                    "type": "onehot_encode",
                    "column": col,
                    "new_columns": dummies.columns.tolist(),
                })
            else:
                # Label encoding for higher cardinality
                encoder = LabelEncoder()
                df[col] = encoder.fit_transform(df[col].astype(str))
                encoders[col] = {"type": "label", "encoder": encoder}
                transformations.append({
                    "type": "label_encode",
                    "column": col,
                    "unique_values": unique_count,
                })
        
        return df, transformations, encoders
    
    async def _scale_numeric(
        self,
        df: pd.DataFrame,
        numeric_cols: List[str],
    ) -> tuple:
        """Scale numeric features"""
        
        transformations = []
        scalers = {}
        
        if numeric_cols:
            scaler = StandardScaler()
            df[numeric_cols] = scaler.fit_transform(df[numeric_cols])
            
            scalers["standard"] = {
                "columns": numeric_cols,
                "scaler": scaler,
            }
            
            transformations.append({
                "type": "standard_scale",
                "columns": numeric_cols,
            })
        
        return df, transformations, scalers
    
    async def _apply_requirements(
        self,
        df: pd.DataFrame,
        requirements: Dict[str, Any],
    ) -> tuple:
        """Apply user-specified requirements"""
        
        transformations = []
        
        # Custom column drops
        if "drop_columns" in requirements:
            cols_to_drop = [c for c in requirements["drop_columns"] if c in df.columns]
            if cols_to_drop:
                df = df.drop(columns=cols_to_drop)
                transformations.append({
                    "type": "drop_columns",
                    "columns": cols_to_drop,
                    "reason": "User requested",
                })
        
        # Custom derived features
        if "derived_features" in requirements:
            for feature in requirements["derived_features"]:
                name = feature.get("name")
                formula = feature.get("formula")
                # This would need a safe expression evaluator
                # For now, just log
                self.logger.info(f"Derived feature requested: {name} = {formula}")
        
        return df, transformations
    
    async def _save_artifacts(
        self,
        df: pd.DataFrame,
        workflow_id: str,
        encoders: Dict,
        scalers: Dict,
        feature_columns: List[str],
        target_column: Optional[str],
    ) -> tuple:
        """Save processed data and artifacts"""
        
        # Create directories
        processed_dir = os.path.join(settings.PROCESSED_DIR, workflow_id)
        artifacts_dir = os.path.join(settings.ARTIFACTS_DIR, workflow_id)
        os.makedirs(processed_dir, exist_ok=True)
        os.makedirs(artifacts_dir, exist_ok=True)
        
        # Save processed data
        processed_path = os.path.join(processed_dir, "engineered_data.csv")
        df.to_csv(processed_path, index=False)
        
        # Save feature registry
        registry = {
            "feature_columns": feature_columns,
            "target_column": target_column,
            "encoders": {k: v.get("type") for k, v in encoders.items()},
            "scalers": list(scalers.keys()),
        }
        registry_path = os.path.join(artifacts_dir, "feature_registry.json")
        with open(registry_path, "w") as f:
            json.dump(registry, f, indent=2)
        
        # Save preprocessing pipeline
        pipeline = {
            "encoders": {},
            "scalers": {},
        }
        
        # Save encoders
        for col, enc_info in encoders.items():
            if enc_info["type"] == "label":
                enc_path = os.path.join(artifacts_dir, f"encoder_{col}.pkl")
                joblib.dump(enc_info["encoder"], enc_path)
                pipeline["encoders"][col] = enc_path
        
        # Save scalers
        for name, scaler_info in scalers.items():
            scaler_path = os.path.join(artifacts_dir, f"scaler_{name}.pkl")
            joblib.dump(scaler_info["scaler"], scaler_path)
            pipeline["scalers"][name] = scaler_path
        
        pipeline_path = os.path.join(artifacts_dir, "preprocessing_pipeline.json")
        with open(pipeline_path, "w") as f:
            json.dump(pipeline, f, indent=2)
        
        return processed_path, registry_path, pipeline_path
