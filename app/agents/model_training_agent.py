"""
Model Training Agent
Handles model training, evaluation, and selection
"""

import os
import time
import json
from typing import Optional, Dict, Any, List

import pandas as pd
import numpy as np
import joblib
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    r2_score, mean_squared_error, mean_absolute_error,
    silhouette_score, calinski_harabasz_score,
)
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import (
    RandomForestClassifier, RandomForestRegressor,
    GradientBoostingClassifier, GradientBoostingRegressor,
)
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from loguru import logger

from app.agents.base_agent import BaseAgent, AgentContext
from app.config import settings


class ModelTrainingAgent(BaseAgent):
    """Agent for model training and evaluation"""
    
    # Model class mapping
    MODEL_CLASSES = {
        "LogisticRegression": LogisticRegression,
        "LinearRegression": LinearRegression,
        "RandomForestClassifier": RandomForestClassifier,
        "RandomForestRegressor": RandomForestRegressor,
        "GradientBoostingClassifier": GradientBoostingClassifier,
        "GradientBoostingRegressor": GradientBoostingRegressor,
        "KMeans": KMeans,
        "DBSCAN": DBSCAN,
        "AgglomerativeClustering": AgglomerativeClustering,
    }
    
    def __init__(self, llm_client):
        super().__init__(llm_client, "model_training")
    
    async def execute(
        self,
        context: AgentContext,
        user_prompt: Optional[str] = None,
        user_requirements: Optional[Dict[str, Any]] = None,
    ) -> AgentContext:
        """Execute model training"""
        
        self.log_start()
        start_time = time.time()
        
        try:
            # Setup MLflow
            mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
            experiment_name = f"{settings.MLFLOW_EXPERIMENT_PREFIX}_{context.workflow_id}"
            
            try:
                experiment_id = mlflow.create_experiment(experiment_name)
            except:
                experiment = mlflow.get_experiment_by_name(experiment_name)
                experiment_id = experiment.experiment_id
            
            mlflow.set_experiment(experiment_name)
            
            # Load data
            df = pd.read_csv(context.processed_data_path)
            
            # Prepare features and target
            X = df[context.feature_columns]
            y = df[context.target_column] if context.target_column else None
            
            # Load model plan
            model_plan_path = os.path.join(
                settings.ARTIFACTS_DIR, context.workflow_id, "model_plan.json"
            )
            with open(model_plan_path, "r") as f:
                model_plan = json.load(f)
            
            # Split data
            test_size = context.config.get("test_size", settings.DEFAULT_TEST_SIZE)
            random_state = context.config.get("random_state", settings.DEFAULT_RANDOM_STATE)
            
            if y is not None:
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=test_size, random_state=random_state
                )
            else:
                X_train, X_test = X, X  # For clustering
            
            # Train models
            all_results = []
            best_model = None
            best_score = float("-inf")
            best_model_name = None
            
            for model_name in context.selected_models:
                self.logger.info(f"Training {model_name}...")
                
                with mlflow.start_run(run_name=model_name):
                    try:
                        # Get model class and config
                        model_class = self.MODEL_CLASSES.get(model_name)
                        if not model_class:
                            self.logger.warning(f"Unknown model: {model_name}")
                            continue
                        
                        model_config = model_plan["model_configs"].get(model_name, {})
                        
                        # Train model
                        if context.problem_type in ["classification", "regression"]:
                            model, metrics = await self._train_supervised(
                                model_class=model_class,
                                model_config=model_config,
                                X_train=X_train,
                                y_train=y_train,
                                X_test=X_test,
                                y_test=y_test,
                                problem_type=context.problem_type,
                            )
                        else:
                            model, metrics = await self._train_clustering(
                                model_class=model_class,
                                model_config=model_config,
                                X=X,
                            )
                        
                        # Log to MLflow
                        mlflow.log_params({"model_name": model_name})
                        for metric_name, metric_value in metrics.items():
                            if isinstance(metric_value, (int, float)):
                                mlflow.log_metric(metric_name, metric_value)
                        
                        # Log model
                        mlflow.sklearn.log_model(model, "model")
                        
                        # Track results
                        result = {
                            "model_name": model_name,
                            "metrics": metrics,
                            "run_id": mlflow.active_run().info.run_id,
                        }
                        all_results.append(result)
                        
                        # Check if best
                        primary_metric = self._get_primary_metric(context.problem_type)
                        score = metrics.get(primary_metric, 0)
                        
                        if score > best_score:
                            best_score = score
                            best_model = model
                            best_model_name = model_name
                        
                    except Exception as e:
                        self.logger.error(f"Error training {model_name}: {e}")
                        all_results.append({
                            "model_name": model_name,
                            "error": str(e),
                        })
            
            # Save best model
            model_path = await self._save_best_model(
                model=best_model,
                workflow_id=context.workflow_id,
            )
            
            # Calculate feature importance
            feature_importance = await self._get_feature_importance(
                model=best_model,
                feature_columns=context.feature_columns,
            )
            
            # Get LLM explanation
            llm_explanation = None
            if self.llm_client and best_model:
                best_metrics = next(
                    (r["metrics"] for r in all_results if r["model_name"] == best_model_name),
                    {}
                )
                llm_explanation = await self.llm_client.explain_model_results(
                    model_name=best_model_name,
                    metrics=best_metrics,
                    feature_importance=feature_importance,
                )
                
                self.add_llm_interaction(
                    context,
                    f"Explain results for {best_model_name}: {best_metrics}",
                    llm_explanation[:1000],
                )
            
            # Save metrics
            metrics_path = await self._save_metrics(
                all_results=all_results,
                best_model_name=best_model_name,
                feature_importance=feature_importance,
                workflow_id=context.workflow_id,
            )
            
            # Update context
            context.model_path = model_path
            
            # Prepare output
            output = {
                "best_model": best_model_name,
                "best_score": best_score,
                "all_results": all_results,
                "feature_importance": feature_importance,
                "model_path": model_path,
                "mlflow_experiment_id": experiment_id,
                "llm_explanation": llm_explanation,
            }
            
            self.set_output(context, output)
            
            self.set_metrics(context, {
                "best_model": best_model_name,
                "best_score": best_score,
                "models_trained": len([r for r in all_results if "error" not in r]),
                "execution_time_seconds": time.time() - start_time,
            })
            
            self.add_artifact(context, model_path)
            self.add_artifact(context, metrics_path)
            
            self.log_complete(time.time() - start_time)
            return context
            
        except Exception as e:
            self.log_error(e)
            raise
    
    async def _train_supervised(
        self,
        model_class,
        model_config: Dict,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        problem_type: str,
    ) -> tuple:
        """Train supervised model with hyperparameter tuning"""
        
        # Check if we have hyperparameters to tune
        param_grid = {k: v for k, v in model_config.items() if isinstance(v, list)}
        fixed_params = {k: v for k, v in model_config.items() if not isinstance(v, list)}
        
        if param_grid:
            # Grid search
            base_model = model_class(**fixed_params)
            grid_search = GridSearchCV(
                base_model,
                param_grid,
                cv=3,
                scoring="accuracy" if problem_type == "classification" else "r2",
                n_jobs=-1,
            )
            grid_search.fit(X_train, y_train)
            model = grid_search.best_estimator_
        else:
            # Direct training
            model = model_class(**model_config)
            model.fit(X_train, y_train)
        
        # Evaluate
        y_pred = model.predict(X_test)
        
        metrics = {}
        if problem_type == "classification":
            metrics["accuracy"] = float(accuracy_score(y_test, y_pred))
            
            # Handle multiclass
            average = "binary" if len(np.unique(y_test)) == 2 else "weighted"
            metrics["precision"] = float(precision_score(y_test, y_pred, average=average, zero_division=0))
            metrics["recall"] = float(recall_score(y_test, y_pred, average=average, zero_division=0))
            metrics["f1"] = float(f1_score(y_test, y_pred, average=average, zero_division=0))
            
            # ROC AUC for binary classification
            if len(np.unique(y_test)) == 2 and hasattr(model, "predict_proba"):
                try:
                    y_prob = model.predict_proba(X_test)[:, 1]
                    metrics["roc_auc"] = float(roc_auc_score(y_test, y_prob))
                except:
                    pass
        else:
            metrics["r2"] = float(r2_score(y_test, y_pred))
            metrics["rmse"] = float(np.sqrt(mean_squared_error(y_test, y_pred)))
            metrics["mae"] = float(mean_absolute_error(y_test, y_pred))
        
        return model, metrics
    
    async def _train_clustering(
        self,
        model_class,
        model_config: Dict,
        X: pd.DataFrame,
    ) -> tuple:
        """Train clustering model"""
        
        # Get best config if lists provided
        best_config = {}
        for k, v in model_config.items():
            if isinstance(v, list):
                best_config[k] = v[0]  # Use first value
            else:
                best_config[k] = v
        
        model = model_class(**best_config)
        labels = model.fit_predict(X)
        
        # Calculate clustering metrics
        metrics = {}
        if len(np.unique(labels)) > 1:
            metrics["silhouette_score"] = float(silhouette_score(X, labels))
            metrics["calinski_harabasz_score"] = float(calinski_harabasz_score(X, labels))
        metrics["n_clusters"] = int(len(np.unique(labels)))
        
        return model, metrics
    
    def _get_primary_metric(self, problem_type: str) -> str:
        """Get primary metric for model comparison"""
        
        return {
            "classification": "f1",
            "regression": "r2",
            "clustering": "silhouette_score",
        }.get(problem_type, "accuracy")
    
    async def _get_feature_importance(
        self,
        model,
        feature_columns: List[str],
    ) -> Optional[Dict[str, float]]:
        """Extract feature importance from model"""
        
        if model is None:
            return None
        
        importance = None
        
        if hasattr(model, "feature_importances_"):
            importance = model.feature_importances_
        elif hasattr(model, "coef_"):
            importance = np.abs(model.coef_).flatten()
        
        if importance is not None and len(importance) == len(feature_columns):
            return dict(zip(feature_columns, importance.tolist()))
        
        return None
    
    async def _save_best_model(
        self,
        model,
        workflow_id: str,
    ) -> str:
        """Save the best model"""
        
        model_dir = os.path.join(settings.MODELS_DIR, workflow_id)
        os.makedirs(model_dir, exist_ok=True)
        
        model_path = os.path.join(model_dir, "model.pkl")
        joblib.dump(model, model_path)
        
        self.logger.info(f"Saved best model: {model_path}")
        return model_path
    
    async def _save_metrics(
        self,
        all_results: List[Dict],
        best_model_name: str,
        feature_importance: Optional[Dict],
        workflow_id: str,
    ) -> str:
        """Save training metrics"""
        
        artifacts_dir = os.path.join(settings.ARTIFACTS_DIR, workflow_id)
        os.makedirs(artifacts_dir, exist_ok=True)
        
        metrics_data = {
            "best_model": best_model_name,
            "all_results": all_results,
            "feature_importance": feature_importance,
        }
        
        metrics_path = os.path.join(artifacts_dir, "metrics.json")
        with open(metrics_path, "w") as f:
            json.dump(metrics_data, f, indent=2, default=str)
        
        self.logger.info(f"Saved metrics: {metrics_path}")
        return metrics_path
