"""
Model Deployment Agent
Handles model deployment preparation
"""

import os
import time
import json
from typing import Optional, Dict, Any

import joblib
from loguru import logger

from app.agents.base_agent import BaseAgent, AgentContext
from app.config import settings


class ModelDeploymentAgent(BaseAgent):
    """Agent for model deployment"""
    
    def __init__(self, llm_client):
        super().__init__(llm_client, "model_deployment")
    
    async def execute(
        self,
        context: AgentContext,
        user_prompt: Optional[str] = None,
        user_requirements: Optional[Dict[str, Any]] = None,
    ) -> AgentContext:
        """Execute model deployment preparation"""
        
        self.log_start()
        start_time = time.time()
        
        try:
            # Verify model exists
            if not context.model_path or not os.path.exists(context.model_path):
                raise ValueError("No trained model found for deployment")
            
            # Create deployment package
            deployment_dir = os.path.join(settings.ARTIFACTS_DIR, context.workflow_id, "deployment")
            os.makedirs(deployment_dir, exist_ok=True)
            
            # Copy model
            model = joblib.load(context.model_path)
            deployment_model_path = os.path.join(deployment_dir, "model.pkl")
            joblib.dump(model, deployment_model_path)
            
            # Copy feature registry
            registry_path = os.path.join(
                settings.ARTIFACTS_DIR, context.workflow_id, "feature_registry.json"
            )
            with open(registry_path, "r") as f:
                feature_registry = json.load(f)
            
            deployment_registry_path = os.path.join(deployment_dir, "feature_registry.json")
            with open(deployment_registry_path, "w") as f:
                json.dump(feature_registry, f, indent=2)
            
            # Generate inference script
            inference_script = await self._generate_inference_script(
                feature_columns=feature_registry.get("feature_columns", []),
                target_column=feature_registry.get("target_column"),
            )
            
            script_path = os.path.join(deployment_dir, "inference.py")
            with open(script_path, "w") as f:
                f.write(inference_script)
            
            # Generate Dockerfile
            dockerfile = await self._generate_dockerfile()
            dockerfile_path = os.path.join(deployment_dir, "Dockerfile")
            with open(dockerfile_path, "w") as f:
                f.write(dockerfile)
            
            # Generate requirements for deployment
            requirements = await self._generate_requirements()
            requirements_path = os.path.join(deployment_dir, "requirements.txt")
            with open(requirements_path, "w") as f:
                f.write(requirements)
            
            # Generate deployment manifest
            manifest = {
                "workflow_id": context.workflow_id,
                "model_type": context.problem_type,
                "feature_columns": feature_registry.get("feature_columns", []),
                "target_column": feature_registry.get("target_column"),
                "files": [
                    "model.pkl",
                    "feature_registry.json",
                    "inference.py",
                    "Dockerfile",
                    "requirements.txt",
                ],
            }
            
            manifest_path = os.path.join(deployment_dir, "manifest.json")
            with open(manifest_path, "w") as f:
                json.dump(manifest, f, indent=2)
            
            # Set output
            output = {
                "deployment_dir": deployment_dir,
                "manifest": manifest,
                "ready_for_deployment": True,
                "instructions": [
                    f"Build Docker image: docker build -t ml-model-{context.workflow_id} {deployment_dir}",
                    f"Run container: docker run -p 8080:8080 ml-model-{context.workflow_id}",
                    "Access API at: http://localhost:8080/predict",
                ],
            }
            
            self.set_output(context, output)
            
            self.set_metrics(context, {
                "deployment_ready": True,
                "files_generated": len(manifest["files"]),
                "execution_time_seconds": time.time() - start_time,
            })
            
            self.add_artifact(context, deployment_dir)
            
            self.log_complete(time.time() - start_time)
            return context
            
        except Exception as e:
            self.log_error(e)
            raise
    
    async def _generate_inference_script(
        self,
        feature_columns: list,
        target_column: str,
    ) -> str:
        """Generate inference API script"""
        
        return f'''"""
Model Inference API
Auto-generated for deployment
"""

import os
import json
from typing import List, Dict, Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(title="ML Model API", version="1.0.0")

# Load model and registry
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.pkl")
REGISTRY_PATH = os.path.join(os.path.dirname(__file__), "feature_registry.json")

model = joblib.load(MODEL_PATH)
with open(REGISTRY_PATH, "r") as f:
    registry = json.load(f)

FEATURE_COLUMNS = {feature_columns}
TARGET_COLUMN = "{target_column}"


class PredictionRequest(BaseModel):
    data: List[Dict[str, Any]]


class PredictionResponse(BaseModel):
    predictions: List[Any]
    target_column: str


@app.get("/health")
async def health():
    return {{"status": "healthy"}}


@app.get("/info")
async def info():
    return {{
        "feature_columns": FEATURE_COLUMNS,
        "target_column": TARGET_COLUMN,
    }}


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    try:
        df = pd.DataFrame(request.data)
        
        # Ensure required columns
        missing_cols = set(FEATURE_COLUMNS) - set(df.columns)
        if missing_cols:
            raise HTTPException(
                status_code=400,
                detail=f"Missing columns: {{missing_cols}}"
            )
        
        # Select features in correct order
        X = df[FEATURE_COLUMNS]
        
        # Predict
        predictions = model.predict(X).tolist()
        
        return PredictionResponse(
            predictions=predictions,
            target_column=TARGET_COLUMN,
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)
'''
    
    async def _generate_dockerfile(self) -> str:
        """Generate Dockerfile for deployment"""
        
        return '''FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8080

CMD ["python", "inference.py"]
'''
    
    async def _generate_requirements(self) -> str:
        """Generate requirements for deployment"""
        
        return '''fastapi==0.109.0
uvicorn[standard]==0.27.0
pandas==2.1.4
scikit-learn==1.4.0
joblib==1.3.2
pydantic==2.5.3
'''
