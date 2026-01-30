"""
Storage Service
Handles file uploads, artifacts, and data storage
"""

import os
import uuid
import shutil
from typing import Optional
from datetime import datetime

import aiofiles
from fastapi import UploadFile
from loguru import logger

from app.config import settings


class StorageService:
    """Service for managing file storage"""
    
    def __init__(self):
        # Ensure directories exist
        for directory in [
            settings.UPLOAD_DIR,
            settings.PROCESSED_DIR,
            settings.MODELS_DIR,
            settings.ARTIFACTS_DIR,
        ]:
            os.makedirs(directory, exist_ok=True)
    
    async def save_uploaded_file(
        self,
        file: UploadFile,
        dataset_id: str,
    ) -> str:
        """Save an uploaded file and return the path"""
        
        # Create dataset directory
        dataset_dir = os.path.join(settings.UPLOAD_DIR, dataset_id)
        os.makedirs(dataset_dir, exist_ok=True)
        
        # Generate safe filename
        file_ext = os.path.splitext(file.filename)[1]
        safe_filename = f"dataset{file_ext}"
        file_path = os.path.join(dataset_dir, safe_filename)
        
        # Save file asynchronously
        async with aiofiles.open(file_path, "wb") as out_file:
            content = await file.read()
            await out_file.write(content)
        
        logger.info(f"Saved file: {file_path}")
        return file_path
    
    async def save_processed_data(
        self,
        workflow_id: str,
        stage: str,
        data_content: bytes,
        filename: str,
    ) -> str:
        """Save processed data at different pipeline stages"""
        
        # Create workflow directory
        workflow_dir = os.path.join(settings.PROCESSED_DIR, workflow_id)
        os.makedirs(workflow_dir, exist_ok=True)
        
        # Save file
        file_path = os.path.join(workflow_dir, f"{stage}_{filename}")
        
        async with aiofiles.open(file_path, "wb") as out_file:
            await out_file.write(data_content)
        
        logger.info(f"Saved processed data: {file_path}")
        return file_path
    
    async def save_model(
        self,
        workflow_id: str,
        model_content: bytes,
        model_name: str = "model.pkl",
    ) -> str:
        """Save a trained model"""
        
        # Create models directory
        model_dir = os.path.join(settings.MODELS_DIR, workflow_id)
        os.makedirs(model_dir, exist_ok=True)
        
        # Save model
        file_path = os.path.join(model_dir, model_name)
        
        async with aiofiles.open(file_path, "wb") as out_file:
            await out_file.write(model_content)
        
        logger.info(f"Saved model: {file_path}")
        return file_path
    
    async def save_artifact(
        self,
        workflow_id: str,
        artifact_type: str,
        content: bytes,
        filename: str,
    ) -> str:
        """Save a workflow artifact"""
        
        # Create artifacts directory
        artifacts_dir = os.path.join(settings.ARTIFACTS_DIR, workflow_id)
        os.makedirs(artifacts_dir, exist_ok=True)
        
        # Save artifact
        file_path = os.path.join(artifacts_dir, f"{artifact_type}_{filename}")
        
        async with aiofiles.open(file_path, "wb") as out_file:
            await out_file.write(content)
        
        logger.info(f"Saved artifact: {file_path}")
        return file_path
    
    async def get_artifact_path(
        self,
        workflow_id: str,
        artifact_type: str,
    ) -> Optional[str]:
        """Get the path of an artifact by type"""
        
        artifact_paths = {
            "model": os.path.join(settings.MODELS_DIR, workflow_id, "model.pkl"),
            "metrics": os.path.join(settings.ARTIFACTS_DIR, workflow_id, "metrics.json"),
            "report": os.path.join(settings.ARTIFACTS_DIR, workflow_id, "report.html"),
            "processed_data": os.path.join(settings.PROCESSED_DIR, workflow_id, "processed_data.csv"),
            "predictions": os.path.join(settings.ARTIFACTS_DIR, workflow_id, "predictions.csv"),
            "feature_registry": os.path.join(settings.ARTIFACTS_DIR, workflow_id, "feature_registry.json"),
        }
        
        return artifact_paths.get(artifact_type)
    
    async def get_dataset_path(self, dataset_id: str) -> Optional[str]:
        """Get the path of an uploaded dataset"""
        
        dataset_dir = os.path.join(settings.UPLOAD_DIR, dataset_id)
        
        if not os.path.exists(dataset_dir):
            return None
        
        # Find the dataset file
        for filename in os.listdir(dataset_dir):
            if filename.startswith("dataset"):
                return os.path.join(dataset_dir, filename)
        
        return None
    
    async def cleanup_workflow(self, workflow_id: str):
        """Remove all files associated with a workflow"""
        
        directories = [
            os.path.join(settings.PROCESSED_DIR, workflow_id),
            os.path.join(settings.MODELS_DIR, workflow_id),
            os.path.join(settings.ARTIFACTS_DIR, workflow_id),
        ]
        
        for directory in directories:
            if os.path.exists(directory):
                shutil.rmtree(directory)
                logger.info(f"Cleaned up directory: {directory}")
