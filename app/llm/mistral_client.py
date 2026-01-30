"""
Mistral AI LLM Client
Handles all LLM interactions for agents
"""

import json
from typing import Dict, Any, List, Optional

from mistralai.client import MistralClient as MistralSDK
from mistralai.models.chat_completion import ChatMessage
from loguru import logger

from app.config import settings


class MistralClient:
    """Client for Mistral AI LLM interactions"""
    
    def __init__(self):
        self.client = MistralSDK(api_key=settings.MISTRAL_API_KEY)
        self.model = settings.MISTRAL_MODEL
        self.temperature = settings.MISTRAL_TEMPERATURE
        self.max_tokens = settings.MISTRAL_MAX_TOKENS
    
    async def chat(
        self,
        messages: List[Dict[str, str]],
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        """Send a chat message and get response"""
        
        try:
            chat_messages = []
            
            # Add system prompt if provided
            if system_prompt:
                chat_messages.append(
                    ChatMessage(role="system", content=system_prompt)
                )
            
            # Add conversation messages
            for msg in messages:
                chat_messages.append(
                    ChatMessage(role=msg["role"], content=msg["content"])
                )
            
            # Make API call
            response = self.client.chat(
                model=self.model,
                messages=chat_messages,
                temperature=temperature or self.temperature,
                max_tokens=max_tokens or self.max_tokens,
            )
            
            content = response.choices[0].message.content
            logger.debug(f"LLM Response: {content[:200]}...")
            
            return content
            
        except Exception as e:
            logger.error(f"Error calling Mistral AI: {e}")
            raise
    
    async def analyze_data_for_eda(
        self,
        data_summary: Dict[str, Any],
        user_prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Analyze data summary and provide EDA recommendations"""
        
        system_prompt = """You are an expert data analyst. Analyze the provided data summary 
        and provide insights about:
        1. Data quality issues
        2. Potential outliers
        3. Feature correlations
        4. Recommended visualizations
        5. Data cleaning suggestions
        
        Return your analysis as a JSON object with these keys:
        - quality_issues: list of issues found
        - outlier_columns: list of columns with potential outliers
        - correlation_insights: list of correlation findings
        - visualization_recommendations: list of recommended plots
        - cleaning_suggestions: list of data cleaning recommendations
        """
        
        user_message = f"Data Summary:\n{json.dumps(data_summary, indent=2)}"
        if user_prompt:
            user_message += f"\n\nUser Requirements:\n{user_prompt}"
        
        response = await self.chat(
            messages=[{"role": "user", "content": user_message}],
            system_prompt=system_prompt,
        )
        
        # Parse JSON response
        try:
            # Extract JSON from response
            if "```json" in response:
                json_str = response.split("```json")[1].split("```")[0]
            elif "```" in response:
                json_str = response.split("```")[1].split("```")[0]
            else:
                json_str = response
            
            return json.loads(json_str)
        except json.JSONDecodeError:
            logger.warning("Failed to parse LLM response as JSON")
            return {"raw_response": response}
    
    async def recommend_feature_engineering(
        self,
        column_info: List[Dict[str, Any]],
        target_column: Optional[str] = None,
        user_prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Get feature engineering recommendations"""
        
        system_prompt = """You are an expert ML engineer. Based on the column information,
        recommend feature engineering steps:
        1. Which columns should be dropped
        2. How to handle categorical columns (encoding method)
        3. How to handle numeric columns (scaling method)
        4. Any new features to derive
        5. How to handle missing values
        
        Return as JSON with keys:
        - columns_to_drop: list of column names to drop
        - categorical_encoding: dict mapping column to encoding method
        - numeric_scaling: dict mapping column to scaling method
        - derived_features: list of {name, formula, description}
        - missing_value_strategy: dict mapping column to strategy
        """
        
        user_message = f"Column Information:\n{json.dumps(column_info, indent=2)}"
        if target_column:
            user_message += f"\n\nTarget Column: {target_column}"
        if user_prompt:
            user_message += f"\n\nUser Requirements:\n{user_prompt}"
        
        response = await self.chat(
            messages=[{"role": "user", "content": user_message}],
            system_prompt=system_prompt,
        )
        
        try:
            if "```json" in response:
                json_str = response.split("```json")[1].split("```")[0]
            elif "```" in response:
                json_str = response.split("```")[1].split("```")[0]
            else:
                json_str = response
            
            return json.loads(json_str)
        except json.JSONDecodeError:
            return {"raw_response": response}
    
    async def recommend_model_selection(
        self,
        data_info: Dict[str, Any],
        problem_type: str,
        user_prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Get model selection recommendations"""
        
        system_prompt = f"""You are an expert ML engineer. Based on the data information
        and problem type ({problem_type}), recommend:
        1. Best candidate models to try
        2. Hyperparameter ranges for each model
        3. Evaluation metrics to use
        4. Cross-validation strategy
        
        Return as JSON with keys:
        - recommended_models: list of model names
        - model_configs: dict mapping model name to hyperparameter configs
        - evaluation_metrics: list of metric names
        - cv_strategy: cross-validation configuration
        """
        
        user_message = f"Data Information:\n{json.dumps(data_info, indent=2)}"
        if user_prompt:
            user_message += f"\n\nUser Requirements:\n{user_prompt}"
        
        response = await self.chat(
            messages=[{"role": "user", "content": user_message}],
            system_prompt=system_prompt,
        )
        
        try:
            if "```json" in response:
                json_str = response.split("```json")[1].split("```")[0]
            elif "```" in response:
                json_str = response.split("```")[1].split("```")[0]
            else:
                json_str = response
            
            return json.loads(json_str)
        except json.JSONDecodeError:
            return {"raw_response": response}
    
    async def explain_model_results(
        self,
        model_name: str,
        metrics: Dict[str, float],
        feature_importance: Optional[Dict[str, float]] = None,
    ) -> str:
        """Generate human-readable model explanation"""
        
        system_prompt = """You are an expert ML engineer explaining model results 
        to a business stakeholder. Provide a clear, non-technical explanation of:
        1. What the metrics mean
        2. How well the model performs
        3. Which features are most important (if provided)
        4. Potential areas for improvement
        """
        
        user_message = f"""
        Model: {model_name}
        Metrics: {json.dumps(metrics, indent=2)}
        """
        
        if feature_importance:
            user_message += f"\nFeature Importance: {json.dumps(feature_importance, indent=2)}"
        
        return await self.chat(
            messages=[{"role": "user", "content": user_message}],
            system_prompt=system_prompt,
        )
    
    async def generate_labeling_rules(
        self,
        column_info: List[Dict[str, Any]],
        target_description: Optional[str] = None,
        user_prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Generate labeling rules based on data"""
        
        system_prompt = """You are an expert in data labeling. Based on the column information,
        suggest labeling rules or strategies:
        1. Rule-based labeling conditions
        2. Active learning sampling strategy
        3. Quality validation criteria
        
        Return as JSON with keys:
        - labeling_rules: list of {condition, label, description}
        - sampling_strategy: description of sampling approach
        - quality_criteria: list of quality checks
        """
        
        user_message = f"Column Information:\n{json.dumps(column_info, indent=2)}"
        if target_description:
            user_message += f"\n\nTarget Description: {target_description}"
        if user_prompt:
            user_message += f"\n\nUser Requirements:\n{user_prompt}"
        
        response = await self.chat(
            messages=[{"role": "user", "content": user_message}],
            system_prompt=system_prompt,
        )
        
        try:
            if "```json" in response:
                json_str = response.split("```json")[1].split("```")[0]
            elif "```" in response:
                json_str = response.split("```")[1].split("```")[0]
            else:
                json_str = response
            
            return json.loads(json_str)
        except json.JSONDecodeError:
            return {"raw_response": response}
