import numpy as np
import openai
from openai import OpenAI

class LLMModel:
    def __init__(self, model_name: str = "gpt-4o-mini", temperature: float = 0.7, api_key: str = "", base_url: str = ""):
        """
        初始化大语言模型
        
        Args:
            model_name: 具体的模型名称
            temperature: 采样温度
            api_key: API Key
            base_url: Base URL
        """
        self.model_name = model_name
        self.temperature = temperature
        self.api_key = api_key
        self.base_url = base_url
        
        # 统一使用 OpenAI 客户端
        self.client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url if self.base_url else None
        )

    def generate(self, prompt: str) -> str:
        """
        获取模型响应
        
        Args:
            prompt: 输入的提示文本
            
        Returns:
            str: 模型生成的响应文本
        """
        messages = [
            {
                "role": "system",
                "content": "你是一名专业的高中数学老师，根据要求，完成命题相关的任务"
            },
            {
                "role": "user",
                "content": prompt
            }
        ]
            
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=self.temperature
        )
        
        return response.choices[0].message.content
