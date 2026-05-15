from pydantic import BaseModel, Field
from typing import Literal

class Request(BaseModel):
    query: str
    WebMode: Literal['Google', 'DuckDuckGo', 'Tavily'] = Field(default='Google')
    LLMMode: Literal['Gemini', 'llama-3.3-70b', 'llama3.1-8b', 'qwen-3-32b'] = Field(default='Gemini')