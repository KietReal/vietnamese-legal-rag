from pydantic import BaseModel, Field
from typing import Literal, Optional

class InputState(BaseModel):
    user_input: str
    WebMode: Literal['Google', 'DuckDuckGo', 'Tavily'] = Field(default='Google')
    LLMMode: Literal['Gemini', 'llama-3.3-70b', 'llama3.1-8b', 'qwen-3-32b'] = Field(default='Gemini')

class ragState(InputState):
    user_output: Optional[str] = Field(default=None)
    query_vector: Optional[list] = Field(default=None)
    datas: Optional[list[dict]] = Field(default=None)
    input4LLM: Optional[str] = Field(default=None)