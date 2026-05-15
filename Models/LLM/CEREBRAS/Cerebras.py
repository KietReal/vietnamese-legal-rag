from dotenv import load_dotenv
from cerebras.cloud.sdk import Cerebras
import os
load_dotenv()

cerebras_client = Cerebras(
    api_key = os.getenv('CEREBRAS_API_KEY')
)

