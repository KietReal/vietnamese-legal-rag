from dotenv import load_dotenv
import os

load_dotenv()

params = {
  "engine": "google",
  "q": "",
  "location": "Ho Chi Minh City,Ho Chi Minh City,Vietnam",
  "google_domain": "google.com.vn",
  "hl": "vi",
  "gl": "vn",
  "num": 3,
  "api_key": os.getenv('GOOGLE_API')
}

