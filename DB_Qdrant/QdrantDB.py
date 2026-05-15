from qdrant_client import QdrantClient, models
from dotenv import load_dotenv
import os
import uuid

load_dotenv()

class Qdrant:
    def __init__(self):
        self.client = QdrantClient(
            url = os.getenv('QDRANT_ENDPOINT'),
            api_key = os.getenv('QDRANT_API_KEY')
        )

        if not self.client.collection_exists(collection_name='MY_DATA'):
            self.client.create_collection(
                collection_name='MY_DATA',
                vectors_config=models.VectorParams(
                    size=768,
                    distance=models.Distance.COSINE
                )
            )

    def retrieve(self, query_vector):
        results = self.client.query_points(
            collection_name='MY_DATA',
            query=query_vector,
            limit=20,
            with_payload=True,
            with_vectors=False,
        )

        return results.points #list


    def add_data(self, vector, original_text, source):

        point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, original_text))

        self.client.upsert(
            collection_name='MY_DATA',
            points=[
                models.PointStruct(
                    id=point_id,
                    vector=vector,
                    payload={
                        'original_text': original_text,
                        'source': source
                    }
                )
            ]
        )