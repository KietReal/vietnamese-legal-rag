from BigProject.DATA.HF_source import HF_dataset
from BigProject.LangChain.components import splitter
from BigProject.Models.Embedding.embedding_model import embed_model
from BigProject.Models.LLM.CEREBRAS.Cerebras import cerebras_client
from BigProject.Models.LLM.CEREBRAS.CerebrasPrompt import reverse_hyde_prompt
from BigProject.DB_Qdrant.QdrantDB import Qdrant

qdrant = Qdrant()

for row in HF_dataset['markdown']:
    documents = splitter.create_documents([row], metadatas=[{"source": "HF_source"}])
    for document in documents:

        content = document.page_content
        metadata = document.metadata['source']

        response = cerebras_client.chat.completions.create(
            messages= [
                {
                    "role": "system",
                    "content": reverse_hyde_prompt
                },
                {
                    "role": "user",
                    "content": content
                }
            ],
            model= 'Llama-3.3-70B',
            n= 1,
            presence_penalty= 1,
            temperature= 0.5,
            top_p= 0.9,
            stream= False,
        )

        hypo_question = response.choices[0].message.content.strip()

        vector = embed_model.encode(hypo_question).tolist()

        qdrant.add_data(vector = vector,
                        original_text= content,
                        source = metadata)


