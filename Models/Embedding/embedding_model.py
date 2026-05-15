from sentence_transformers import SentenceTransformer

embed_model_id = 'dangvantuan/vietnamese-document-embedding'

embed_model = SentenceTransformer(embed_model_id, trust_remote_code=True,
                                  device='cpu')