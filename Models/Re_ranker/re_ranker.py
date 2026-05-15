from sentence_transformers import CrossEncoder

re_rank_id = 'KhoaUIT/Halong-CrossEncoder-UIT-R2GQA'

re_ranker = CrossEncoder(re_rank_id, trust_remote_code=True, device='cpu')