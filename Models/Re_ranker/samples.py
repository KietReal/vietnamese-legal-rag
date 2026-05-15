from BigProject.Models.Embedding.dataset import valid_dataset
from sentence_transformers.util import mine_hard_negatives
from BigProject.Models.Embedding.embedding_model import embed_model

hard_eval_dataset = mine_hard_negatives(
    dataset= valid_dataset,
    model=embed_model,
    anchor_column_name= 'anchor',
    positive_column_name= 'positive',
    margin= 0.3,
    num_negatives= 10,
    output_format= 'n-tuple',
    use_faiss= True,
    sampling_strategy= 'top',
)

samples = [
    {
        'query': sample['anchor'],
        'positive': [sample['positive']],
        'negative': [sample[negative] for negative in sample if 'negative' in negative]
    }
    for sample in hard_eval_dataset
]
