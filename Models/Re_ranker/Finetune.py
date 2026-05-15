from sentence_transformers import (CrossEncoder, CrossEncoderTrainer,
                                   CrossEncoderTrainingArguments)
from sentence_transformers.cross_encoder.evaluation import CrossEncoderRerankingEvaluator
from sentence_transformers.cross_encoder.losses import MultipleNegativesRankingLoss
from sentence_transformers.training_args import BatchSamplers
from unsloth import is_bf16_supported
from BigProject.Models.Embedding.dataset import train_dataset, valid_dataset
from samples import samples
from dotenv import load_dotenv
import os

load_dotenv()

if __name__ == '__main__':
    re_rank_id = 'KhoaUIT/Halong-CrossEncoder-UIT-R2GQA'

    re_ranker = CrossEncoder(re_rank_id, trust_remote_code=True)

    args = CrossEncoderTrainingArguments(
        learning_rate = 2e-5,
        lr_scheduler_type= 'linear',

        warmup_ratio= 0.1,
        num_train_epochs= 3,

        per_device_train_batch_size= 32,
        gradient_accumulation_steps= 1,
        per_device_eval_batch_size= 32,
        eval_accumulation_steps= 1,

        optim = 'adamw_8bit',

        eval_steps = 500,
        eval_strategy = 'steps',

        save_strategy = 'steps',
        save_steps = 500,

        load_best_model_at_end= True,
        metric_for_best_model= 'mrr@10',
        greater_is_better= True,
        save_total_limit=1,

        bf16= is_bf16_supported(),
        fp16= not is_bf16_supported(),

        disable_tqdm= False,

        push_to_hub= True,
        hub_model_id= 'KietRiu/vietnamese_document_reranker_FT_QQP',
        hub_token= os.getenv('TOKEN_RERANKER'),

        batch_sampler=BatchSamplers.NO_DUPLICATES,
    )

    loss_function = MultipleNegativesRankingLoss(
        model= re_ranker,
        num_negatives= 10,
    )

    re_ranker_evaluator = CrossEncoderRerankingEvaluator(
        samples= samples,
        show_progress_bar= True,
        always_rerank_positives= True,
        at_k=10
    )

    re_ranker_evaluator(re_ranker)

    trainer = CrossEncoderTrainer(
        model = re_ranker,
        args = args,
        train_dataset = train_dataset,
        eval_dataset = valid_dataset,
        evaluator= re_ranker_evaluator,
        loss= loss_function
    )

    trainer.train()