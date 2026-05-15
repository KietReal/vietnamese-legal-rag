from sentence_transformers import (SentenceTransformer, SentenceTransformerTrainer,
                                   SentenceTransformerTrainingArguments)
from sentence_transformers.losses import TripletLoss, TripletDistanceMetric
from sentence_transformers.evaluation import TripletEvaluator
from sentence_transformers.training_args import BatchSamplers
from unsloth import is_bf16_supported
from dataset import train_dataset, valid_dataset
from dotenv import load_dotenv
import os

load_dotenv()

if __name__ == '__main__':
    embed_model_id = 'dangvantuan/vietnamese-document-embedding'

    embed_model = SentenceTransformer(embed_model_id, trust_remote_code=True,
                                      device='cuda')

    loss_function = TripletLoss(embed_model,
                                distance_metric=TripletDistanceMetric.EUCLIDEAN,
                                triplet_margin = 0.7)

    args = SentenceTransformerTrainingArguments(
        learning_rate = 2e-5,
        lr_scheduler_type = 'linear',

        num_train_epochs= 3,
        warmup_ratio = 0.1,

        per_device_train_batch_size = 32,
        gradient_accumulation_steps = 1,
        per_device_eval_batch_size = 32,
        eval_accumulation_steps = 1,

        optim='adamw_8bit',

        bf16 = is_bf16_supported(),
        fp16 = not is_bf16_supported(),

        eval_strategy = 'steps',
        eval_steps = 500,

        save_strategy = 'steps',
        save_steps = 500,

        load_best_model_at_end = True,
        save_total_limit = 1,

        metric_for_best_model='cosine_accuracy',
        greater_is_better= True,

        push_to_hub = True,
        hub_token = os.getenv('TOKEN_EMBED'),
        hub_model_id= f'{embed_model_id}_FT_vie',

        batch_sampler= BatchSamplers.NO_DUPLICATES
    )

    evaluator = TripletEvaluator(
        anchors = valid_dataset['anchor'],
        positives = valid_dataset['positive'],
        negatives = valid_dataset['negative'],
        show_progress_bar= True
    )
    evaluator(embed_model)

    trainer = SentenceTransformerTrainer(
        model = embed_model,
        args = args,
        train_dataset = train_dataset,
        eval_dataset=valid_dataset,
        loss = loss_function,
        evaluator= evaluator
    )

    print("Starting training...")
    trainer.train()

    trainer.push_to_hub()