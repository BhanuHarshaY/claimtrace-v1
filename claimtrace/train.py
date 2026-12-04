"""Part 3 training: fine-tune MiniLM on (first claim item, own "title. abstract") pairs."""
import json
import time

from datasets import Dataset
from sentence_transformers import SentenceTransformerTrainer, SentenceTransformerTrainingArguments
from sentence_transformers.losses import MultipleNegativesRankingLoss
from sentence_transformers.training_args import BatchSamplers

from claimtrace import config
from claimtrace.index import Index, abstract_text, load_model


def training_pairs(index: Index, train_docs: list[str]) -> Dataset:
    """Train-split patents only, so no test patent's text is seen in training."""
    patents = [index.patents[index.by_doc[doc]] for doc in train_docs]
    usable = [p for p in patents if p.claims and p.abstract]
    return Dataset.from_dict({"anchor": [p.claims[0].text for p in usable],
                              "positive": [abstract_text(p) for p in usable]})


def train(corpus: str, index: Index, train_docs: list[str]) -> None:
    pairs = training_pairs(index, train_docs)
    model_dir = config.ft_model_dir(corpus)
    model = load_model(config.MODEL_ID, config.MODEL_REVISION)
    model.max_seq_length = config.MAX_SEQ_LENGTH
    args = SentenceTransformerTrainingArguments(
        output_dir=str(model_dir.parent / "_trainer"),
        per_device_train_batch_size=config.TRAIN_BATCH_SIZE,
        learning_rate=config.TRAIN_LR,
        num_train_epochs=config.TRAIN_EPOCHS,
        warmup_ratio=config.TRAIN_WARMUP_RATIO,
        seed=config.SEED,
        data_seed=config.SEED,
        # In-batch negatives: a duplicate text in a batch would be a false negative.
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
    )
    trainer = SentenceTransformerTrainer(model=model, args=args, train_dataset=pairs,
                                         loss=MultipleNegativesRankingLoss(model))
    print(f"training on {len(pairs)} pairs, device {model.device}")
    start = time.perf_counter()
    trainer.train()
    seconds = time.perf_counter() - start
    model.save(str(model_dir))
    losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    log = {"pairs": len(pairs), "steps": trainer.state.global_step,
           "start_loss": round(losses[0], 4), "end_loss": round(losses[-1], 4),
           "seconds": round(seconds, 1), "device": str(model.device),
           "settings": {"base_model": config.MODEL_ID, "base_revision": config.MODEL_REVISION, "batch_size": config.TRAIN_BATCH_SIZE,
                        "lr": config.TRAIN_LR, "epochs": config.TRAIN_EPOCHS,
                        "warmup_ratio": config.TRAIN_WARMUP_RATIO,
                        "max_seq_length": config.MAX_SEQ_LENGTH, "seed": config.SEED}}
    out_dir = config.results_dir(corpus)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train_log.json").write_text(json.dumps(log, indent=2))
    print(f"trained: {log}")
