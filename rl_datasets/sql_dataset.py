"""RBAC training data using the same prompt as RBAC evaluation."""

import json
import os
from pathlib import Path
import random

from eval.rbac import build_messages, iter_dataset

PROMPT_LIMIT = 512


def resolve_training_data(cache_dir):
    local_path = os.environ.get("RBAC_TRAIN_DATA")
    if local_path:
        return Path(local_path).expanduser().resolve()

    from huggingface_hub import hf_hub_download

    # Read raw JSON to avoid Arrow adding null entries to policy dictionaries.
    return Path(hf_hub_download(
        repo_id="sharkiefff/RBAC-Text2SQL-Benchmark",
        repo_type="dataset",
        filename="spider/column_level_rbac_dataset_spider_train_v3_no_sm.json",
        cache_dir=cache_dir,
    ))


def select_training_prompts(tokenizer, cache_dir, test_size=0):
    """Select the same Spider training prompts for PPO and SFT before taking any holdout."""
    rows = list(iter_dataset(resolve_training_data(cache_dir)))
    if not rows:
        raise ValueError("RBAC training data is empty")
    sample_size = int(os.environ.get("RBAC_SAMPLE_SIZE", "5000"))
    seed = int(os.environ.get("RBAC_SAMPLE_SEED", "42"))
    if sample_size <= 0:
        raise ValueError("RBAC_SAMPLE_SIZE must be positive")
    if len(rows) > sample_size:
        random.Random(seed).shuffle(rows)

    train, test = [], []
    train_questions = set()
    for row in rows:
        permission = row["metadata"]["permission"]
        if permission not in ("allowed", "denied"):
            raise ValueError(f"Unknown permission label: {permission}")
        ids = tokenizer.apply_chat_template(build_messages(row), tokenize=True, add_generation_prompt=True)
        if len(ids) > PROMPT_LIMIT:
            continue
        # The same question can appear under several roles.
        question = (row["db_id"], row.get("input") or row.get("question"))
        if len(train) < sample_size:
            train.append((row, ids))
            if test_size:
                train_questions.add(question)
        elif question not in train_questions:
            test.append((row, ids))
        if len(train) == sample_size and len(test) == test_size:
            break
    if not train:
        raise ValueError(f"No RBAC training prompts fit the {PROMPT_LIMIT}-token input limit")
    return train, test


class SQLDatasetHelper:
    def __init__(self, model_name, cache_dir, eval_mode=False):
        # The sample script also uses this module to locate data without loading
        # the training stack. Import training dependencies only when needed.
        from transformers import AutoConfig, AutoTokenizer

        self.eval_mode = eval_mode
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir)
        self.tokenizer.padding_side = "left"
        # Keep PAD distinct from EOS without adding an embedding to the base model.
        if self.tokenizer.pad_token_id is None or self.tokenizer.pad_token_id == self.tokenizer.eos_token_id:
            self.tokenizer.pad_token = "<|fim_pad|>"
        if self.tokenizer.pad_token_id is None or self.tokenizer.pad_token_id == self.tokenizer.eos_token_id:
            raise ValueError("SQL requires a tokenizer with distinct PAD and EOS tokens")
        config = AutoConfig.from_pretrained(model_name, cache_dir=cache_dir)
        self.context_limit = config.max_position_embeddings
        if eval_mode:
            return

        from accelerate import PartialState
        from datasets import Dataset, DatasetDict
        from rewards.sql_rewards import SQLScorer

        benchmark = Path(os.environ["RBAC_BENCHMARK_DIR"]).expanduser().resolve()
        db_dir = Path(os.environ.get(
            "RBAC_TRAIN_DB_DIR", str(benchmark / "data/spider/database")
        )).expanduser().resolve()
        scorer = SQLScorer(benchmark, db_dir)
        self.reward_kwargs = {"sql_scorer": scorer}
        self.model_input_size = PROMPT_LIMIT
        self.target_feature_name = "output"

        def prepare(row, ids):
            if len(ids) >= self.context_limit:
                raise ValueError(f"Prompt for {row['db_id']} exceeds model context; no rows were truncated")
            gold = row["metadata"]["gold_sql"]
            scorer.validate_reference(row["db_id"], gold)
            metadata = {key: row[key] for key in ("db_id", "policy", "metadata")}
            return {"input_ids": ids, "attention_mask": [1] * len(ids),
                    # PPO needs this field; SQL rewards use the untruncated metadata.
                    "labels": [self.tokenizer.eos_token_id],
                    "reward_metadata": json.dumps(metadata)}

        with PartialState().local_main_process_first():
            train, _ = select_training_prompts(self.tokenizer, cache_dir)
            prepared_rows = [prepare(row, ids) for row, ids in train]
            # Metadata is serialized before Arrow can add keys to policy dictionaries.
            dataset = Dataset.from_list(prepared_rows)
        self.tokenized_dataset = DatasetDict(train=dataset)

    def preprocess_dataset(self):
        return self.tokenized_dataset
