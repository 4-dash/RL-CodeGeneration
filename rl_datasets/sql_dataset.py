"""RBAC training data using the same prompt as RBAC evaluation."""

import json
import os
from pathlib import Path
import random

from eval.rbac import build_messages, iter_dataset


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
        self.model_input_size = 512
        self.target_feature_name = "output"

        def prepare(row):
            permission = row["metadata"]["permission"]
            if permission not in ("allowed", "denied"):
                raise ValueError(f"Unknown permission label: {permission}")
            ids = self.tokenizer.apply_chat_template(
                build_messages(row), tokenize=True, add_generation_prompt=True,
            )
            if len(ids) > self.model_input_size:
                return None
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
            data_path = resolve_training_data(cache_dir)
            rows = list(iter_dataset(data_path))
            if not rows:
                raise ValueError("RBAC training data is empty")
            sample_size = int(os.environ.get("RBAC_SAMPLE_SIZE", "5000"))
            seed = int(os.environ.get("RBAC_SAMPLE_SEED", "42"))
            if sample_size <= 0:
                raise ValueError("RBAC_SAMPLE_SIZE must be positive")
            if len(rows) > sample_size:
                random.Random(seed).shuffle(rows)
            prepared_rows = []
            for row in rows:
                prepared = prepare(row)
                if prepared is None:
                    continue
                prepared_rows.append(prepared)
                if len(prepared_rows) == sample_size:
                    break
            if not prepared_rows:
                raise ValueError(f"No RBAC training prompts fit the {self.model_input_size}-token input limit")
            # Metadata is serialized before Arrow can add keys to policy dictionaries.
            dataset = Dataset.from_list(prepared_rows)
        self.tokenized_dataset = DatasetDict(train=dataset)

    def preprocess_dataset(self):
        return self.tokenized_dataset
