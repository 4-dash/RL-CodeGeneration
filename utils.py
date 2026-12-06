import json
import os
from trl import ModelConfig, RLOOConfig, ScriptArguments, PPOConfig
from rewards.extra_rewards import *
from rewards.sql_rewards import SQL_REWARD_FUNCTIONS

from huggingface_hub import snapshot_download

def manual_download(model_or_tokenizer_name, cache_dir):
    snapshot_download(
        repo_id=model_or_tokenizer_name,
        cache_dir=cache_dir,  # optional    # optional
        local_dir_use_symlinks=False              # if you want full copies
    )

def get_deepspeed(path="config/deepspeed.json"):
    return json.load(open(path))

def parse_json_file(path="config/hyperparams.json", params="ppo", framework_params="code_gen"):
    with open(path) as config_file:
        json_file = json.load(config_file)

    params = json_file[params]
    script_args = ScriptArguments(**params["ScriptArguments"])
    model_args = ModelConfig(**params["ModelConfig"])
    training_args = None
    if "RLOOConfig" in params :
        training_args = RLOOConfig(
            output_dir=os.path.join("savings/", model_args.model_name_or_path, script_args.dataset_name),
            logging_dir=os.path.join("savings/logs/", model_args.model_name_or_path, script_args.dataset_name),
            **params["RLOOConfig"]
            )
    elif "PPOConfig" in params :
        training_args = PPOConfig(
            output_dir=os.path.join("savings/", model_args.model_name_or_path, script_args.dataset_name),
            logging_dir=os.path.join("savings/logs/", model_args.model_name_or_path, script_args.dataset_name),
            **params["PPOConfig"]
        )

    framework_params = json_file["framework"][framework_params]
    reward_functions = []
    if framework_params["use_extra_rewards"]:
        names = framework_params["reward_functions"]
        registry = globals() | SQL_REWARD_FUNCTIONS if framework_params.get("task") == "sql" else globals()
        reward_functions = [registry[name] for name in names]
        if len(names) != len(framework_params["rewards_coef"]):
            raise ValueError("Each reward must have one coefficient")
        if framework_params.get("task") == "sql" and len(names) != len(set(names)):
            raise ValueError("Duplicate SQL reward")

    return training_args, model_args, script_args,framework_params, reward_functions
