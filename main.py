import argparse
import os
from pathlib import Path

# Cache location for HuggingFace models/datasets.
# if set, otherwise fall back to the standard HuggingFace default (~/.cache/huggingface).
HF_HOME = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))


def checkpoint_policy(output_dir, checkpoint):
    """Prefer the configured training directory, including nested SFT checkpoints."""
    policy = Path(checkpoint).expanduser() / "policy"
    configured = Path(output_dir) / policy
    if configured.is_dir() or not policy.is_dir():
        return str(configured)
    return str(policy)


if __name__ == '__main__':
    os.environ["TRANSFORMERS_CACHE"] = HF_HOME
    os.environ['HF_HOME'] = HF_HOME
    os.environ['HF_HUB_CACHE'] = HF_HOME

    modes = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    modes.add_argument('--mode', default="fine_tune", choices=["fine_tune", "evaluate_roboeval", "evaluate_passk", "evaluate_rbac", "generate_completion"])
    is_rbac = modes.parse_known_args()[0].mode == "evaluate_rbac"
    parser = argparse.ArgumentParser(parents=[modes])
    parser.add_argument('--param', default="ppo_sql" if is_rbac else "ppo_code_gen",
                         help="Top-level block name in config/hyperparams.json, e.g. ppo, ppo_code_gen, ppo_sql, "
                              "or any additional block (sft_robo_7b_reference, sft_code_gen_1.5b, ...).")
    parser.add_argument('--framework_params', default="sql" if is_rbac else "code_gen", choices=["code_gen", "robo", "sql"])
    parser.add_argument("--checkpoint", help="Checkpoint name or directory containing policy/. Omit for the base model.")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Training output directory used to save or locate checkpoints.")
    if is_rbac:
        from eval import rbac
        rbac.add_arguments(parser)

    args = parser.parse_args()
    if is_rbac:
        rbac.configure(args, parser)
        if args.evaluate_only:
            if int(os.environ.get("RANK", 0)) == 0:
                rbac.evaluate(args)
            raise SystemExit(0)

    if not is_rbac:
        from eval.roboeval import generate_evaluate as roboEval
        from eval.evalplus_pass_k import generate_evaluate as evalplusPassK
    from wrappers.ppo_wrapper import PPOWrapper
    from rl_datasets.dataset_utils import get_dataset
    from utils import parse_json_file

    training_args, model_args, script_args, framework_params, reward_functions = parse_json_file(params=args.param, framework_params=args.framework_params)
    if args.output_dir is not None:
        training_args.output_dir = args.output_dir
        training_args.logging_dir = os.path.join(args.output_dir, "logs")
    adapter_path = None
    if args.checkpoint and args.mode != "fine_tune":
        adapter_path = checkpoint_policy(training_args.output_dir, args.checkpoint)
    if is_rbac:
        if framework_params.get("task") != "sql" or script_args.dataset_name != "sharkiefff/RBAC-Text2SQL-Benchmark":
            parser.error("evaluate_rbac requires an RBAC dataset and the SQL framework")
        rbac.resolve_model(args, model_args, adapter_path)
        training_args.response_length = args.max_new_tokens

    dataset_helper = get_dataset(
        dataset_name=script_args.dataset_name, model_or_tokenizer_name=model_args.model_name_or_path,
        tokenize_targets=True, cache_dir=HF_HOME, eval_mode=args.mode.startswith("evaluate_"),
    )
    ppo_wrapper = PPOWrapper(
        script_args=script_args, model_args=model_args, ppo_args=training_args, dataset_helper=dataset_helper,
        framework_params=framework_params, reward_functions=reward_functions, cache_dir=HF_HOME,
        adapter_path=adapter_path,
    )

    if args.mode == "fine_tune":
        ppo_wrapper.train()
    elif args.mode == "generate_completion":
        ppo_wrapper.generate_completions(sampling=True)
    elif is_rbac:
        rbac.generate_evaluate(ppo_wrapper.processing_class, args, ppo_wrapper.generate_eval,
                               ppo_wrapper.accelerator, dataset_helper.context_limit)
    else:
        # Keep sequence-level checkpoint results separate from token-level runs.
        result_dir = args.checkpoint or "original"
        if ".." in Path(result_dir).parts:
            result_dir = str(Path(result_dir).resolve())
        if args.checkpoint and framework_params["reward_granularity"] == "sequence":
            result_dir = "sequence_level/" + result_dir

        if args.mode == "evaluate_roboeval":
            save_dir = "roboeval/" + model_args.model_name_or_path + "/" + result_dir
            roboEval(ppo_wrapper.processing_class, save_dir, ppo_wrapper.generate_eval)
        else:
            evalplusPassK(ppo_wrapper.processing_class, "evalplus_passk/" + result_dir, ppo_wrapper.generate_eval)
