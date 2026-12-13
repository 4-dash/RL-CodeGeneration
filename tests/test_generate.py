"""Check base-model and optional checkpoint selection without downloading weights."""

import contextlib
import io
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

import generate


class ModelLoadingTests(unittest.TestCase):
    def setUp(self):
        self.model = Mock()
        self.tokenizer = Mock()
        self.transformers = SimpleNamespace(
            AutoModelForCausalLM=Mock(), AutoTokenizer=Mock(),
        )
        self.transformers.AutoModelForCausalLM.from_pretrained.return_value = self.model
        self.transformers.AutoTokenizer.from_pretrained.return_value = self.tokenizer

    def test_default_loads_pretrained_model_without_peft(self):
        with patch.dict(sys.modules, {"transformers": self.transformers, "peft": None}):
            model, tokenizer = generate.load_generation_model()
        self.assertIs(model, self.model)
        self.assertIs(tokenizer, self.tokenizer)
        self.assertEqual(self.transformers.AutoModelForCausalLM.from_pretrained.call_args.args,
                         (generate.DEFAULT_MODEL,))
        self.model.eval.assert_called_once()

    def test_custom_pretrained_model(self):
        with patch.dict(sys.modules, {"transformers": self.transformers, "peft": None}):
            generate.load_generation_model(model_name="example/model")
        self.assertEqual(self.transformers.AutoModelForCausalLM.from_pretrained.call_args.args,
                         ("example/model",))

    def test_explicit_device_map_pins_the_entire_model_to_one_gpu(self):
        device_map = {"": "cuda:1"}
        with patch.dict(sys.modules, {"transformers": self.transformers, "peft": None}):
            generate.load_generation_model(device_map=device_map)
        self.assertEqual(self.transformers.AutoModelForCausalLM.from_pretrained.call_args.kwargs["device_map"],
                         device_map)

    def test_checkpoint_loads_its_base_model_and_adapter(self):
        peft = SimpleNamespace(PeftConfig=Mock(), PeftModel=Mock())
        peft.PeftConfig.from_pretrained.return_value.base_model_name_or_path = "checkpoint/base"
        with patch.dict(sys.modules, {"transformers": self.transformers, "peft": peft}):
            model, _ = generate.load_generation_model(adapter="checkpoint/policy")
        self.assertEqual(self.transformers.AutoModelForCausalLM.from_pretrained.call_args.args,
                         ("checkpoint/base",))
        peft.PeftModel.from_pretrained.assert_called_once_with(
            self.model, "checkpoint/policy", is_trainable=False,
        )
        self.assertIs(model, peft.PeftModel.from_pretrained.return_value)
        model.eval.assert_called_once()

    def test_cli_defaults_to_base_model(self):
        with patch.object(generate, "load_generation_model", return_value=(self.model, self.tokenizer)) as load:
            with patch.object(generate, "generate_response", return_value="def f(): pass"):
                with contextlib.redirect_stdout(io.StringIO()):
                    generate.main(["Write a function"])
        load.assert_called_once_with(adapter=None, model_name=None)

    def test_generation_log_uses_generated_ids_and_recognizes_eos_at_limit(self):
        torch = SimpleNamespace(inference_mode=contextlib.nullcontext)
        input_ids = SimpleNamespace(shape=(1, 4))
        self.tokenizer.return_value.to.return_value = {"input_ids": input_ids}
        self.model.generation_config.eos_token_id = [2, 7]
        self.tokenizer.decode.return_value = "SELECT"
        for tokens, reason in (([5, 7], "eos"), ([5, 5], "token_limit")):
            output = MagicMock()
            output.__getitem__.return_value.tolist.return_value = tokens
            self.model.generate.return_value = output
            with patch.dict(sys.modules, {"torch": torch}), contextlib.redirect_stdout(io.StringIO()) as log:
                text = generate.generate_response(self.model, self.tokenizer, [], 2, log_label="source_index=3")
            output.__getitem__.assert_called_once_with((0, slice(4, None)))
            self.assertEqual(text, "SELECT")
            self.assertIn(f"source_index=3 generated_tokens=2 finish={reason} seconds=", log.getvalue())


if __name__ == "__main__":
    unittest.main()
