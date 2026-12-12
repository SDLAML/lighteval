# MIT License

# Copyright (c) 2024 The HuggingFace Team

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import asyncio
import gc
import itertools
import logging
import os
from typing import Coroutine, Optional

import torch
from packaging.requirements import Requirement
from pydantic import Field, NonNegativeFloat, NonNegativeInt, PositiveInt
from tqdm import tqdm

from lighteval.data import GenerativeTaskDataset, LoglikelihoodDataset
from lighteval.models.abstract_model import LightevalModel, ModelConfig
from lighteval.models.model_output import ModelResponse
from lighteval.models.utils import _simplify_name, uses_chat_template
from lighteval.models.vllm.dp_pool import DPPool, interleave, rebuild_output
from lighteval.tasks.prompt_manager import PromptManager
from lighteval.tasks.requests import Doc, SamplingMethod
from lighteval.utils.cache_management import SampleCache, cached
from lighteval.utils.imports import is_package_available, requires

logger = logging.getLogger(__name__)


if is_package_available("vllm"):
    try:  # Ray is optional: only distributed_backend="ray" uses it (titan_eval runs data parallelism with "mp")
        import ray
    except ImportError:
        ray = None
    from more_itertools import distribute
    from vllm import LLM, RequestOutput, SamplingParams
    from vllm.distributed.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
    )
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.inputs import TokensPrompt
    from vllm.v1.engine.async_llm import AsyncLLM

    try:
        from vllm.tokenizers import get_tokenizer
    except ImportError:  # vLLM < 0.19
        from vllm.transformers_utils.tokenizer import get_tokenizer

    logging.getLogger("vllm").propagate = True
    logging.getLogger("vllm").handlers.clear()

    logging.getLogger("ray").propagate = True
    logging.getLogger("ray").handlers.clear()
else:
    from unittest.mock import Mock

    LLM = SamplingParams = get_tokenizer = distribute = destroy_distributed_environment = (
        destroy_model_parallel
    ) = Mock()
    AsyncLLM = AsyncEngineArgs = RequestOutput = TokensPrompt = ray = Mock()

# TOKENIZERS_PARALLELISM is left at its default (parallel batch tokenization). It used to be forced to "false" here,
# which made the tokenization of a long-context task (ruler_65536: 900 prompts, 14 M tokens) single threaded: 27 s
# instead of 3 s. The data-parallel workers are spawned (not forked), so the usual fork-after-parallelism deadlock
# cannot happen with them.

STARTING_BATCH_SIZE = 512


def _restore_vllm_019_config(config):
    """Restore configuration formats expected by vLLM 0.19 after Transformers config loading."""
    if getattr(config, "model_type", None) == "granitemoehybrid":
        layer_types = getattr(config, "layer_types", None)
        if layer_types is not None:
            legacy_names = {"full_attention": "attention", "linear_attention": "mamba"}
            config.layer_types = [legacy_names.get(layer_type, layer_type) for layer_type in layer_types]
    if getattr(config, "model_type", None) == "olmo3":
        rope_parameters = getattr(config, "rope_parameters", None)
        if isinstance(rope_parameters, dict) and isinstance(rope_parameters.get("full_attention"), dict):
            # vLLM 0.19 reads full-attention RoPE from a flat dict and derives
            # unscaled sliding-attention RoPE from its theta itself.
            config.rope_parameters = rope_parameters["full_attention"].copy()
    return config


def _with_max_position_embeddings(hf_overrides, value):
    """vLLM `hf_overrides` that also sets `hf_config.max_position_embeddings = value` (None: `hf_overrides` unchanged).
    `hf_overrides` is None, a dict or a callable (the vLLM 0.19 callback above)."""
    if value is None:
        return hf_overrides
    if hf_overrides is None:
        return {"max_position_embeddings": value}
    if callable(hf_overrides):

        def both(config):
            config = hf_overrides(config)
            config.max_position_embeddings = value
            return config

        return both
    return {**hf_overrides, "max_position_embeddings": value}


class VLLMModelConfig(ModelConfig):
    """Configuration class for VLLM inference engine.

    This configuration is used to load and configure models using the VLLM inference engine,
    which provides high-performance inference for large language models with features like
    PagedAttention, continuous batching, and efficient memory management.

    vllm doc: https://docs.vllm.ai/en/v0.7.1/serving/engine_args.html

    Attributes:
        model_name (str):
            HuggingFace Hub model ID or path to the model to load.
        tokenizer (str | None):
            HuggingFace Hub model ID or path to the tokenizer to load.
        revision (str):
            Git revision of the model. Defaults to "main".
        dtype (str):
            Data type for model weights. Defaults to "bfloat16". Options: "float16", "bfloat16", "float32".
        tensor_parallel_size (PositiveInt):
            Number of GPUs to use for tensor parallelism. Defaults to 1.
        data_parallel_size (PositiveInt):
            Number of GPUs to use for data parallelism. Defaults to 1.
        pipeline_parallel_size (PositiveInt):
            Number of GPUs to use for pipeline parallelism. Defaults to 1.
        gpu_memory_utilization (NonNegativeFloat):
            Fraction of GPU memory to use. Lower this if running out of memory. Defaults to 0.9.
        enable_prefix_caching (bool):
            Whether to enable prefix caching to speed up generation. May use more memory. Should be disabled for LFM2. Defaults to True.
        max_model_length (PositiveInt | None):
            Maximum sequence length for the model. If None, automatically inferred.
            Reduce this if encountering OOM issues (4096 is usually sufficient).
        max_position_embeddings (PositiveInt | None):
            If set, overrides the model config's `max_position_embeddings` (vLLM `hf_overrides`), so that `max_model_length`
            may exceed the declared context. Needed when the model builds position tables from that value (e.g. the opt_moe
            plugin's RoPE cache has exactly that many rows and the kernel reads it unchecked); the env flag
            VLLM_ALLOW_LONG_MAX_MODEL_LEN alone would not resize them. Defaults to None (not changed).
        quantization (str | None):
            Quantization method.
        load_format (str | None):
            The format of the model weights to load. choices: auto, pt, safetensors, npcache, dummy, tensorizer, sharded_state, gguf, bitsandbytes, mistral, runai_streamer.
        swap_space (PositiveInt):
            Legacy option retained for configuration compatibility. Unused by the V1 engine.
        seed (NonNegativeInt):
            Random seed for reproducibility. Defaults to 1234.
        trust_remote_code (bool):
            Whether to trust remote code when loading models. Defaults to False.
        add_special_tokens (bool):
            Whether to add special tokens during tokenization. Defaults to True.
        multichoice_continuations_start_space (bool):
            Whether to add a space before multiple choice continuations. Defaults to True.
        pairwise_tokenization (bool):
            Whether to tokenize context and continuation separately for loglikelihood evals. Defaults to False.
        max_num_seqs (PositiveInt):
            Maximum number of sequences per iteration. Controls batch size at prefill stage. Defaults to 128.
        max_num_batched_tokens (PositiveInt):
            Maximum number of tokens per batch. Defaults to 2048.
        subfolder (str | None):
            Subfolder within the model repository. Defaults to None.
        is_async (bool):
            Whether to use the async version of VLLM. Defaults to False.
        override_chat_template (bool):
            If True, we force the model to use a chat template. If alse, we prevent the model from using
            a chat template. If None, we use the default (true if present in the tokenizer, false otherwise)
        generation_parameters (GenerationParameters, optional, defaults to empty GenerationParameters):
            Configuration parameters that control text generation behavior, including
            temperature, top_p, max_new_tokens, etc.
        system_prompt (str | None, optional, defaults to None): Optional system prompt to be used with chat models.
            This prompt sets the behavior and context for the model during evaluation.
        cache_dir (str, optional, defaults to "~/.cache/huggingface/lighteval"): Directory to cache the model.
        enforce_eager (bool, optional, defaults to False): Whether to enforce eager execution mode in vllm.
        distributed_backend (str, optional, defaults to "mp"): Backend for data parallelism: "mp" (multiprocessing) or "ray" (needs ray).

    Example:
        ```python
        config = VLLMModelConfig(
            model_name="meta-llama/Llama-3.1-8B-Instruct",
            tensor_parallel_size=2,
            gpu_memory_utilization=0.8,
            max_model_length=4096,
            generation_parameters=GenerationParameters(
                temperature=0.7,
                max_new_tokens=100
            )
        )
        ```
    """

    model_name: str
    tokenizer: str | None = None
    revision: str = "main"  # revision of the model
    dtype: str = "bfloat16"
    tensor_parallel_size: PositiveInt = 1  # how many GPUs to use for tensor parallelism
    data_parallel_size: PositiveInt = 1  # how many GPUs to use for data parallelism
    pipeline_parallel_size: PositiveInt = 1  # how many GPUs to use for pipeline parallelism
    gpu_memory_utilization: NonNegativeFloat = 0.9  # lower this if you are running out of memory
    enable_prefix_caching: bool = None  # whether to enable prefix caching to speed up generation. May use more memory. Should be disabled for LFM2
    max_model_length: PositiveInt | None = (
        None  # maximum length of the model, ussually infered automatically. reduce this if you encouter OOM issues, 4096 is usually enough
    )
    max_position_embeddings: PositiveInt | None = (
        None  # overrides hf_config.max_position_embeddings (vLLM hf_overrides): lets max_model_length go past the model's declared context
    )
    quantization: str | None = None
    load_format: str | None = None
    swap_space: PositiveInt = 4  # Legacy option; unused by the V1 engine.
    seed: NonNegativeInt = 1234
    trust_remote_code: bool = False
    add_special_tokens: bool = True
    multichoice_continuations_start_space: bool = (
        True  # whether to add a space at the start of each continuation in multichoice generation
    )
    pairwise_tokenization: bool = False  # whether to tokenize the context and continuation separately or together.
    max_num_seqs: PositiveInt = 128  # maximum number of sequences per iteration; This variable and `max_num_batched_tokens` effectively control the batch size at prefill stage. See https://github.com/vllm-project/vllm/issues/2492 for detailed explaination.
    max_num_batched_tokens: PositiveInt = 2048  # maximum number of tokens per batch
    subfolder: str | None = None
    is_async: bool = False  # Whether to use the async version or sync version of the model
    override_chat_template: bool = None
    chat_template_kwargs: dict = Field(default_factory=dict)
    # titan_eval chat evals (all default to the upstream behaviour):
    chat_template: str | None = None  # path of a jinja file that REPLACES the tokenizer's chat template (e.g. Qwen3-0.6B ships a GPT-OSS harmony .jinja next to its real ChatML one)
    num_samples: PositiveInt | None = None  # replaces the number of samples per prompt of the tasks that sample more than once (n > 1 by their own definition); tasks with n = 1 keep 1
    error_on_prompt_truncation: bool = False  # chat templates: a prompt that does not fit max_model_length - max_new_tokens is an error (cutting the left end would cut the template head)
    enforce_eager: bool = False  # Whether to enforce eager execution mode in vllm
    distributed_backend: str = "mp"  # Backend for data parallelism: "mp" (multiprocessing, default) or "ray" (needs ray installed)
    tokenizer_mode: str = "auto"  # titan_eval: vLLM tokenizer mode of lighteval's OWN tokenizer only ("auto" = upstream; "hf" for Mistral-format checkpoints
    # whose "auto" tokenizer is a MistralTokenizer without eos_token, e.g. Ministral 3). The ENGINE keeps vLLM's auto (Ministral 3 refuses anything but mistral).


@requires("vllm")
class VLLMModel(LightevalModel):
    def __init__(
        self,
        config: VLLMModelConfig,
    ):
        """Initializes a HuggingFace `AutoModel` and `AutoTokenizer` for evaluation."""
        self.config = config
        self.use_chat_template = uses_chat_template(
            model_name=config.model_name, override_chat_template=config.override_chat_template
        )
        self.data_parallel_size = config.data_parallel_size
        self.tensor_parallel_size = config.tensor_parallel_size
        self.distributed_backend = config.distributed_backend
        if self.distributed_backend == "ray" and config.data_parallel_size > 1 and ray is None:
            raise ImportError('distributed_backend="ray" needs the ray package; use distributed_backend="mp"')
        self._add_special_tokens = config.add_special_tokens if config.add_special_tokens is not None else False
        self._tokenizer = self._create_auto_tokenizer(config)

        self._max_length = (
            config.max_model_length
        )  # will be None if the config is None, then defined in _create_auto_model

        # If model_parallel is not set we compare the number of processes with the number of GPUs
        self.model = self._create_auto_model(config)

        # self._device = config.accelerator.device if config.accelerator is not None else "cpu"
        self.multichoice_continuations_start_space = config.multichoice_continuations_start_space

        self.model_name = _simplify_name(config.model_name)
        self.model_sha = ""
        self.precision = config.dtype

        self.pairwise_tokenization = config.pairwise_tokenization

        self.prompt_manager = PromptManager(
            self.use_chat_template,
            self.tokenizer,
            config.system_prompt,
            chat_template_kwargs=config.chat_template_kwargs,
        )

        # Initialize cache for tokenization and predictions
        self._cache = SampleCache(config)

    @property
    def tokenizer(self):
        return self._tokenizer

    # Persistent data-parallel workers (distributed_backend="mp"): one engine per GPU for the whole lighteval call.
    _dp_pool_obj: Optional[DPPool] = None
    _dp_engine_factory: Optional[str] = None  # "module:function" building a fake engine; for the unit tests only

    def _dp_pool(self) -> DPPool:
        if self._dp_pool_obj is None:
            self._dp_pool_obj = DPPool(
                self.model_args, self.data_parallel_size, engine_factory=self._dp_engine_factory
            )
        self._dp_pool_obj.start()  # no-op when the workers are already up
        return self._dp_pool_obj

    def _dp_shutdown(self):
        if self._dp_pool_obj is not None:
            self._dp_pool_obj.shutdown()
            self._dp_pool_obj = None

    def cleanup(self):
        self._dp_shutdown()
        destroy_model_parallel()
        if self.model is not None:
            del self.model
        gc.collect()
        if self.distributed_backend == "ray" and self.data_parallel_size > 1:
            ray.shutdown()
        destroy_distributed_environment()
        torch.cuda.empty_cache()

    @property
    def add_special_tokens(self):
        return self._add_special_tokens

    @property
    def max_length(self) -> int:
        return self._max_length

    def _create_auto_model(self, config: VLLMModelConfig) -> Optional[LLM]:
        """Creates an instance of the pretrained HF model.

        Args:
            config (VLLMModelConfig): The VLLM model configuration.

        Returns:
            Optional[LLM]: The created auto model instance.
        """
        self.model_args = {
            "model": config.model_name,
            "gpu_memory_utilization": config.gpu_memory_utilization,
            "enable_prefix_caching": config.enable_prefix_caching,
            "revision": config.revision + (f"/{config.subfolder}" if config.subfolder is not None else ""),
            "dtype": config.dtype,
            "trust_remote_code": config.trust_remote_code,
            "tensor_parallel_size": config.tensor_parallel_size,
            "pipeline_parallel_size": config.pipeline_parallel_size,
            "max_model_len": self._max_length,
            "seed": int(config.seed),
            "max_num_seqs": int(config.max_num_seqs),
            "max_num_batched_tokens": int(config.max_num_batched_tokens),
            "enforce_eager": config.enforce_eager,
        }

        # Transformers 5 changes Granite layer names and nests OLMo 3 RoPE
        # parameters, while vLLM 0.19 still consumes the earlier formats.
        # Keep the callback in model_args so spawned workers also receive it.
        if is_package_available(Requirement("vllm==0.19.*")):
            self.model_args["hf_overrides"] = _restore_vllm_019_config
        if config.max_position_embeddings is not None:
            self.model_args["hf_overrides"] = _with_max_position_embeddings(
                self.model_args.get("hf_overrides"), config.max_position_embeddings
            )

        if config.quantization is not None:
            self.model_args["quantization"] = config.quantization
        if config.load_format is not None:
            self.model_args["load_format"] = config.load_format

        if config.data_parallel_size > 1:
            self.model_args["distributed_executor_backend"] = config.distributed_backend
            self._batch_size = "auto"

            if self._max_length is None:
                # Todo: we will want to manage this automatically - atm this arg must be set at least 2 times (in gen params + model args) for
                # vllm models, which is an issue.
                logger.warning(
                    "The model max_length was not set in the model arguments. Since the model is using data parallelism, it is created later "
                    f" with {config.distributed_backend}, so we can't infer the max_length automatically atm. It might raise issues later on: if it does, relaunch your "
                    "run, but set `max_model_length` explicitely in the model args."
                )
            return None

        model = LLM(**self.model_args)

        # If the max_length can't get extracted from the config, it will be inferred from the model
        # Inferring from the tokenizer will cause vllm to bug for models with mismatches between model
        # config and tk config, like mistralai/Mistral-7B-v0.1
        if self._max_length is None:
            self._max_length = model.llm_engine.model_config.max_model_len

        return model

    def _create_auto_tokenizer(self, config: VLLMModelConfig):
        tokenizer = get_tokenizer(
            config.tokenizer or config.model_name,  # use HF tokenizer for non-HF models, like GGUF model.
            tokenizer_mode=config.tokenizer_mode,
            trust_remote_code=config.trust_remote_code,
            revision=config.revision,
        )
        tokenizer.pad_token = tokenizer.eos_token
        if config.chat_template:
            with open(config.chat_template, encoding="utf-8") as f:
                tokenizer.chat_template = f.read()
        return tokenizer

    @cached(SamplingMethod.GENERATIVE)
    def greedy_until(
        self,
        docs: list[Doc],
    ) -> list[ModelResponse]:
        """Generates responses using a greedy decoding strategy until certain ending conditions are met.

        Args:
            docs (list[Doc]): List of documents containing the context for generation.

        Returns:
            list[ModelResponse]: list of generated responses.
        """
        return self._greedy_until(docs)

    def _greedy_until(
        self,
        docs: list[Doc],
    ) -> list[ModelResponse]:
        dataset = GenerativeTaskDataset(requests=docs, num_dataset_splits=self.DATASET_SPLITS)
        results = []

        for split in tqdm(
            dataset.splits_iterator(),
            total=dataset.num_dataset_splits,
            desc="Splits",
            position=0,
            disable=False,  # self.disable_tqdm,
        ):
            # For chat models, generation stops with EOS token, so we don't need to specify stop tokens. Exception (titan_eval, owner 11-16): a split whose docs ALL carry
            # `specific["plain_text"]` (HELMET datasets that run without a chat template, with their newline stop) keeps the task's stop sequences.
            plain_split = all(isinstance(doc.specific, dict) and doc.specific.get("plain_text") for doc in split)
            if self.use_chat_template and not plain_split:
                stop_tokens = []
            else:
                # NOTE: we are assuming all items in a batch behave similarly (same
                # stop_tokens and max_tokens genrated) which is not necessarily
                # the case! Because of that we only use batch size of 1
                stop_tokens = split[0].stop_sequences or []

            max_new_tokens = self.config.generation_parameters.max_new_tokens or split[0].generation_size
            num_samples = split[0].num_samples
            if self.config.num_samples is not None and num_samples > 1:
                num_samples = self.config.num_samples

            context = [self.prompt_manager.prepare_prompt(doc) for doc in split]
            tokenized = self.tokenizer(context, add_special_tokens=self.add_special_tokens)

            # The main question for this step is the following:
            # Would we rather truncate the prompt to allow generation to go to max_new_tokens, at the risk
            # of losing some meaning, or have some generations that are exceedingly short?
            # The choice we go for here is to avoid truncating the prompt if we can, since it
            # should have been managed by the prompt creator/few shot manager if requested by the user.
            inputs = tokenized["input_ids"]

            # titan_eval (owner 11-16, task key `over_context: zero`): a doc with `specific["no_generation"]` is never sent to the engine (its response has empty texts and no
            # finish reasons); a doc with `specific["max_new_tokens"]` (an int) gets THAT cap for its request instead of the run's / the task's (the answer budget shrunk to what the
            # context leaves, never below the task's floor), recorded in ModelResponse.generation_cap. Every other doc is generated exactly as before.
            skip = [isinstance(doc.specific, dict) and bool(doc.specific.get("no_generation")) for doc in split]
            own = [
                (doc.specific.get("max_new_tokens") if isinstance(doc.specific, dict) and isinstance(doc.specific.get("max_new_tokens"), int) and not sk else None)
                for doc, sk in zip(split, skip)
            ]
            budgets = [o if o is not None else max_new_tokens for o in own]

            # titan_eval (owner 11-16, `over_context: zero`): a doc whose prompt the task counted EXACTLY (`specific["exact_prompt_tokens"]`, exact_prompt.py) must have that many tokens here, where the
            # answer budget was computed from it with margin 0: checked before any request is sent (a mismatch would shift the budget) and again on the prompt ids vLLM returns.
            self._check_exact_counts(split, [len(ids) for ids in inputs], skip, "the prompts about to be sent")

            # titan_eval (owner 12-12 "if these model does not support that long context, it should be 0"): a CHAT run (error_on_prompt_truncation) never cuts a prompt; a doc whose
            # prompt + answer budget does not fit the context gets the OLMES rule of `over_context: zero` (answer_fit.fit_answer, margin 0, floor min(1,024, budget)): a smaller cap
            # when context - prompt >= floor (reduced_budget), else no request and score 0 kept in N (over_context). Marked in doc.specific like the long-context tasks, so the
            # details / judge / cap analysis count them. Docs that fit are untouched (every chat result so far had none: they raised below).
            if self.max_length is not None and self.config.error_on_prompt_truncation:
                from lighteval.tasks.answer_fit import fit_answer, mark

                for i, doc in enumerate(split):
                    if skip[i]:
                        continue
                    task_budget = int(budgets[i]) if budgets[i] else self.max_length
                    if len(inputs[i]) + task_budget <= self.max_length:
                        continue
                    fit = fit_answer(len(inputs[i]), task_budget, min(1024, task_budget), ctx=self.max_length)
                    if not isinstance(doc.specific, dict):
                        doc.specific = {}
                    mark(doc.specific, fit)
                    doc.specific["prompt_tokens_over"] = len(inputs[i])
                    if fit["over_context"]:
                        skip[i] = True
                    else:
                        budgets[i] = own[i] = fit["answer_budget"]
                n_over = sum(1 for d in split if isinstance(d.specific, dict) and d.specific.get("prompt_tokens_over") and d.specific.get("over_context"))
                n_red = sum(1 for d in split if isinstance(d.specific, dict) and d.specific.get("prompt_tokens_over") and d.specific.get("reduced_budget"))
                if n_over or n_red:
                    logger.warning(f"{n_over} of {len(inputs)} prompts do not fit the context {self.max_length} (not generated, scored 0) and {n_red} got a smaller answer budget")

            # Left truncate EVERY prompt to the maximum length (room for its max_new_tokens kept). The number of tokens cut
            # from each prompt is recorded per request in ModelResponse.truncated_tokens_count (0 = not truncated).
            # (Until now only the first prompt of the split was checked and nothing was recorded.)
            truncated_tokens = [0] * len(inputs)
            if self.max_length is None:
                logger.warning(
                    "The model max_length was not set in the model arguments, so we cannot check if we need to truncate the context."
                )
            else:
                limits = [self.max_length - (b or 0) for b in budgets]
                # <= 0 (11-26): a limit of 0 cut every prompt to NOTHING and vLLM refused the empty prompts ("The decoder prompt cannot be empty"), after which the job hung to
                # its time limit (OpenEuroLLM-Prelude-9B, context 4,096, BeyondBench 4,096 new tokens, job 3101425): fail at once instead
                if any(lim <= 0 for lim, sk in zip(limits, skip) if not sk):
                    logger.critical(
                        f"max_prompt_size={min(limits)} leaves no room for the prompt (max_length {self.max_length} - max_new_tokens), either reduce the max_new_tokens or increase model max length."
                    )
                    raise ValueError("Context size is less than or equal to 0: the answer budget fills the whole context.")
                for i, token_ids in enumerate(inputs):
                    if skip[i]:                 # not generated (no request): nothing to cut (12-12: an over-context chat prompt keeps its full length here)
                        continue
                    if len(token_ids) > limits[i]:
                        truncated_tokens[i] = len(token_ids) - limits[i]
                        inputs[i] = token_ids[truncated_tokens[i] :]
                num_truncated = sum(1 for n in truncated_tokens if n > 0)
                max_prompt_size = min(limits)
                if num_truncated > 0 and self.config.error_on_prompt_truncation:
                    raise ValueError(
                        f"{num_truncated} of {len(inputs)} prompts are longer than {max_prompt_size} tokens "
                        f"({self.max_length=}, {max_new_tokens=}, up to {max(truncated_tokens)} tokens too long): "
                        "cutting the prompt from the left would cut the chat template head; raise max_model_length or lower max_new_tokens."
                    )
                if num_truncated > 0:
                    logger.warning(
                        f"{num_truncated} of {len(inputs)} prompts are longer than {max_prompt_size} tokens "
                        f"({self.max_length=}, {max_new_tokens=}) and were truncated from the left "
                        f"(up to {max(truncated_tokens)} tokens cut)."
                    )

            groups: dict = {}
            for i, sk in enumerate(skip):
                if not sk:
                    groups.setdefault(budgets[i], []).append(i)          # ONE group (one engine call) unless some docs carry their own cap
            by_index: dict = {}
            for budget, idx in groups.items():
                outs = self._generate(
                    inputs=[inputs[i] for i in idx],
                    max_new_tokens=budget,
                    stop_tokens=stop_tokens,
                    returns_logits=False,
                    num_samples=num_samples,
                )
                by_index.update(zip(idx, outs))
            self._check_exact_counts(
                split,
                [self._engine_prompt_len(by_index[i]) + truncated_tokens[i] if i in by_index else None for i in range(len(inputs))],
                skip,
                "the prompt_token_ids vLLM returned",
            )

            for i in range(len(inputs)):
                if skip[i]:
                    results.append(
                        ModelResponse(
                            input=context[i],
                            text=[""] * num_samples,
                            output_tokens=[[] for _ in range(num_samples)],
                            input_tokens=list(inputs[i]),
                            finish_reasons=[],
                            truncated_tokens_count=truncated_tokens[i],
                        )
                    )
                    continue
                vllm_output = by_index[i]
                output_token_ids = [outputs.token_ids for outputs in vllm_output.outputs]
                result = [output.text for output in vllm_output.outputs]
                input_token_ids = vllm_output.prompt_token_ids

                cur_response = ModelResponse(
                    input=context[i],
                    text=result,
                    output_tokens=list(output_token_ids),
                    input_tokens=input_token_ids,
                    # "length" = this generation was cut by the max_new_tokens cap (not by EOS / a stop sequence)
                    finish_reasons=[getattr(output, "finish_reason", None) for output in vllm_output.outputs],
                    truncated_tokens_count=truncated_tokens[i],
                    generation_cap=own[i],
                )
                results.append(cur_response)

        return dataset.get_original_order(results)

    @staticmethod
    def _engine_prompt_len(output) -> int:
        """The prompt length the engine reports for a request (data-parallel workers send it back as `engine_prompt_len`: the ids we sent are not what they SAW), else len(output.prompt_token_ids)."""
        n = getattr(output, "engine_prompt_len", None)
        return len(output.prompt_token_ids) if n is None else int(n)

    @staticmethod
    def _check_exact_counts(docs: list[Doc], got: list[int | None], skip: list[bool], where: str) -> None:
        """Fail loudly when a doc's exact prompt count (`specific["exact_prompt_tokens"]`, set by the long-context chat tasks with `over_context: zero`) differs from the token count here
        (`got`, one per doc; None / `skip` = not generated: nothing to compare)."""
        bad = []
        for doc, n, sk in zip(docs, got, skip):
            want = doc.specific.get("exact_prompt_tokens") if isinstance(doc.specific, dict) else None
            if want is not None and n is not None and not sk and int(want) != int(n):
                bad.append((getattr(doc, "id", None), int(want), int(n)))
        if bad:
            first = "; ".join(f"doc {i}: counted {w}, vLLM side {n}" for i, w, n in bad[:5])
            raise RuntimeError(
                f"exact prompt count mismatch on {where}: {len(bad)} of {len(docs)} docs ({first}). The answer budget of `over_context: zero` was computed from the count, so the run is invalid; the render "
                "settings the run exported (TITAN_EVAL_RENDER: chat template, template kwargs, system prompt, add_special_tokens) differ from the vLLM model's."
            )

    def _generate(
        self,
        inputs: list[list[int]],
        max_new_tokens: Optional[int] = None,
        stop_tokens: Optional[list[str]] = None,
        returns_logits: Optional[bool] = False,
        num_samples: int = 1,
        generate: bool = True,
        keep_last: Optional[list[int]] = None,
    ) -> list:
        """Contains the actual logic of the generation.

        `keep_last` (loglikelihood only, one int per input): how many trailing prompt positions of `prompt_logprobs` the
        caller reads. The data-parallel workers send back only those (the rest would be pickled for nothing).
        """
        # Wrap inputs with TokensPrompt to make compatible with VLLM >= 0.10.2
        token_id_lists = inputs
        inputs = [TokensPrompt(prompt_token_ids=token_ids) for token_ids in inputs]
        sampling_kwargs = self.config.generation_parameters.to_vllm_dict()

        if generate:
            sampling_kwargs.update(
                n=num_samples, max_tokens=max_new_tokens, stop=stop_tokens, logprobs=1 if returns_logits else 0
            )
            if num_samples > 1 and sampling_kwargs.get("temperature", 0) == 0:
                raise ValueError(
                    "num_samples > 1 is not supported with temperature=0, please set temperature > 0 or use non sampling metrics."
                )
        else:
            sampling_kwargs.update(
                temperature=0, prompt_logprobs=1, max_tokens=1, min_tokens=0, detokenize=False, stop=None
            )

        # vLLM derives stop-string buffering and prefix-cache behavior in __post_init__.
        # Set all request options before constructing SamplingParams.
        sampling_params = SamplingParams(**sampling_kwargs)

        if self.data_parallel_size > 1:
            # dispatch requests to all self.data_parallel_size workers, in interleaved fashion
            # interleaved important to balance context lengths across workers
            requests = [list(x) for x in distribute(self.data_parallel_size, inputs)]

            if self.distributed_backend == "ray":
                # Ray-based data parallelism
                @ray.remote(num_gpus=self.tensor_parallel_size)
                def run_inference_one_model(model_args: dict, sampling_params: SamplingParams, requests):
                    llm = LLM(**model_args)
                    return llm.generate(requests, sampling_params=sampling_params)

                inputs = ((self.model_args, sampling_params, req) for req in requests)
                object_refs = [run_inference_one_model.remote(*x) for x in inputs]
                results = ray.get(object_refs)
                # Invoke ray.shutdown() to prevent hang-ups if subsequent calls required.
                ray.shutdown()
                # flatten results
                outputs = [
                    x
                    for x in itertools.chain.from_iterable(itertools.zip_longest(*[list(x) for x in results]))
                    if x is not None
                ]
            else:
                # Multiprocessing-based data parallelism: persistent workers (one engine per GPU, built on the first call
                # and kept until cleanup()). Every worker gets its interleaved share; the answers come back slim.
                keep_shares = (
                    [list(x) for x in distribute(self.data_parallel_size, keep_last)]
                    if keep_last is not None
                    else None
                )
                per_worker = self._dp_pool().generate(requests, sampling_kwargs, keep_shares)
                slim_outputs = interleave(per_worker)
                outputs = [rebuild_output(slim, ids) for slim, ids in zip(slim_outputs, token_id_lists)]
        else:
            outputs = self.model.generate(
                inputs,
                sampling_params=sampling_params,
                use_tqdm=True,
            )

        return outputs

    @cached(SamplingMethod.LOGPROBS)
    def loglikelihood(self, docs: list[Doc]) -> list[ModelResponse]:
        return self._loglikelihood_tokens(docs)

    def _loglikelihood_tokens(
        self,
        docs: list[Doc],
    ) -> list[ModelResponse]:
        dataset = LoglikelihoodDataset(requests=docs, num_dataset_splits=1)
        res = []

        for split in tqdm(dataset.splits_iterator()):
            contexts = [self.prompt_manager.prepare_prompt(doc) for doc in split]

            inputs = []
            tokenized_continuations_batch = []
            tokenized_contexts_batch = []

            for context, doc in zip(contexts, split):
                tokenized_contexts, tokenized_continuations = self.tok_encode_pair(
                    context, doc.choices, pairwise=self.pairwise_tokenization
                )
                for tokenized_context, tokenized_continuation in zip(tokenized_contexts, tokenized_continuations):
                    inputs.append(tokenized_context + tokenized_continuation)
                    tokenized_continuations_batch.append(tokenized_continuation)
                    tokenized_contexts_batch.append(tokenized_context)

            # Left truncate the inputs to the maximum length; the tokens cut are counted per request (context + choice)
            truncated_tokens = [0] * len(inputs)
            if self.max_length:  # can be None if the model is initialized with ray
                # max_length - 1: the request asks for one output token (max_tokens=1, prompt_logprobs) and vLLM refuses prompt + 1 > max_model_len (11-26: OpenEuroLLM-Prelude-9B,
                # context 4,096, 5-shot MC prompts cut to exactly 4,096 -> VLLMValidationError, job 3101404); a prompt that fits is untouched
                keep = self.max_length - 1
                truncated_tokens = [max(0, len(input) - keep) for input in inputs]
                inputs = [input[-keep:] for input in inputs]
                if any(truncated_tokens):
                    logger.warning(
                        f"{sum(1 for n in truncated_tokens if n > 0)} of {len(inputs)} requests are longer than "
                        f"{self.max_length=} - 1 tokens and were truncated from the left (up to {max(truncated_tokens)} tokens cut)."
                    )
            outputs = self._generate(
                inputs, generate=False, keep_last=[len(continuation) for continuation in tokenized_continuations_batch]
            )

            flat_index = 0
            for i, doc in enumerate(split):
                outputs_doc = outputs[flat_index : flat_index + len(doc.choices)]
                tokenized_continuations_doc = tokenized_continuations_batch[flat_index : flat_index + len(doc.choices)]
                tokenized_contexts_doc = tokenized_contexts_batch[flat_index : flat_index + len(doc.choices)]
                logprobs_doc = []
                argmax_doc = []
                output_tokens_doc = []
                input_tokens_doc = []
                per_token_logprobs_doc = []

                for output, context, continuation in zip(
                    outputs_doc, tokenized_contexts_doc, tokenized_continuations_doc
                ):
                    continuation_logprobs = []
                    for token, logprobs in zip(continuation[::-1], output.prompt_logprobs[::-1]):
                        continuation_logprobs.append(logprobs[token])

                    bool_score = all(logprob.rank == 1 for logprob in continuation_logprobs)
                    continuation_logprobs = [logprob.logprob for logprob in continuation_logprobs]
                    per_token_logprobs_doc.append(list(reversed(continuation_logprobs)))
                    continuation_logprobs = sum(continuation_logprobs)
                    logprobs_doc.append(continuation_logprobs)
                    argmax_doc.append(bool_score)
                    output_tokens_doc.append(continuation)
                    input_tokens_doc.append(context)

                answer = ModelResponse(
                    input=contexts[i],
                    input_tokens=input_tokens_doc,
                    output_tokens=output_tokens_doc,
                    logprobs=logprobs_doc,
                    argmax_logits_eq_gold=argmax_doc,
                    per_token_logprobs=per_token_logprobs_doc,
                    # the most cut from any (context + choice) request of this doc
                    truncated_tokens_count=max(truncated_tokens[flat_index : flat_index + len(doc.choices)], default=0),
                )
                res.append(answer)
                flat_index += len(doc.choices)

        return dataset.get_original_order(res)

    @cached(SamplingMethod.PERPLEXITY)
    def loglikelihood_rolling(self, docs: list[Doc]) -> list[ModelResponse]:
        raise NotImplementedError()


@requires("vllm")
class AsyncVLLMModel(VLLMModel):
    """VLLM models which deploy async natively (no ray). Supports DP and PP/TP but not batch size > 1"""

    DATASET_SPLITS = 1
    is_async = True

    def cleanup(self):
        if self.model is not None:
            self.model.shutdown()
            self.model = None
        gc.collect()
        destroy_distributed_environment()
        torch.cuda.empty_cache()

    def _create_auto_model(self, config: VLLMModelConfig):
        """Creates an instance of the async vllm model loaded from HF. Requires using the v1 of VLLM.

        Returns:
            AsyncLLM: The created async VLLM instance
        """
        self.model_args = {
            "model": config.model_name,
            "gpu_memory_utilization": config.gpu_memory_utilization,
            "revision": config.revision + (f"/{config.subfolder}" if config.subfolder is not None else ""),
            "dtype": config.dtype,
            "trust_remote_code": config.trust_remote_code,
            "tensor_parallel_size": config.tensor_parallel_size,
            "data_parallel_size": config.data_parallel_size,
            "pipeline_parallel_size": config.pipeline_parallel_size,
            "max_model_len": self._max_length,
            "seed": int(config.seed),
            "max_num_seqs": int(config.max_num_seqs),
            "max_num_batched_tokens": int(config.max_num_batched_tokens),
            "enforce_eager": config.enforce_eager,
        }

        if config.data_parallel_size > 1:
            self._batch_size = "auto"

        if is_package_available(Requirement("vllm==0.19.*")):
            self.model_args["hf_overrides"] = _restore_vllm_019_config
        if config.max_position_embeddings is not None:
            self.model_args["hf_overrides"] = _with_max_position_embeddings(
                self.model_args.get("hf_overrides"), config.max_position_embeddings
            )

        model = AsyncLLM.from_engine_args(AsyncEngineArgs(**self.model_args))

        # If the max_length can't get extracted from the config, it will be inferred from the model
        if self._max_length is None:
            self._max_length = model.model_config.max_model_len

        return model

    async def _async_one_item(
        self,
        index: int,
        doc: Doc,
        generative: bool,
    ) -> Coroutine[None, list, str]:
        """Contains the actual logic of the generation."""
        sampling_kwargs = self.config.generation_parameters.to_vllm_dict()

        if not generative:
            sampling_kwargs.update(
                temperature=0, prompt_logprobs=1, max_tokens=1, min_tokens=0, detokenize=False, stop=None
            )
            prompt = self.prompt_manager.prepare_prompt(doc) + doc.choice
            index_str = f"logprob_{index}"
        else:
            sampling_kwargs["n"] = doc.num_samples
            if doc.num_samples > 1:
                # Todo clementine: investigate more
                logger.warning(
                    "Careful, there can be unexpected behavior when using sampling evals with the async vllm model"
                )
            sampling_kwargs["max_tokens"] = self.config.generation_parameters.max_new_tokens or doc.generation_size
            sampling_kwargs["stop"] = [] if self.use_chat_template else doc.stop_sequences
            sampling_kwargs["logprobs"] = int(doc.use_logits)
            prompt = self.prompt_manager.prepare_prompt(doc)
            index_str = f"generative_{index}"

        sampling_params = SamplingParams(**sampling_kwargs)
        generator = self.model.generate(request_id=index_str, prompt=prompt, sampling_params=sampling_params)
        try:
            while output := await anext(generator):
                continue
        except StopAsyncIteration:
            pass

        return output

    async def _async_batch(self, docs: list[Doc], generative: bool) -> list:
        processed_requests = [
            self._async_one_item(index=index, doc=doc, generative=generative) for index, doc in enumerate(docs)
        ]
        results = await asyncio.gather(*processed_requests)
        return results

    @cached(SamplingMethod.GENERATIVE)
    async def greedy_until(
        self,
        docs: list[Doc],
    ) -> list[ModelResponse]:
        """Generates responses using a greedy decoding strategy until certain ending conditions are met.

        Args:
            docs (list[Doc]): List of documents containing the context for generation.

        Returns:
            list[ModelResponse]: list of generated responses.
        """
        results = []

        responses = await self._async_batch(docs=docs, generative=True)

        for response in responses:
            output_token_ids = [outputs.token_ids for outputs in response.outputs]
            full_logprobs = [output.logprobs for output in response.outputs] or []
            logprobs = [logprob[token_id].logprob for token_id, logprob in zip(output_token_ids[0], full_logprobs[0])]
            result = [output.text for output in response.outputs]
            input_token_ids = response.prompt_token_ids

            cur_response = ModelResponse(
                text=result,
                logprobs=logprobs,
                output_tokens=list(output_token_ids),
                input_tokens=input_token_ids,
            )
            results.append(cur_response)

        return results

    @cached(SamplingMethod.LOGPROBS)
    async def loglikelihood(
        self,
        docs: list[Doc],
    ) -> list[ModelResponse]:
        """Generates responses using a greedy decoding strategy until certain ending conditions are met and
        stores the logprobs.

        Args:
            docs (list[Doc]): List of documents containing the context and choices.

        Returns:
            list[ModelResponse]: list of generated responses.
        """
        results = []

        responses = await self._async_batch(docs=docs, generative=False)

        for response, input in zip(responses, docs):
            continuation_logprobs = []
            for token, logprobs in zip(input.tokenized_continuation[::-1], response.prompt_logprobs[::-1]):
                continuation_logprobs.append(logprobs[token])
            bool_score = all(logprob.rank == 1 for logprob in continuation_logprobs)
            continuation_logprobs = [logprob.logprob for logprob in continuation_logprobs]
            per_token_logprobs = list(reversed(continuation_logprobs))
            answer = ModelResponse(
                input_tokens=input.tokenized_context + input.tokenized_continuation,
                output_tokens=input.tokenized_continuation,
                logprobs=sum(continuation_logprobs),
                argmax_logits_eq_gold=bool_score,
                per_token_logprobs=[per_token_logprobs],
            )
            results.append(answer)

        return results
