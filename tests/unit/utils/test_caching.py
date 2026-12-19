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

import tempfile
import unittest
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from lighteval.models.abstract_model import LightevalModel, ModelConfig
from lighteval.models.model_output import ModelResponse
from lighteval.tasks.requests import Doc, SamplingMethod
from lighteval.utils import cache_management
from lighteval.utils.cache_management import SampleCache
from lighteval.utils.imports import Extra, is_package_available


class TestSampleCacheFilesystem:
    @pytest.fixture(autouse=True)
    def enable_prediction_cache(self, monkeypatch):
        monkeypatch.setattr(cache_management, "DISABLE_CACHING", False)

    @pytest.mark.parametrize("path_kind", ["absolute", "parent", "nested_parent"])
    def test_local_model_cache_stays_under_cache_root(self, tmp_path, path_kind):
        cache_root = tmp_path / "cache"
        checkpoint_dir = tmp_path / "checkpoints" / "model"
        checkpoint_dir.mkdir(parents=True)
        model_name = {
            "absolute": str(checkpoint_dir),
            "parent": "../checkpoints/model",
            "nested_parent": "models/../../checkpoints/model",
        }[path_kind]
        config = ModelConfig(model_name=model_name, cache_dir=str(cache_root))

        cache = SampleCache(config)

        assert cache.cache_dir.is_dir()
        assert cache.cache_dir.resolve().is_relative_to(cache_root.resolve())
        assert list(checkpoint_dir.iterdir()) == []

    def test_hub_model_cache_keeps_existing_layout(self, tmp_path):
        config = ModelConfig(model_name="organization/model", cache_dir=str(tmp_path))

        cache = SampleCache(config)

        assert cache.cache_dir == tmp_path / "organization" / "model" / cache.model_hash
        assert cache.cache_dir.is_dir()

    def test_local_models_with_same_basename_have_separate_caches(self, tmp_path):
        cache_root = tmp_path / "cache"
        configs = [
            ModelConfig(model_name=str(tmp_path / directory / "model"), cache_dir=str(cache_root))
            for directory in ("first", "second")
        ]

        caches = [SampleCache(config) for config in configs]

        assert caches[0].cache_dir != caches[1].cache_dir
        assert all(cache.cache_dir.resolve().is_relative_to(cache_root.resolve()) for cache in caches)

    def test_disabled_cache_skips_directory_creation_and_loading(self, tmp_path, monkeypatch):
        monkeypatch.setattr(cache_management, "DISABLE_CACHING", True)
        cache_root = tmp_path / "cache"
        checkpoint_dir = tmp_path / "checkpoints" / "model"
        checkpoint_dir.mkdir(parents=True)
        config = ModelConfig(model_name=str(checkpoint_dir), cache_dir=str(cache_root))

        with (
            patch.object(cache_management.Path, "mkdir") as mkdir,
            patch.object(SampleCache, "_load_cached_indices", return_value={}) as load_indices,
        ):
            cache = SampleCache(config)

        mkdir.assert_not_called()
        load_indices.assert_not_called()
        assert cache.existing_indices == {}
        assert not cache_root.exists()
        assert list(checkpoint_dir.iterdir()) == []

        # The pipeline still registers tasks on the cache object when caching is disabled.
        registry = Mock()
        cache._init_registry(registry)
        assert cache.registry is registry

    def test_enabled_cache_round_trip_for_local_model(self, tmp_path):
        cache_root = tmp_path / "cache"
        checkpoint_dir = tmp_path / "checkpoints" / "model"
        checkpoint_dir.mkdir(parents=True)
        config = ModelConfig(model_name=str(checkpoint_dir), cache_dir=str(cache_root))
        model = SimpleNamespace(_cache=SampleCache(config))
        docs = [Doc(id="sample", task_name="cache_test", query="2+2?", choices=["4"], gold_index=0)]
        response = ModelResponse(text=["4"])
        calls = []

        @cache_management.cached(SamplingMethod.GENERATIVE)
        def generate(model, docs):
            calls.append(docs)
            return [response for _ in docs]

        assert generate(model, docs) == [response]

        # A fresh cache must load the saved response and avoid generating it again.
        model._cache = SampleCache(config)
        assert generate(model, docs) == [response]
        assert len(calls) == 1
        assert list(cache_root.rglob("*.parquet"))
        assert list(checkpoint_dir.iterdir()) == []

    def test_resume_chunks_keep_finished_samples_after_a_kill(self, tmp_path, monkeypatch):
        """titan_eval --resume (owner 12-19): LIGHTEVAL_RESUME_CHUNK=N stores every N samples; a run killed in chunk 3 keeps chunks 1-2, the
        next run generates only the rest, and the answers are the ones one uninterrupted call gives (same order, same objects)."""
        monkeypatch.setenv(cache_management.RESUME_CHUNK_ENV, "2")
        config = ModelConfig(model_name=str(tmp_path / "model"), cache_dir=str(tmp_path / "cache"))
        docs = [Doc(id=str(i), task_name="resume_test", query=f"q{i}", choices=["a"], gold_index=0) for i in range(5)]
        answer = {d.id: ModelResponse(text=[f"answer {d.id}"], output_tokens=[[int(d.id)]]) for d in docs}
        calls, kill_at = [], {"call": 3}

        @cache_management.cached(SamplingMethod.GENERATIVE)
        def generate(model, docs):
            calls.append([d.id for d in docs])
            if len(calls) == kill_at["call"]:
                raise KeyboardInterrupt("time limit")      # the job is killed while generating chunk 3
            return [answer[d.id] for d in docs]

        model = SimpleNamespace(_cache=SampleCache(config))
        with pytest.raises(KeyboardInterrupt):
            generate(model, docs)
        assert calls == [["0", "1"], ["2", "3"], ["4"]]

        kill_at["call"] = -1
        model._cache = SampleCache(config)                   # the next job: a fresh process, same cache folder
        got = generate(model, docs)
        assert calls[3:] == [["4"]], "only the unfinished chunk is generated again"
        assert [r.text for r in got] == [answer[d.id].text for d in docs]
        assert [r.output_tokens for r in got] == [answer[d.id].output_tokens for d in docs]

        model._cache = SampleCache(config)                   # a third run: everything comes from the cache
        assert [r.text for r in generate(model, docs)] == [answer[d.id].text for d in docs] and len(calls) == 4

    def test_store_is_atomic_and_reads_skip_the_hf_datasets_cache(self, tmp_path, monkeypatch):
        """A kill while a chunk is written leaves the previous complete file (not a broken one that drops every cached sample); the cache files are read
        with pyarrow, never through `datasets.load_dataset` (which wrote a copy into the HF datasets cache on each read)."""
        import datasets

        monkeypatch.setenv(cache_management.RESUME_CHUNK_ENV, "2")
        monkeypatch.setattr(datasets, "load_dataset", Mock(side_effect=AssertionError("load_dataset must not be used")))
        config = ModelConfig(model_name=str(tmp_path / "model"), cache_dir=str(tmp_path / "cache"))
        docs = [Doc(id=str(i), task_name="atomic_test", query=f"q{i}", choices=["a"], gold_index=0) for i in range(4)]

        @cache_management.cached(SamplingMethod.GENERATIVE)
        def generate(model, docs):
            return [ModelResponse(text=[d.id]) for d in docs]

        model = SimpleNamespace(_cache=SampleCache(config))
        real_to_parquet = cache_management.Dataset.to_parquet
        writes = {"n": 0}

        def dying_to_parquet(self, path, *a, **k):
            writes["n"] += 1
            if writes["n"] == 2:                               # the second chunk's store: half a file, then the job dies
                open(path, "wb").write(b"PAR1 broken")
                raise KeyboardInterrupt("time limit")
            return real_to_parquet(self, path, *a, **k)

        monkeypatch.setattr(cache_management.Dataset, "to_parquet", dying_to_parquet)
        with pytest.raises(KeyboardInterrupt):
            generate(model, docs)
        monkeypatch.setattr(cache_management.Dataset, "to_parquet", real_to_parquet)
        files = list((tmp_path / "cache").rglob("*.parquet"))
        assert len(files) == 1 and not files[0].name.startswith(".")
        fresh = SampleCache(config)
        assert sorted(next(iter(fresh.existing_indices.values()))) == ["0", "1"], "chunk 1 survives the kill during chunk 2's store"
        model._cache = fresh
        assert [r.text for r in generate(model, docs)] == [["0"], ["1"], ["2"], ["3"]]

    def test_no_resume_chunk_is_one_call_as_before(self, tmp_path, monkeypatch):
        monkeypatch.delenv(cache_management.RESUME_CHUNK_ENV, raising=False)
        config = ModelConfig(model_name=str(tmp_path / "model"), cache_dir=str(tmp_path / "cache"))
        docs = [Doc(id=str(i), task_name="resume_test", query=f"q{i}", choices=["a"], gold_index=0) for i in range(5)]
        calls = []

        @cache_management.cached(SamplingMethod.GENERATIVE)
        def generate(model, docs):
            calls.append(len(docs))
            return [ModelResponse(text=[d.id]) for d in docs]

        generate(SimpleNamespace(_cache=SampleCache(config)), docs)
        assert calls == [5]
        for bad in ("abc", "-3", "0", ""):
            monkeypatch.setenv(cache_management.RESUME_CHUNK_ENV, bad)
            assert cache_management.resume_chunk() == 0


class TestCaching(unittest.TestCase):
    def setUp(self):
        """Create simple test documents."""
        self.docs = []
        self.model_responses = []
        self.task_name = "cache_test"
        for i in range(3):
            doc = Doc(
                id=f"test_doc_{i}",
                task_name=self.task_name,
                query=f"Test question {i}: What is 2+2?",
                choices=["3", "4", "5", "6"],
                gold_index=1,
                instruction="Answer the math question",
            )
            model_resp = ModelResponse(
                input=doc.query,
                text=[f"Answer {i}"],
                input_tokens=[1, 2, 3, 4],
                output_tokens=[[5, 6, 7]],
                logprobs=[-0.1, -0.2, -0.3],
                argmax_logits_eq_gold=True,
            )
            self.docs.append(doc)
            self.model_responses.append(model_resp)

    def test_cache_directory_structure(self):
        """Test that cache directories are created correctly."""
        from lighteval.models.dummy.dummy_model import DummyModelConfig
        from lighteval.models.endpoints.endpoint_model import InferenceEndpointModelConfig
        from lighteval.models.endpoints.tgi_model import TGIModelConfig
        from lighteval.models.sglang.sglang_model import SGLangModelConfig
        from lighteval.models.transformers.transformers_model import TransformersModelConfig
        from lighteval.models.transformers.vlm_transformers_model import VLMTransformersModelConfig
        from lighteval.models.vllm.vllm_model import VLLMModelConfig

        # We skip AdapterModelConfig, DeltaModelConfig because of imports
        # We skip FullNanotronConfig as it's not standardized with our other configs, will need to be homogeneized
        model_configs = [
            TransformersModelConfig,
            VLMTransformersModelConfig,
            VLLMModelConfig,
            InferenceEndpointModelConfig,
            TGIModelConfig,
            SGLangModelConfig,
            DummyModelConfig,
        ]

        for model_config in model_configs:
            with self.subTest(model_config=model_config):
                with tempfile.TemporaryDirectory() as temp_dir:
                    model_name = f"test_model_{model_config.__name__}"
                    # if model_config in [AdapterModelConfig, DeltaModelConfig]:
                    #    config = model_config(model_name=model_name, base_model=model_name + "2", cache_dir=temp_dir)
                    # else:
                    config = model_config(model_name=model_name, cache_dir=temp_dir)

                    # Create cache with custom directory
                    cache = SampleCache(config)

                    # Check directory structure
                    folder = cache.cache_dir
                    self.assertTrue(folder.exists())
                    self.assertIn(str(temp_dir), str(folder))
                    self.assertIn(model_name, str(folder))

    def test_cache_decorator_presence(self):
        """Test that @cached decorators are present on the right methods."""
        from lighteval.models.dummy.dummy_model import DummyModel
        from lighteval.models.endpoints.endpoint_model import InferenceEndpointModel
        from lighteval.models.endpoints.tgi_model import ModelClient
        from lighteval.models.nanotron.nanotron_model import NanotronLightevalModel
        from lighteval.models.sglang.sglang_model import SGLangModel
        from lighteval.models.transformers.adapter_model import AdapterModel
        from lighteval.models.transformers.delta_model import DeltaModel
        from lighteval.models.transformers.transformers_model import TransformersModel
        from lighteval.models.transformers.vlm_transformers_model import VLMTransformersModel
        from lighteval.models.vllm.vllm_model import AsyncVLLMModel, VLLMModel

        model_classes = [
            TransformersModel,
            AdapterModel,
            DeltaModel,
            VLMTransformersModel,
            VLLMModel,
            AsyncVLLMModel,
            InferenceEndpointModel,
            ModelClient,
            NanotronLightevalModel,
            SGLangModel,
            DummyModel,
        ]
        methods_to_check = ["greedy_until", "loglikelihood", "loglikelihood_rolling"]

        for model_class in model_classes:
            for method_name in methods_to_check:
                with self.subTest(model_class=model_class, method_name=method_name):
                    self.assertTrue(
                        hasattr(model_class, method_name), f"{method_name} method not found for {model_class}"
                    )
                    method = getattr(model_class, method_name)
                    # Check if method has been wrapped by @cached decorator
                    self.assertTrue(
                        hasattr(method, "__wrapped__"), f"{method_name} missing @cached decorator for {model_class}"
                    )

    def _test_cache(self, model: LightevalModel, test_cases):
        """Test that the @cached decorator logic works correctly - called by all model specific functions below."""
        for function_name, sampling_method in test_cases:
            with self.subTest(function_name=function_name):
                process_inputs = getattr(model, function_name)
                process_inputs(self.docs)

                cache: SampleCache = model._cache

                # Check task_id
                task_id = cache.get_task_id(self.task_name, sampling_method)
                self.assertEqual(task_id.task_name, self.task_name)
                self.assertEqual(task_id.sampling_method, sampling_method)

                # Verify cache files were created
                cache_file = cache.get_cache_path(task_id)
                self.assertTrue(cache_file.exists(), "Cache file not created")

                # Test retrieving from cache
                self.assertEqual(cache._load_cached_indices()[task_id], [doc.id for doc in self.docs])
                uncached_docs, tasks_with_cached_samples = cache.get_samples_to_process_and_cache(
                    docs=self.docs, sampling_method=sampling_method
                )
                self.assertEqual(tasks_with_cached_samples, {task_id})
                self.assertEqual(
                    len(uncached_docs), 0, f"{len(uncached_docs)} documents not found in cache when it should be 0"
                )

                # Verify cached results match original
                cached_responses = cache.get_samples_from_cache(
                    docs=self.docs, task_ids=[task_id], sampling_method=sampling_method
                )
                for cached_response, response in zip(cached_responses, self.model_responses):
                    self.assertEqual(asdict(cached_response), asdict(response))

    @patch("lighteval.models.transformers.transformers_model.TransformersModel._loglikelihood_tokens")
    @patch("lighteval.models.transformers.transformers_model.TransformersModel._padded_greedy_until")
    @patch("lighteval.models.transformers.transformers_model.Accelerator")
    @patch("lighteval.models.transformers.transformers_model.TransformersModel._create_auto_model")
    def test_cache_transformers(self, mock_create_model, mock_accelerator, mock_greedy_until, mock_loglikelihood):
        from lighteval.models.transformers.transformers_model import TransformersModel, TransformersModelConfig

        # Skip the model creation phase
        mock_create_model = Mock()  # noqa F841

        # Mock accelerate related params
        mock_accelerator_instance = Mock()
        mock_accelerator_instance.device = torch.device("cpu")
        mock_accelerator.return_value = mock_accelerator_instance

        mock_greedy_until.return_value = self.model_responses
        mock_loglikelihood.return_value = self.model_responses
        with tempfile.TemporaryDirectory() as temp_dir:
            config = TransformersModelConfig(model_name="Qwen/Qwen3-0.6B", cache_dir=temp_dir)
            model = TransformersModel(config)

            self._test_cache(
                model,
                [
                    ("greedy_until", SamplingMethod.GENERATIVE),
                    ("loglikelihood", SamplingMethod.LOGPROBS),
                    ("loglikelihood_rolling", SamplingMethod.PERPLEXITY),
                ],
            )

    @patch("lighteval.models.vllm.vllm_model.VLLMModel._loglikelihood_tokens")
    @patch("lighteval.models.vllm.vllm_model.VLLMModel._greedy_until")
    @patch("lighteval.models.vllm.vllm_model.VLLMModel._create_auto_model")
    def test_cache_vllm(self, mock_create_model, mock_greedy_until, mock_loglikelihood):
        from lighteval.models.vllm.vllm_model import VLLMModel, VLLMModelConfig

        # Mock VLLM LLM
        mock_create_model = Mock()  # noqa F841
        mock_greedy_until.return_value = self.model_responses
        mock_loglikelihood.return_value = self.model_responses

        with tempfile.TemporaryDirectory() as temp_dir:
            config = VLLMModelConfig(model_name="Qwen/Qwen3-0.6B", cache_dir=temp_dir)
            model = VLLMModel(config)

            self._test_cache(
                model,
                [
                    ("greedy_until", SamplingMethod.GENERATIVE),
                    ("loglikelihood", SamplingMethod.LOGPROBS),
                ],
            )

    @patch("requests.get")
    @patch("lighteval.models.endpoints.tgi_model.ModelClient._greedy_until")
    @patch("lighteval.models.endpoints.tgi_model.ModelClient._loglikelihood")
    def test_cache_tgi(self, mock_loglikelihood, mock_greedy_until, mock_requests_get):
        from lighteval.models.endpoints.tgi_model import ModelClient, TGIModelConfig

        if not is_package_available(Extra.TGI):
            pytest.skip("Skipping because missing the imports")

        # Mock TGI requests
        mock_loglikelihood.return_value = self.model_responses
        mock_greedy_until.return_value = self.model_responses

        # Mock HTTP info request
        mock_requests_get.return_value.json.return_value = {"model_id": "Qwen/Qwen3-0.6B"}

        with tempfile.TemporaryDirectory() as temp_dir:
            config = TGIModelConfig(
                model_name="Qwen/Qwen3-0.6B", cache_dir=temp_dir, inference_server_address="http://localhost:8080"
            )
            model = ModelClient(config)

            self._test_cache(
                model,
                [
                    ("greedy_until", SamplingMethod.GENERATIVE),
                    ("loglikelihood", SamplingMethod.LOGPROBS),
                    ("loglikelihood_rolling", SamplingMethod.PERPLEXITY),
                ],
            )

    @patch("lighteval.models.endpoints.endpoint_model.InferenceEndpointModel._loglikelihood")
    @patch("lighteval.models.endpoints.endpoint_model.InferenceEndpointModel._greedy_until")
    @patch("lighteval.models.endpoints.endpoint_model.InferenceEndpointModel._create_endpoint")
    def test_cache_endpoint(self, mock_init, mock_greedy_until, mock_loglikelihood):
        from lighteval.models.endpoints.endpoint_model import InferenceEndpointModel, InferenceEndpointModelConfig

        # Mock endpoint requests
        auto_model = Mock()
        auto_model.repository = "Qwen/Qwen3-0.6B"
        auto_model.revision = ""
        mock_init.return_value = auto_model, Mock(), Mock()  # noqa F841

        mock_greedy_until.return_value = self.model_responses
        mock_loglikelihood.return_value = self.model_responses

        with tempfile.TemporaryDirectory() as temp_dir:
            config = InferenceEndpointModelConfig(model_name="Qwen/Qwen3-0.6B", cache_dir=temp_dir)
            model = InferenceEndpointModel(config)

            self._test_cache(
                model,
                [
                    ("greedy_until", SamplingMethod.GENERATIVE),
                    ("loglikelihood", SamplingMethod.LOGPROBS),
                    ("loglikelihood_rolling", SamplingMethod.PERPLEXITY),
                ],
            )

    @patch("lighteval.models.sglang.sglang_model.SGLangModel._loglikelihood_tokens")
    @patch("lighteval.models.sglang.sglang_model.SGLangModel._greedy_until")
    @patch("lighteval.models.sglang.sglang_model.SGLangModel._create_auto_tokenizer")
    @patch("lighteval.models.sglang.sglang_model.SGLangModel._create_auto_model")
    def test_cache_sglang(
        self, mock_create_auto_model, mock_create_auto_tokenizer, mock_greedy_until, mock_loglikelihood
    ):
        from lighteval.models.sglang.sglang_model import SGLangModel, SGLangModelConfig

        # Mock SGLang engine
        mock_create_auto_model = Mock()  # noqa F841
        mock_create_auto_tokenizer = Mock()  # noqa F841
        mock_greedy_until.return_value = self.model_responses
        mock_loglikelihood.return_value = self.model_responses

        with tempfile.TemporaryDirectory() as temp_dir:
            config = SGLangModelConfig(model_name="Qwen/Qwen3-0.6B", cache_dir=temp_dir)
            model = SGLangModel(config)

            self._test_cache(
                model,
                [
                    ("greedy_until", SamplingMethod.GENERATIVE),
                    ("loglikelihood", SamplingMethod.LOGPROBS),
                ],
            )

    @patch("lighteval.models.transformers.vlm_transformers_model.VLMTransformersModel._greedy_until")
    @patch("lighteval.models.transformers.vlm_transformers_model.Accelerator")
    @patch("lighteval.models.transformers.vlm_transformers_model.VLMTransformersModel._create_auto_model")
    def test_cache_vlm_transformers(self, mock_create_model, mock_accelerator, mock_greedy_until):
        from lighteval.models.transformers.vlm_transformers_model import (
            VLMTransformersModel,
            VLMTransformersModelConfig,
        )

        # Mock accelerate related params
        mock_accelerator_instance = Mock()
        mock_accelerator_instance.device = torch.device("cpu")
        mock_accelerator.return_value = mock_accelerator_instance

        # Skip the model creation phase
        mock_create_model = Mock()  # noqa F841
        mock_greedy_until.return_value = self.model_responses

        with tempfile.TemporaryDirectory() as temp_dir:
            config = VLMTransformersModelConfig(model_name="HuggingFaceTB/SmolVLM-256M-Instruct", cache_dir=temp_dir)
            model = VLMTransformersModel(config)

            self._test_cache(
                model,
                [
                    ("greedy_until", SamplingMethod.GENERATIVE),
                ],
            )
