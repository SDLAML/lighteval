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

import functools
import json
import logging
import os
import random
import tarfile
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath
from typing import Callable

from datasets import Dataset, DatasetDict, load_dataset
from huggingface_hub import TextGenerationInputGrammarType, hf_hub_download, list_repo_files
from inspect_ai.dataset import Sample
from multiprocess import Pool
from pytablewriter import MarkdownTableWriter

from lighteval.metrics.metrics import Metrics
from lighteval.metrics.metrics_sample import SamplingMetric
from lighteval.metrics.utils.metric_utils import Metric
from lighteval.tasks.prompt_manager import FewShotSampler
from lighteval.tasks.requests import (
    Doc,
)
from lighteval.tasks.sampling import apply_dataset_filter
from lighteval.utils.utils import ListLike, as_list


logger = logging.getLogger(__name__)


def _get_manual_dataset_cache_dir() -> Path:
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    cache_dir = hf_home / "lighteval_manual_datasets"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def _matches_hub_split_file(path: str, split: str, ext: str, config_name: str | None) -> bool:
    posix_path = PurePosixPath(path)
    filename = posix_path.name
    if not filename.endswith(ext):
        return False

    if filename.startswith(f"{split}-") or filename == f"{split}{ext}":
        if config_name:
            return posix_path.parent.as_posix() == config_name
        return posix_path.parent.as_posix() in (".", "")

    if not config_name:
        return False

    if filename == f"{config_name}_{split}{ext}" and posix_path.parent.as_posix() in (
        "data",
        ".",
        "",
    ):
        return True

    return False


def _load_hub_raw_dataset_files(
    dataset_path: str,
    config_name: str | None,
    splits: list[str],
    *,
    revision: str | None = None,
    local_files_only: bool = False,
) -> DatasetDict | None:
    repo_files = list_repo_files(
        repo_id=dataset_path,
        repo_type="dataset",
        revision=revision,
    )

    data_files: dict[str, list[str]] = {}
    data_format: str | None = None
    for split in splits:
        matched_files = []
        matched_format = None
        for ext, fmt in ((".parquet", "parquet"), (".jsonl", "json"), (".json", "json")):
            matched_files = [
                hf_hub_download(
                    repo_id=dataset_path,
                    repo_type="dataset",
                    filename=repo_file,
                    revision=revision,
                    local_files_only=local_files_only,
                )
                for repo_file in repo_files
                if _matches_hub_split_file(repo_file, split, ext, config_name)
            ]
            if matched_files:
                matched_format = fmt
                break

        if not matched_files or matched_format is None:
            return None

        if data_format is None:
            data_format = matched_format
        elif data_format != matched_format:
            raise ValueError(
                f"Inconsistent raw file formats for dataset {dataset_path}: {data_format} vs {matched_format}"
            )

        data_files[split] = sorted(matched_files)

    if not data_files or data_format is None:
        return None

    return load_dataset(data_format, data_files=data_files)


# ---- pinned dataset revisions, also offline (owner 11-13: "a dataset update can never silently change a score") --------------
# `datasets` (5.x) ignores `revision` when the hub is offline: `load_dataset(repo, name, revision=<anything>)` returns the most
# recently modified processed copy under $HF_HOME/datasets/<repo>/<name>/0.0.0/<hash>/ - even for a revision that does not exist
# (tested with revision="0" * 40). A pin would then be silently not applied. `load_dataset_pinned` checks which copy came back and
# reads the copy of exactly the pinned commit instead, or raises when it is not there; online it is plain `load_dataset`.


class PinnedRevisionNotCached(ConnectionError):
    """Offline, and the processed copy of the pinned revision is not in the datasets cache (the caller may fall back to the
    raw files of exactly that revision in the hub cache; never to another revision)."""


def hub_offline() -> bool:
    import datasets.config as _dc

    return bool(
        getattr(_dc, "HF_HUB_OFFLINE", False)
        or getattr(_dc, "HF_DATASETS_OFFLINE", False)
        or os.environ.get("HF_HUB_OFFLINE") == "1"
        or os.environ.get("HF_DATASETS_OFFLINE") == "1"
    )


def hub_cache_dir() -> str:
    return os.environ.get("HF_HUB_CACHE") or os.path.join(
        os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub"
    )


def resolve_revision(repo_id: str, revision: str) -> str:
    """The commit a `hf_revision` stands for, from the local hub cache. A full commit hash is itself; a branch or ref
    ("main", "refs/convert/parquet", "refs/pr/1") is read from the repo's `refs/` folder (FileNotFoundError when it is not there)."""
    import re

    if re.fullmatch(r"[0-9a-f]{40}", revision):
        return revision
    ref = Path(hub_cache_dir()) / ("datasets--" + repo_id.replace("/", "--")) / "refs" / revision
    if not ref.is_file():
        raise FileNotFoundError(f"revision {revision!r} of {repo_id} does not resolve in the local hub cache (no {ref})")
    return ref.read_text().strip()


def _arrow_copies_of(dataset) -> set[str] | None:
    """The `<hash>` folders under .../<repo>/<config>/0.0.0/ that the Arrow files of a loaded dataset (or DatasetDict) live in;
    None when it does not say (an in-memory dataset, a test double)."""
    parts = list(dataset.values()) if isinstance(dataset, dict) else [dataset]          # DatasetDict is a dict of Dataset
    found: set[str] = set()
    for part in parts:
        files = getattr(part, "cache_files", None)
        if not files:
            return None
        found |= {os.path.basename(os.path.dirname(f["filename"])) for f in files}
    return found


def load_dataset_pinned(path: str, name: str | None = None, *, revision: str | None = None, split: str | None = None):
    """`load_dataset(path, name, revision=revision[, split=split])` that honours `revision` offline too.

    The call is the plain `load_dataset`. With a revision the result is then checked: its Arrow files must be the processed copy of
    the pinned commit (always true when the hub answered). If `datasets` took another copy (offline, or the hub was unreachable
    without the offline flag: the newest copy), the copy of the pinned commit is read instead (`datasets`' own Cache builder with an
    explicit hash, the same files), or `PinnedRevisionNotCached` is raised when that copy does not exist. Never another revision,
    never silently. A result that does not say where it lives (in-memory dataset, test double) is returned as it is."""
    kwargs = {"split": split} if split else {}
    dataset = load_dataset(path=path, name=name, revision=revision, **kwargs)
    if revision is None or os.path.isdir(path) or "/" not in path:
        return dataset
    copies = _arrow_copies_of(dataset)
    if copies is None:
        return dataset
    try:
        commit = resolve_revision(path, revision)
    except FileNotFoundError:
        if hub_offline():
            raise                                           # offline, a ref that the hub cache cannot resolve is not a pin
        return dataset                                      # online: the hub resolved it
    if copies == {commit}:
        return dataset
    from datasets.packaged_modules.cache.cache import Cache

    builder = Cache(dataset_name=path.split("/")[-1], repo_id=path, config_name=name, version="0.0.0", hash=commit)
    if not os.path.isdir(builder.cache_dir):
        raise PinnedRevisionNotCached(
            f"OfflineModeIsEnabled: {path} ({name!r}) @ {commit}: `load_dataset` returned the copy {sorted(copies)} (offline: the newest), "
            f"and the pinned revision is not in the datasets cache ({builder.cache_dir}); run `titan-eval prefetch` for the "
            "task on the login node (online)"
        )
    builder.download_and_prepare()
    return builder.as_dataset(split=split) if split else builder.as_dataset()


def _load_mgsm_dataset(config_name: str, local_files_only: bool = False) -> DatasetDict:
    import csv
    import importlib.util

    from huggingface_hub import hf_hub_download

    exemplars_path = hf_hub_download(
        repo_id="juletxara/mgsm",
        repo_type="dataset",
        filename="exemplars.py",
        local_files_only=local_files_only,
    )
    tsv_path = hf_hub_download(
        repo_id="juletxara/mgsm",
        repo_type="dataset",
        filename=f"mgsm_{config_name}.tsv",
        local_files_only=local_files_only,
    )

    spec = importlib.util.spec_from_file_location("mgsm_exemplars", exemplars_path)
    exemplars_module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(exemplars_module)

    train_rows = []
    examples = exemplars_module.MGSM_EXEMPLARS[config_name]
    number_answers = exemplars_module.EXEMPLAR_NUMBER_ANSWERS
    equation_solutions = exemplars_module.EXEMPLAR_EQUATION_SOLUTIONS
    for key, data in examples.items():
        idx = int(key) - 1
        train_rows.append(
            {
                "question": data["q"],
                "answer": data["a"],
                "answer_number": number_answers[idx],
                "equation_solution": equation_solutions[idx],
            }
        )

    test_rows = []
    with open(tsv_path, encoding="utf-8") as csv_file:
        csv_reader = csv.reader(csv_file, quotechar='"', delimiter="\t")
        for row in csv_reader:
            test_rows.append(
                {
                    "question": row[0],
                    "answer": None,
                    "answer_number": int(row[1].replace(",", "")),
                    "equation_solution": None,
                }
            )

    return DatasetDict(
        {
            "train": Dataset.from_list(train_rows),
            "test": Dataset.from_list(test_rows),
        }
    )


def _load_wmt24pp_dataset(config_name: str, local_files_only: bool = False) -> DatasetDict:
    from huggingface_hub import hf_hub_download

    jsonl_path = hf_hub_download(
        repo_id="google/wmt24pp",
        repo_type="dataset",
        filename=f"{config_name}.jsonl",
        local_files_only=local_files_only,
    )

    rows = []
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))

    return DatasetDict({"train": Dataset.from_list(rows)})


def _load_flores_dataset(config_name: str, local_files_only: bool = False) -> DatasetDict:
    cache_dir = _get_manual_dataset_cache_dir() / "flores"
    cache_dir.mkdir(parents=True, exist_ok=True)

    archive_path = cache_dir / "flores200_dataset.tar.gz"
    extract_dir = cache_dir / "flores200_dataset"

    if not extract_dir.exists():
        if not archive_path.exists():
            if local_files_only:
                raise FileNotFoundError(
                    f"FLORES archive not found in local cache: {archive_path}"
                )
            urllib.request.urlretrieve(
                "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz",
                archive_path,
            )

        with tarfile.open(archive_path, "r:gz") as tar:
            tar.extractall(cache_dir)

    if "-" in config_name:
        langs = config_name.split("-", 1)
    else:
        langs = [config_name]

    def _sentence_path(split: str, lang: str) -> Path:
        return extract_dir / split / f"{lang}.{split}"

    def _metadata_path(split: str) -> Path:
        return extract_dir / f"metadata_{split}.tsv"

    def _build_split(split: str) -> Dataset:
        with open(_metadata_path(split), encoding="utf-8") as meta_file:
            metadata_lines = [line.rstrip("\n") for line in meta_file]
        header, rows = metadata_lines[0], metadata_lines[1:]
        if header.split("\t")[:5] != [
            "URL",
            "domain",
            "topic",
            "has_image",
            "has_hyperlink",
        ]:
            raise ValueError(f"Unexpected FLORES metadata header: {header}")

        sentences_by_lang: dict[str, list[str]] = {}
        for lang in langs:
            with open(_sentence_path(split, lang), encoding="utf-8") as sentence_file:
                sentences_by_lang[lang] = [
                    line.rstrip("\n") for line in sentence_file
                ]

        data = []
        for idx, metadata in enumerate(rows, start=1):
            url, domain, topic, has_image, has_hyperlink = metadata.split("\t")
            row = {
                "id": idx,
                "URL": url,
                "domain": domain,
                "topic": topic,
                "has_image": 1 if has_image == "yes" else 0,
                "has_hyperlink": 1 if has_hyperlink == "yes" else 0,
            }
            if len(langs) == 1:
                row["sentence"] = sentences_by_lang[langs[0]][idx - 1]
            else:
                for lang in langs:
                    row[f"sentence_{lang}"] = sentences_by_lang[lang][idx - 1]
            data.append(row)

        return Dataset.from_list(data)

    return DatasetDict(
        {
            "dev": _build_split("dev"),
            "devtest": _build_split("devtest"),
        }
    )


def _load_rbridge_dataset(task_name: str) -> DatasetDict:
    """Load an rBridge trace file from data/titaneval/rbridge_data/<task_name>_traces.jsonl."""
    data_dir = Path(__file__).parent.parent.parent.parent / "data" / "titaneval" / "rbridge_data"
    jsonl_path = data_dir / f"{task_name}_traces.jsonl"
    if not jsonl_path.exists():
        raise FileNotFoundError(
            f"rbridge_local: trace file not found at {jsonl_path}. "
            "Run generate_traces.py and rsync results to data/titaneval/rbridge_data/."
        )
    return load_dataset("json", data_files={"test": str(jsonl_path)})


def _load_titaneval_dataset(task_name: str) -> DatasetDict:
    """Load a titaneval task from the local parquet copy in data/titaneval/.

    The files are Git LFS objects of this repo (content pinned by the commit; sha256 rows in titan_eval's
    configs/datasets.lock.yaml). A missing parquet is an error: the auto-download of known HF-derived benchmarks (med_qa,
    headqa, cybermetric) fetched the unpinned `main` of the HF repo, so it runs only on request
    (LIGHTEVAL_TITANEVAL_AUTODOWNLOAD=1, a manual tool; the result must then be pinned in the lock) - dataset pins, 11-13.
    """
    data_dir = Path(__file__).parent.parent.parent.parent / "data" / "titaneval"
    parquet_path = data_dir / f"{task_name}.parquet"

    if not parquet_path.exists() and os.environ.get("LIGHTEVAL_TITANEVAL_AUTODOWNLOAD") == "1":
        _try_cache_titaneval(task_name, parquet_path)

    if not parquet_path.exists():
        raise FileNotFoundError(
            f"titaneval_local: parquet not found at {parquet_path}. "
            "Copy it from titaneval-mcq/benchmarks/ into data/titaneval/ "
            "or run scripts/cache_broken_hf_to_titaneval.py (an automatic download of the unpinned HF main only with "
            "LIGHTEVAL_TITANEVAL_AUTODOWNLOAD=1)."
        )
    return load_dataset("parquet", data_files={"test": str(parquet_path)})


def _try_cache_titaneval(task_name: str, target: Path) -> None:
    """Auto-download known HF datasets if the titaneval parquet doesn't exist."""
    import json
    import zipfile

    import pandas as pd
    from huggingface_hub import hf_hub_download

    COLUMNS = ["benchmark", "domain", "question", "choices", "answer_index", "answer_text"]

    def _save(rows, name):
        target.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows, columns=COLUMNS).to_parquet(target, index=False)

    try:
        if task_name == "med_qa":
            zip_path = hf_hub_download("bigbio/med_qa", "data_clean.zip", repo_type="dataset")
            rows = []
            with zipfile.ZipFile(zip_path, "r") as zf:
                for arc in [
                    "data_clean/questions/US/4_options/phrases_no_exclude_train.jsonl",
                    "data_clean/questions/US/4_options/phrases_no_exclude_dev.jsonl",
                    "data_clean/questions/US/4_options/phrases_no_exclude_test.jsonl",
                ]:
                    with zf.open(arc) as fh:
                        for line in fh.read().decode("utf-8").strip().split("\n"):
                            obj = json.loads(line)
                            opts = obj["options"]
                            labels = sorted(opts.keys())
                            rows.append({
                                "benchmark": "med_qa",
                                "domain": obj.get("meta_info", ""),
                                "question": obj["question"],
                                "choices": [opts[k] for k in labels],
                                "answer_index": labels.index(obj["answer_idx"]),
                                "answer_text": opts[obj["answer_idx"]],
                            })
            _save(rows, "med_qa")
            logger.info(f"Auto-cached {len(rows)} rows → {target}")

        elif task_name == "headqa":
            rows = []
            for lang in ("en", "es"):
                data_files = {
                    s: f"https://huggingface.co/datasets/EleutherAI/headqa/resolve/main/{lang}/{s}.parquet"
                    for s in ("train", "validation", "test")
                }
                ds = load_dataset("parquet", data_files=data_files)
                for split_ds in ds.values():
                    for item in split_ds:
                        answers = item["answers"]
                        choices = [a["atext"] for a in answers]
                        aid = item["ra"]
                        idx = next((i for i, a in enumerate(answers) if a["aid"] == aid), -1)
                        if idx < 0:
                            continue
                        rows.append({
                            "benchmark": "headqa",
                            "domain": f"{item.get('category', '')}/{lang}",
                            "question": item["qtext"],
                            "choices": choices,
                            "answer_index": idx,
                            "answer_text": choices[idx],
                        })
            _save(rows, "headqa")
            logger.info(f"Auto-cached {len(rows)} rows → {target}")

        elif task_name == "cybermetric":
            rows = []
            for fname in [
                "CyberMetric-10000-v1.json",
                "CyberMetric-2000-v1.json",
                "CyberMetric-500-v1.json",
                "CyberMetric-80-v1.json",
            ]:
                local = hf_hub_download("tihanyin/CyberMetric", fname, repo_type="dataset")
                with open(local) as fh:
                    data = json.load(fh)
                for q in data.get("questions", []):
                    answers = q.get("answers", {})
                    labels = sorted(answers.keys())
                    sol = q.get("solution") or q.get("correct_solution", "")
                    idx = labels.index(sol) if sol in labels else -1
                    if idx < 0:
                        continue
                    rows.append({
                        "benchmark": "cybermetric",
                        "domain": "cybersecurity",
                        "question": q["question"],
                        "choices": [answers[k] for k in labels],
                        "answer_index": idx,
                        "answer_text": answers[sol],
                    })
                if len(rows) >= 10000:
                    break
            _save(rows, "cybermetric")
            logger.info(f"Auto-cached {len(rows)} rows → {target}")

    except Exception:
        logger.warning(
            f"Auto-cache failed for '{task_name}'. "
            "Run scripts/cache_broken_hf_to_titaneval.py manually.",
            exc_info=True,
        )


@dataclass
class LightevalTaskConfig:
    """Configuration dataclass for a LightevalTask.

    This class stores all the configuration parameters needed to define and run
    an evaluation task, including dataset information, prompt formatting,
    evaluation metrics, and generation parameters.

    Args:
        name (str): Short name of the evaluation task.
        prompt_function (Callable[[dict, str], Doc]): Function that converts dataset
            row to Doc objects for evaluation. Takes a dataset row dict and task
            name as input.
        hf_repo (str): HuggingFace Hub repository path containing the evaluation dataset.
        hf_subset (str): Dataset subset/configuration name to use for this task.
        metrics (ListLike[Metric | Metrics]): List of metrics or metric enums to compute for this task.

    Dataset Configuration:
        hf_revision (str | None, optional): Specific dataset revision to use.
            Defaults to None (latest).
        hf_filter (Callable[[dict], bool] | None, optional): Filter function to
            apply to dataset items. Defaults to None.
        eval_doc_filter (Callable[[Doc], bool] | None, optional): Keeps only the
            evaluation docs it accepts, AFTER the few-shot examples of every doc
            were drawn: the evaluation order, the random stream and the few-shot
            pool are those of the task without the filter, so each kept doc gets
            exactly the prompt it has there (SuperGPQA by difficulty). Defaults to None.
        superset_keys (tuple[str, ...] | None, optional): The task belongs to
            exactly these supersets (names a run can ask for) and to none of the
            automatic ones that its colon-separated name implies (see
            `Registry._task_superset_dict`). Defaults to None (automatic).
        hf_avail_splits (ListLike[str], optional): Available dataset splits.
            Defaults to ["train", "validation", "test"].

    Evaluation Splits:
        evaluation_splits (ListLike[str], optional): Dataset splits to use for
            evaluation. Defaults to ["validation"].
        few_shots_split (str | None, optional): Split to sample few-shot examples
            from. Defaults to None.
        few_shots_select (str | None, optional): Method for selecting few-shot
            examples. Defaults to None.
        few_shots_rows (Callable[[], list[dict]] | None, optional): Fixed few-shot
            demonstrations: a function returning dataset rows (same fields as the
            evaluation rows, formatted by `prompt_function` with `__few_shots=True`)
            in the order they are shown. They replace `few_shots_split` as the pool;
            use `few_shots_select="sequential"` to get the first K of them, in order,
            for every prompt. A demo identical to the evaluated item is excluded.
            Defaults to None.

    Generation Parameters:
        generation_size (int | None, optional): Maximum token length for generated
            text. Defaults to None.
        generation_grammar (TextGenerationInputGrammarType | None, optional): Grammar
            for structured text generation. Only available for TGI and Inference
            Endpoint models. Defaults to None.
        stop_sequence (ListLike[str] | None, optional): Sequences that stop text
            generation. Defaults to None.
        num_samples (list[int] | None, optional): Number of samples to generate
            per input. Defaults to None.

    Task Configuration:
        version (int, optional): Task version number. Increment when dataset or
            prompt changes. Defaults to 0.
        num_fewshots (int, optional): Number of few-shot examples to include.
            Defaults to 0.
        truncate_fewshots (bool, optional): Whether to truncate few-shot examples.
            Defaults to False.
        must_remove_duplicate_docs (bool, optional): Whether to remove duplicate
            documents. Defaults to False.

    Document Tracking:
        original_num_docs (int, optional): Total number of documents in the task.
            Defaults to -1.
        effective_num_docs (int, optional): Number of documents actually used
            in evaluation. Defaults to -1.
    """

    name: str
    prompt_function: Callable[
        [dict, str], Doc
    ]  # The prompt function should be used to map a line in the dataset to a Sample
    hf_repo: str
    hf_subset: str
    metrics: ListLike[Metric | Metrics]  # Accept both Metric objects and Metrics enums

    # Inspect AI compatible parameters
    solver: None = None
    scorer: None = None
    sample_fields: Callable[[dict], Sample] | None = None
    sample_to_fewshot: Callable[[Sample], str] | None = None
    filter: Callable[[dict], bool] | None = None

    # Additional hf dataset config
    hf_revision: str | None = None
    hf_filter: Callable[[dict], bool] | None = None
    eval_doc_filter: Callable[["Doc"], bool] | None = None
    superset_keys: tuple[str, ...] | None = None
    hf_avail_splits: ListLike[str] = field(
        default_factory=lambda: ["train", "validation", "test"]
    )

    # Splits
    evaluation_splits: ListLike[str] = field(default_factory=lambda: ["validation"])
    few_shots_split: str | None = None
    few_shots_select: str | None = None
    few_shots_rows: Callable[[], list[dict]] | None = None

    # Generation args
    generation_size: int | None = None
    generation_grammar: TextGenerationInputGrammarType | None = None
    stop_sequence: ListLike[str] | None = None
    num_samples: list[int] | None = None

    original_num_docs: int = -1
    effective_num_docs: int = -1

    must_remove_duplicate_docs: bool = False

    num_fewshots: int = 0

    version: int = 0

    def __post_init__(self):
        # If we got a Metrics enums instead of a Metric, we convert
        self.metrics = [
            metric.value if isinstance(metric, Metrics) else metric
            for metric in self.metrics
        ]
        # Convert list to tuple for hashing
        self.metrics = tuple(self.metrics)
        self.hf_avail_splits = tuple(self.hf_avail_splits)
        self.evaluation_splits = tuple(self.evaluation_splits)
        self.stop_sequence = (
            self.stop_sequence if self.stop_sequence is not None else ()
        )
        self.full_name = f"{self.name}|{self.num_fewshots}"  # todo clefourrier: this is likely incorrect

    def __str__(self, lite: bool = False):  # noqa: C901
        md_writer = MarkdownTableWriter()
        md_writer.headers = ["Key", "Value"]

        # These keys change through time
        to_ignore = ["original_num_docs", "effective_num_docs"]

        values = []

        for k, v in asdict(self).items():
            if lite and k in to_ignore:
                continue
            if k == "metrics":
                for ix, metrics in enumerate(v):
                    for metric_k, metric_v in metrics.items():
                        if isinstance(metric_v, functools.partial):
                            func_name = getattr(
                                metric_v.func, "__name__", str(metric_v.func)
                            )
                            repr_v = f"partial({func_name}, ...)"
                        elif isinstance(metric_v, Callable):
                            repr_v = getattr(metric_v, "__name__", repr(metric_v))
                        elif isinstance(
                            metric_v, Metric.get_allowed_types_for_metrics()
                        ):
                            repr_v = str(metric_v)
                        else:
                            repr_v = repr(metric_v)
                        values.append([f"{k} {ix}: {metric_k}", repr_v])

            else:
                if isinstance(v, functools.partial):
                    func_name = getattr(v.func, "__name__", str(v.func))
                    values.append([k, f"partial({func_name}, ...)"])
                elif isinstance(v, Callable):
                    values.append([k, getattr(v, "__name__", repr(v))])
                else:
                    values.append([k, repr(v)])

        md_writer.value_matrix = values

        return md_writer.dumps()

    def print(self, lite: bool = False):
        print(str(self, lite))


class LightevalTask:
    def __init__(
        self,
        config: LightevalTaskConfig,
    ):
        """Initialize a LightEval task.

        Args:
            config (dict): configuration dictionary containing
                task-specific settings (from the task_table.json file).
        """
        self.config = config
        self.name = config.name
        self.version = config.version
        self.dataset_config = config

        self.full_name = config.full_name

        # Dataset info
        self.dataset_path = config.hf_repo
        self.dataset_config_name = config.hf_subset
        self.dataset_revision = config.hf_revision
        self.dataset_filter = config.hf_filter
        self.dataset: DatasetDict | None = None  # Delayed download
        self.evaluation_split = as_list(config.evaluation_splits)
        self._docs = None

        self._fewshot_docs = None
        self.fewshot_rows = config.few_shots_rows
        # Fixed demonstration rows replace the few-shot split (no split is guessed or warned about).
        self.fewshot_split: str | None = (
            None
            if self.fewshot_rows is not None
            else config.few_shots_split
            or self.get_first_possible_fewshot_splits(config.hf_avail_splits or [])
        )
        self.fewshot_selection = config.few_shots_select
        self.must_remove_duplicate_docs = config.must_remove_duplicate_docs

        self.formatter = config.prompt_function
        self.fewshot_sampler = FewShotSampler(self)

        # Metrics
        self.metrics = config.metrics
        self.sampling_methods = list({metric.category for metric in self.metrics})

        # generation parameters
        self.generation_size = config.generation_size
        self.generation_grammar = config.generation_grammar
        self.stop_sequence = config.stop_sequence

        # We assume num_samples always contains 1 (for base generative evals)
        self.num_samples = [1]
        for metric in self.metrics:
            if isinstance(metric.sample_level_fn, SamplingMetric):
                # Update the number of samples to generate using the information in the metric name
                self.num_samples.append(metric.sample_level_fn.num_samples())

    def get_first_possible_fewshot_splits(
        self, available_splits: ListLike[str]
    ) -> str | None:
        """Parses the possible fewshot split keys in order: train, then validation
        keys and matches them with the available keys.  Returns the first
        available.

        Returns:
            str: the first available fewshot splits or None if nothing is available
        """
        # Possible few shot splits are the available splits not used for evaluation
        possible_fewshot_splits = [
            k for k in available_splits if k not in self.evaluation_split
        ]
        stored_splits = []

        # We look at these keys in order (first the training sets, then the validation sets)
        allowed_splits = ["train", "dev", "valid", "default"]
        for allowed_split in allowed_splits:
            # We do a partial match of the allowed splits
            available_splits = [
                k for k in possible_fewshot_splits if allowed_split in k
            ]
            stored_splits.extend(available_splits)

        if len(stored_splits) > 0:
            return stored_splits[0]

        logger.warning(
            f"Careful, the task {self.name} is using evaluation data to build the few shot examples."
        )
        return None

    def _get_docs_from_split(self, splits: list[str], few_shots=False) -> list[Doc]:
        """Get the documents from the dataset for the given keys (splits).

        Args:
            splits (list[str]): List of dataset splits to process (e.g. ["train", "dev"])
            few_shots (bool, optional): Whether the documents are used for few-shot
                examples. This affects how the formatter processes the items. Defaults to False.

        Returns:
            list[Doc]: List of documents.
        """
        if self.dataset is None:
            self.dataset = self.download_dataset_worker(self)

        assert self.dataset is not None, f"Dataset {self.dataset_path} not found."

        docs = []
        # titan_eval (owner 11-16, `over_context: zero`): a prompt function with a `prefetch(rows, task_name)` attribute (exact_prompt.prefetcher) gets the rows of the split first, to count the exact
        # prompt tokens of all of them in batches; the per-row calls below then find their count in its cache. Few-shot pools are not prefetched.
        prefetch = None if few_shots else getattr(self.formatter, "prefetch", None)
        for split in splits:
            if prefetch is not None:
                prefetch(self.dataset[split], self.name)
            for ix, item in enumerate(self.dataset[split]):
                # Some tasks formatting is applied differently when the document is used for fewshot examples
                # vs when it's used for the actual prompt. That's why we store whether we are currently using the
                # doc for a fewshot sample (few_shots=True) or not, which then leads to the creation of a different Doc.
                item["__few_shots"] = few_shots
                # Some tasks require to know which is the current item index in order to apply a different prompt template
                item["__index"] = ix
                doc = self.formatter(item, self.name)
                # Skip if formatter returns None (e.g., to filter out certain samples)
                if doc is None or doc == []:
                    continue

                # Support multi-doc returns (list of Docs per row, e.g. multi-turn tasks)
                if isinstance(doc, list):
                    for sub_ix, sub_doc in enumerate(doc):
                        sub_doc.id = f"{ix}_{sub_ix}"
                        sub_doc.source_id = (split, ix)
                        sub_doc.generation_grammar = self.generation_grammar
                        sub_doc.generation_size = self.generation_size
                        sub_doc.stop_sequences = self.stop_sequence
                        docs.append(sub_doc)
                else:
                    doc.id = str(ix)
                    doc.source_id = (split, ix)
                    doc.generation_grammar = self.generation_grammar
                    doc.generation_size = self.generation_size
                    doc.stop_sequences = self.stop_sequence
                    docs.append(doc)

        return docs

    def remove_duplicate_docs(self, docs: list[Doc]) -> list[Doc]:
        seen_examples, res = set(), []
        for doc in docs:
            if str(doc) not in seen_examples:
                res.append(doc)
                seen_examples.add(str(doc))
        return res

    def fewshot_docs(self) -> list[Doc]:
        """Returns the few shot documents. If the few shot documents are not
        available, it gets them from the few shot split or the evaluation split.

        Returns:
            list[Doc]: Documents that will be used for few shot examples. One
                document = one few shot example.
        """
        if self._fewshot_docs is None:
            self._fewshot_docs = []

            if self.fewshot_rows is not None:
                # Fixed demonstrations given as rows (e.g. the official demos of a benchmark), in their order.
                for ix, row in enumerate(self.fewshot_rows()):
                    row = dict(row)
                    row["__few_shots"] = True
                    row["__index"] = ix
                    doc = self.formatter(row, self.name)
                    if doc is None or doc == []:
                        continue
                    doc.id = f"few_shots_{ix}"
                    doc.source_id = ("few_shots", ix)
                    doc.generation_grammar = self.generation_grammar
                    doc.generation_size = self.generation_size
                    doc.stop_sequences = self.stop_sequence
                    self._fewshot_docs.append(doc)
            # If we have no available few shot split, the few shot data is the eval data!
            elif self.fewshot_split is None:
                self._fewshot_docs = self._get_docs_from_split(
                    self.evaluation_split, few_shots=True
                )
            else:  # Normal case
                self._fewshot_docs = self._get_docs_from_split(
                    [self.fewshot_split], few_shots=True
                )

        return self._fewshot_docs

    def eval_docs(self) -> list[Doc]:
        """Returns the evaluation documents.

        Returns:
            list[Doc]: Evaluation documents.
        """
        if self._docs is None:
            self._docs = self._get_docs_from_split(self.evaluation_split)
            if self.must_remove_duplicate_docs:
                self._docs = self.remove_duplicate_docs(self._docs)
        return self._docs

    def get_docs(self, max_samples: int | None = None) -> list[Doc]:
        """Get evaluation documents with few-shot examples and generation parameters configured.

        Retrieves evaluation documents, optionally limits the number of samples,
        shuffles them for reproducibility, and configures each document with
        few-shot examples and generation parameters for evaluation.

        Args:
            max_samples (int | None, optional): Maximum number of documents to return.
                If None, returns all available documents. Defaults to None.

        Returns:
            list[Doc]: List of documents ready for evaluation with few-shot examples
                and generation parameters configured.

        Raises:
            ValueError: If no documents are available for evaluation.
        """
        eval_docs = self.eval_docs()

        if len(eval_docs) == 0:
            raise ValueError(f"Task {self.name} has no documents to evaluate skipping.")

        n_samples = min(max_samples, len(eval_docs)) if max_samples else len(eval_docs)
        rnd = random.Random()
        rnd.seed(42)
        rnd.shuffle(eval_docs)

        docs = []

        # With an `eval_doc_filter` every doc is drawn for (the random stream and the shots stay those of the unfiltered task), then the filter keeps its docs.
        keep = self.dataset_config.eval_doc_filter
        for doc in eval_docs if keep is not None else eval_docs[:n_samples]:
            num_fewshots = self.dataset_config.num_fewshots
            doc.task_name = self.full_name
            doc.fewshot_samples = self.fewshot_sampler.sample_fewshot_examples(
                num_fewshots, 0, formatted_doc=doc, sampler=rnd
            )
            doc.sampling_methods.extend(self.sampling_methods)
            doc.generation_size = self.generation_size
            doc.use_logits = doc.use_logits if doc.use_logits is not None else True
            doc.stop_sequences = self.stop_sequence
            doc.num_samples = max(self.num_samples)
            docs.append(doc)

        if keep is not None:
            docs = [doc for doc in docs if keep(doc)][:n_samples]
            if not docs:
                raise ValueError(f"Task {self.name} has no documents to evaluate after its eval_doc_filter.")

        if self.dataset_config.num_fewshots > 0 and docs:
            # The shots a prompt really gets can be fewer than K (small pool, demos equal to the evaluated item).
            shots_per_prompt: dict[int, int] = {}
            for doc in docs:
                shots_per_prompt[len(doc.fewshot_samples)] = shots_per_prompt.get(len(doc.fewshot_samples), 0) + 1
            logger.info(
                f"{self.full_name}: K={self.dataset_config.num_fewshots}, few-shot examples per prompt "
                f"(number of shots: number of prompts) {dict(sorted(shots_per_prompt.items()))}"
            )

        return docs

    def aggregation(self):
        """Return a dict with metric name and its aggregation function for all
        metrics
        """
        aggregations = {}
        for metric in self.metrics:
            aggregations.update(metric.get_corpus_aggregations())
        return aggregations

    @staticmethod
    def load_datasets(
        tasks: dict[str, "LightevalTask"], dataset_loading_processes: int = 1
    ) -> None:
        """Load datasets from the HuggingFace Hub for the given tasks.

        Args:
            tasks (dict[str, LightevalTask]): Dictionary mapping task names to task objects.
            dataset_loading_processes (int, optional): Number of processes to use for
                parallel dataset loading. Defaults to 1 (sequential loading).
        """
        if dataset_loading_processes <= 1:
            # Useful for the test suite: we can mock loading tasks by overwriting the
            # individual download_dataset_worker functions
            datasets = [task.download_dataset_worker(task) for task in tasks.values()]
        else:
            with Pool(processes=dataset_loading_processes) as pool:
                datasets = pool.starmap(
                    LightevalTask.download_dataset_worker,
                    [tasks.values()],
                )

        for task, dataset in zip(tasks, datasets):
            tasks[task].dataset = dataset

    @staticmethod
    def download_dataset_worker(
        task: "LightevalTask",
    ) -> DatasetDict:
        """Worker function to download a dataset from the HuggingFace Hub.

        Downloads the dataset specified in the task configuration, optionally
        applies a filter if configured, and returns the dataset dictionary.
        This method is designed to be used for parallel dataset loading.

        Args:
            task (LightevalTask): The task object containing dataset configuration.

        Returns:
            DatasetDict: The loaded dataset dictionary containing all splits.
        """
        # Support local datasets saved with DatasetDict.save_to_disk().
        # For RULER tasks, generate the requested length on first use.
        import os as _os
        from pathlib import Path as _Path

        _ruler_tok = _os.environ.get("TOKENIZER_PATH")
        if _ruler_tok and not _os.path.isdir(task.dataset_path):
            try:
                from lighteval.tasks.tasks.ruler import (
                    _get_cache_dir,
                    ensure_ruler_cache,
                )

                _rel = _Path(task.dataset_path).relative_to(_get_cache_dir(_ruler_tok))
                # Path structure: <length>/<subset>
                if len(_rel.parts) >= 2 and _rel.parts[0].isdigit():
                    ensure_ruler_cache(
                        _ruler_tok, [int(_rel.parts[0])], [_rel.parts[1]]
                    )
            except (ImportError, ValueError):
                pass

        if _os.path.isdir(task.dataset_path) and _os.path.exists(
            _os.path.join(task.dataset_path, "dataset_dict.json")
        ):
            from datasets import load_from_disk

            dataset = load_from_disk(task.dataset_path)
            if task.dataset_filter is not None:
                dataset = apply_dataset_filter(dataset, task.dataset_filter)
            return dataset  # type: ignore

        if task.dataset_path == "titaneval_local":
            dataset = _load_titaneval_dataset(task.dataset_config_name)
            if task.dataset_filter is not None:
                dataset = apply_dataset_filter(dataset, task.dataset_filter)
            return dataset  # type: ignore

        if task.dataset_path == "agieval_local":      # the official AGIEval v1 files (owner 11-16), pinned by sha256 in tasks/tasks/agieval.py
            from lighteval.tasks.tasks.agieval import load_agieval

            dataset = load_agieval(task.dataset_config_name)
            if task.dataset_filter is not None:
                dataset = apply_dataset_filter(dataset, task.dataset_filter)
            return dataset  # type: ignore

        if task.dataset_path == "wmt26_local":      # the WMT26 General MT test set (owner 11-21), prepared + pinned by sha256 in tasks/tasks/wmt26.py
            from lighteval.tasks.tasks.wmt26 import load_wmt26

            dataset = load_wmt26(task.dataset_config_name)
            if task.dataset_filter is not None:
                dataset = apply_dataset_filter(dataset, task.dataset_filter)
            return dataset  # type: ignore

        if task.dataset_path == "beyondbench_local":      # the BeyondBench 0.2.1 easy items (owner 11-18), prepared + pinned by sha256 in tasks/tasks/beyondbench_items.py
            from lighteval.tasks.tasks.beyondbench import load_beyondbench

            dataset = load_beyondbench(task.dataset_config_name)
            if task.dataset_filter is not None:
                dataset = apply_dataset_filter(dataset, task.dataset_filter)
            return dataset  # type: ignore

        if task.dataset_path == "rbridge_local":
            dataset = _load_rbridge_dataset(task.dataset_config_name)
            if task.dataset_filter is not None:
                dataset = apply_dataset_filter(dataset, task.dataset_filter)
            return dataset  # type: ignore

        try:
            dataset = load_dataset_pinned(
                task.dataset_path,
                task.dataset_config_name,
                revision=task.dataset_revision,
            )
        except (RuntimeError, ConnectionError) as _e:
            _msg = str(_e)
            _is_script_err = isinstance(_e, RuntimeError) and "no longer supported" in _msg
            _is_offline = isinstance(_e, ConnectionError) and "OfflineModeIsEnabled" in _msg
            if not (_is_script_err or _is_offline):
                raise

            if (_is_script_err or _is_offline) and task.dataset_path == "juletxara/mgsm":
                dataset = _load_mgsm_dataset(
                    task.dataset_config_name,
                    local_files_only=_is_offline,
                )
                if task.dataset_filter is not None:
                    dataset = apply_dataset_filter(dataset, task.dataset_filter)
                return dataset  # type: ignore

            if (_is_script_err or _is_offline) and task.dataset_path == "google/wmt24pp":
                dataset = _load_wmt24pp_dataset(
                    task.dataset_config_name,
                    local_files_only=_is_offline,
                )
                if task.dataset_filter is not None:
                    dataset = apply_dataset_filter(dataset, task.dataset_filter)
                return dataset  # type: ignore

            if (_is_script_err or _is_offline) and task.dataset_path == "facebook/flores":
                dataset = _load_flores_dataset(
                    task.dataset_config_name,
                    local_files_only=_is_offline,
                )
                if task.dataset_filter is not None:
                    dataset = apply_dataset_filter(dataset, task.dataset_filter)
                return dataset  # type: ignore

            if task.dataset_path == "titaneval_local":
                dataset = _load_titaneval_dataset(task.dataset_config_name)
                if task.dataset_filter is not None:
                    dataset = apply_dataset_filter(dataset, task.dataset_filter)
                return dataset  # type: ignore

            if _is_script_err:
                dataset = _load_hub_raw_dataset_files(
                    dataset_path=task.dataset_path,
                    config_name=task.dataset_config_name,
                    splits=list(task.config.hf_avail_splits or []),
                    revision=task.dataset_revision,
                )
                if dataset is not None:
                    if task.dataset_filter is not None:
                        dataset = apply_dataset_filter(dataset, task.dataset_filter)
                    return dataset  # type: ignore

            _splits = list(task.config.hf_avail_splits or [])
            if not _splits:
                _splits = (
                    ([task.fewshot_split] if task.fewshot_split else [])
                    + [s for s in task.evaluation_split if s not in ([task.fewshot_split] if task.fewshot_split else [])]
                )

            if _is_offline:
                # No network available. Bypass load_dataset entirely and read
                # the parquet files directly from the local HF hub cache.
                _hf_home = _os.environ.get(
                    "HF_HOME", _os.path.expanduser("~/.cache/huggingface")
                )
                _hub_cache = _os.environ.get(
                    "HF_HUB_CACHE", _os.path.join(_hf_home, "hub")
                )
                _repo_dir = "datasets--" + task.dataset_path.replace("/", "--")
                _snap_base = _os.path.join(_hub_cache, _repo_dir, "snapshots")

                _data_files: dict = {}
                _data_fmt: str = "parquet"
                if _os.path.isdir(_snap_base):
                    if task.dataset_revision:
                        # A pinned revision is the ONLY acceptable one: never the newest snapshot (dataset pins, 11-13).
                        try:
                            _pinned = resolve_revision(task.dataset_path, task.dataset_revision)
                        except FileNotFoundError:
                            _pinned = None
                        _revisions = [_pinned] if _pinned and _os.path.isdir(_os.path.join(_snap_base, _pinned)) else []
                    else:
                        _revisions = sorted(
                            _os.listdir(_snap_base),
                            key=lambda r: _os.path.getmtime(_os.path.join(_snap_base, r)),
                        )
                    for _rev in reversed(_revisions):
                        _rev_dir = _os.path.join(_snap_base, _rev)
                        _config_dir = (
                            _os.path.join(_rev_dir, task.dataset_config_name)
                            if task.dataset_config_name
                            else _rev_dir
                        )
                        def _matches_cached_file(_filename: str, _split: str, _ext: str) -> bool:
                            if not _filename.endswith(_ext):
                                return False
                            if _filename.startswith(f"{_split}-") or _filename == f"{_split}{_ext}":
                                return True
                            return bool(
                                task.dataset_config_name
                                and _filename == f"{task.dataset_config_name}_{_split}{_ext}"
                            )

                        # Use os.listdir (not glob) so symlinks in the hub
                        # cache are resolved correctly.
                        for _search_dir in [
                            _config_dir,
                            _os.path.join(_config_dir, "data"),
                            _rev_dir,
                            _os.path.join(_rev_dir, "data"),
                        ]:
                            if not _os.path.isdir(_search_dir):
                                continue
                            try:
                                _entries = _os.listdir(_search_dir)
                            except OSError:
                                continue
                            for _split in _splits:
                                for _ext in (".parquet", ".json", ".jsonl"):
                                    _pq = sorted(
                                        _os.path.join(_search_dir, f)
                                        for f in _entries
                                        if _matches_cached_file(f, _split, _ext)
                                    )
                                    if _pq:
                                        _data_files[_split] = _pq
                                        _data_fmt = (
                                            "parquet" if _ext == ".parquet"
                                            else "json"
                                        )
                                        break
                            if _data_files:
                                break
                        if _data_files:
                            break

                if not _data_files:
                    raise FileNotFoundError(
                        f"Dataset '{task.dataset_path}' (config={task.dataset_config_name!r}"
                        + (f", pinned revision {task.dataset_revision!r}" if task.dataset_revision else "")
                        + f") not found in local HF hub cache at '{_snap_base}'. "
                        "Download the dataset with internet access first."
                    ) from _e

                dataset = load_dataset(_data_fmt, data_files=_data_files)

            else:
                # Script-based dataset (online mode): fall back to raw files via hf://.
                _prefix = f"hf://datasets/{task.dataset_path}"
                if task.dataset_config_name:
                    _prefix = f"{_prefix}/{task.dataset_config_name}"
                _data_files = {s: f"{_prefix}/{s}.json" for s in _splits}
                dataset = load_dataset("json", data_files=_data_files)

        if task.dataset_filter is not None:
            dataset = apply_dataset_filter(dataset, task.dataset_filter)

        # It returns DatasetDict because we don't specify a split
        return dataset  # type: ignore
