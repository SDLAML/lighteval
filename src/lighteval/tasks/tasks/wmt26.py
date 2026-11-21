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

"""
name:
WMT26 General MT (8 directions with human references, text-only documents), chat twin and base twin (titan_eval, owner 11-21)

dataset:
wmt-conference/wmt26-general-mt @ 63aa5d24 (`data/wmt26-genmt.jsonl`, 4,897 documents, 23 directions; read from <cache>/xdg/wmt26_genmt by `load_wmt26`, sha256 pinned and checked at every load)

abstract:
The document-level test set of the WMT26 General Machine Translation shared task (2026). This task keeps what has human references AND is text only AND is not very low resource: the directions
eng->deu, eng->ces, eng->jpn, eng->ekk, eng->isl, ces->deu, ces->vie, zho_Hans->jpn; the domains edu, factchecking, news, software and social (social documents WITHOUT a screenshot; speech documents
are ASR transcripts of a video and are left out); 556 documents. A document is ONE prompt: the source text exactly as the file gives it (paragraphs on separate lines, HTML markup in most documents,
a JSON file in the software domain). Reference = the human references `refA` (a professional translation) and `refPE` (a post-edit) of the file, whichever exist (both: 402 documents, refPE only: 106,
refA only: 48); with two references the metric is MULTI-reference chrF (sacrebleu takes, per scored unit, the better of the references). The synthetic references of the repo are NOT used.
  wmt26_chat:<direction>  the user message is the file's OWN `prompt_instruction` of the document ("You are a professional German translator ... Maintain the HTML formatting of the original source
                          text. Please translate the following text into German (deu_Latn):": the default text-only instruction the WMT26 task gave the participants, adjusted per domain: news, edu, social,
                          software (JSON) have their own; the task page: "it also contains `instruction` for LLMs that you may use as it is adjusted for each domain") + a blank line + the document
                          raw (owner 11-21: the official protocol, not another harness's wording). Neither the page nor the repo says how instruction and text are joined, or whether the instruction is a system
                          or a user message: one user message, joined by "\n\n", no system prompt, is OURS. The instruction asks to keep the HTML formatting (and, for software, to produce valid JSON that matches
                          the input format, whose ```json fence lines the references keep): the answer is scored as written, nothing the reference keeps (tags, fence lines) is stripped from it.
                          Chat template, thinking switch and sampling from the run's model settings; scored text = after the LAST </think>. Metric `chrf`: see ChrFAligned.
  wmt26_base:<direction>  5-shot, plain text, no chat template, exactly the WMT24++ base format ("{Source language} phrase: {source}\\n{Target language} phrase:"), the shots = 5 held-out documents of
                          the SAME direction (the same source documents for the five eng->X directions), chosen by heldout_shots.select_shots (one per domain first) among the documents with at most
                          2,500 source characters (so that 5 shots + a document fit a 16k window), shown in a fixed order and NOT scored; a demonstration shows refA when the document has one, else refPE.
                          Greedy decoding, stop at the next "{Source language} phrase:".

Scoring (`ChrFAligned`): WMT26 itself states NO automatic metric (the task page and the data repo describe human evaluation only: contrastive ESA on document context; "we will not rely on automatic
evaluation"), so this is our choice, as in wmt24pp: corpus chrF (sacrebleu CHRF() defaults) over all LINES. The units are the lines of a document (the references have exactly the source's lines, the file's
segments): when the answer, after dropping empty lines, has the same number of lines as the references, line i of the answer is scored against line i of every reference; otherwise (the organizers
re-align such outputs with an automatic aligner for their human evaluation, which is not available here) the whole document counts as ONE unit, so no document is dropped or zeroed for its layout.
`lines_kept` (0..100) = the share of documents whose answer kept the line structure: read it next to chrF. `Doc.specific` carries `question` = the source, `gold` = the first reference and `refs` = all
of them, for the XCOMET stage that reads the stored answers.

languages:
english, czech, chinese (source); german, czech, japanese, estonian, icelandic, vietnamese (target)

tags:
translation, multilingual, chat, base, document-level

paper:
https://www2.statmt.org/wmt26/translation-task.html (task page); the findings paper of the shared task (Kocmi et al. 2026) is the citation the data asks for
"""

import hashlib
import json
import logging
import os
from functools import lru_cache, partial
from pathlib import Path

from lighteval.metrics.metrics_corpus import CorpusLevelComputation
from lighteval.metrics.sample_preparator import GenerativePreparator
from lighteval.metrics.utils.metric_utils import CorpusLevelMetric
from lighteval.tasks.lighteval_task import LightevalTaskConfig
from lighteval.tasks.requests import Doc, SamplingMethod
from lighteval.tasks.tasks.chat_evals import BUDGET
from lighteval.tasks.tasks.heldout_shots import select_shots
from lighteval.utils.utils import as_list


logger = logging.getLogger(__name__)

# ---- the data: ONE file of the shared-task repo, read from <cache>/xdg/wmt26_genmt (titan-eval prepare wmt26, login node; a `kind: files` row of configs/datasets.lock.yaml) ----------------------
WMT26_REPO = "wmt26_local"                  # the `hf_repo` of the tasks; `load_datasets` (lighteval_task.py) reads the direction `hf_subset` with `load_wmt26`
WMT26_COMMIT = "63aa5d24311a7e7e3e8173528f3771c7e8b4be78"   # wmt-conference/wmt26-general-mt, 2026-09-20
WMT26_FOLDER = "wmt26_genmt"
WMT26_FILE = "wmt26-genmt.jsonl"
WMT26_BYTES = 21616765
WMT26_SHA256 = "de286ce336f10367bedfe0611764b2569b538a9c57db20467fc8c1fa84838291"
WMT26_ROWS = 4897

# direction key -> (source language code, target language code, source name, target name). The target names are the ones the file's own `prompt_instruction` uses ("You are a professional German
# translator ...", checked by the unit test and agents/reward_checks/wmt26_checks.py); the source names are the English names of the codes (the base format names the source language).
DIRECTIONS = {
    "eng_deu": ("eng_Latn", "deu_Latn", "English", "German"),
    "eng_ces": ("eng_Latn", "ces_Latn", "English", "Czech"),
    "eng_jpn": ("eng_Latn", "jpn_Jpan", "English", "Japanese"),
    "eng_ekk": ("eng_Latn", "ekk_Latn", "English", "Estonian"),
    "eng_isl": ("eng_Latn", "isl_Latn", "English", "Icelandic"),
    "ces_deu": ("ces_Latn", "deu_Latn", "Czech", "German"),
    "ces_vie": ("ces_Latn", "vie_Latn", "Czech", "Vietnamese"),
    "zho_jpn": ("zho_Hans", "jpn_Jpan", "Chinese (Simplified)", "Japanese"),
}
TEXT_DOMAINS = ("edu", "factchecking", "news", "software", "social")      # social: only the documents without a screenshot; speech (an ASR transcript of a video) is left out
DOC_COUNTS = {"eng_deu": 24, "eng_ces": 24, "eng_jpn": 24, "eng_ekk": 24, "eng_isl": 24, "ces_deu": 201, "ces_vie": 201, "zho_jpn": 34}     # text-only documents with a human reference (checked at every load)
SHOT_MAX_SRC_CHARS = 2500       # base twin: a demonstration is a document of at most this many source characters (5 shots + the document + the answer fit a 16k window; checked in wmt26_checks.py)
SHOT_IDS = {                    # base twin: the held-out source documents (the last part of `doc_id`), in the order shown; rule + evidence in agents/reward_checks/wmt26_checks.py and the unit test
    **{k: ("116319514177552286", "independent.621716", "1-UI", "116358644026530377", "116264083474772144") for k in ("eng_deu", "eng_ces", "eng_jpn", "eng_ekk", "eng_isl")},
    **{k: ("116347734244780427", "24206", "116268860118205864", "ct24-cs.227736", "edu01897") for k in ("ces_deu", "ces_vie")},
    "zho_jpn": ("chinese.macao.34804", "jingji_guancha_bao-zh-01.54640", "chinese.macao.34742", "jingji_guancha_bao-zh-01.54637", "116254889552711997"),
}
CHAT_JOIN = "\n\n"              # chat twin: the file's `prompt_instruction` + CHAT_JOIN + the document, ONE user message (neither the task page nor the repo says how they are joined: OURS)
BASE_MAX_NEW_TOKENS = 4096      # the longest reference has 1,673 tokens (Qwen3.5 tokenizer, any reference); a degenerate answer is cut here
N_REFS = 2                      # refA, refPE


def wmt26_dir() -> Path:
    """<cache>/xdg/wmt26_genmt: $TITAN_EVAL_CACHE, else the parent of $HF_HOME (as agieval_dir)."""
    root = os.environ.get("TITAN_EVAL_CACHE") or (str(Path(os.environ["HF_HOME"]).parent) if os.environ.get("HF_HOME") else "")
    return Path(root or ".") / "xdg" / WMT26_FOLDER


def source_id(doc_id: str) -> str:
    """The source document of a doc_id (`WMT26_###_edu_###_ces_Latn_###_deu_Latn_###_edu00733` -> `edu00733`): the same across the target languages of one source language."""
    return doc_id.split("_###_")[-1]


@lru_cache(maxsize=None)
def _file_rows() -> tuple:
    path = wmt26_dir() / WMT26_FILE
    if not path.is_file():
        raise FileNotFoundError(f"{path}: the WMT26 file (wmt-conference/wmt26-general-mt @ {WMT26_COMMIT[:8]}) is not prepared; on the login node: titan-eval prepare wmt26")
    raw = path.read_bytes()
    got = hashlib.sha256(raw).hexdigest()
    if got != WMT26_SHA256 or len(raw) != WMT26_BYTES:
        raise ValueError(f"{path}: sha256 {got} ({len(raw)} bytes) is not the pinned {WMT26_SHA256} ({WMT26_BYTES}) (wmt-conference/wmt26-general-mt @ {WMT26_COMMIT})")
    rows = tuple(json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip())
    if len(rows) != WMT26_ROWS:
        raise ValueError(f"{path}: {len(rows)} documents, the pinned file has {WMT26_ROWS}")
    return rows


def eligible(row: dict, direction: str) -> bool:
    """A document of the task: this direction, a text-only domain, no video, no screenshot, at least one human reference."""
    src, tgt, _, _ = DIRECTIONS[direction]
    return (row["src_lang"], row["tgt_lang"]) == (src, tgt) and row["domain"] in TEXT_DOMAINS and row["screenshot"] is None and row["video"] is None and bool(row["refs"])


def load_wmt26(direction: str):
    """The text-only documents with human references of one direction as a DatasetDict with ONE split, `train` (the evaluated one). Only the fields the tasks read are kept."""
    from datasets import Dataset, DatasetDict

    if direction not in DIRECTIONS:
        raise KeyError(f"WMT26 direction {direction!r}: known {sorted(DIRECTIONS)}")
    keep = []
    for r in _file_rows():
        if eligible(r, direction):
            keep.append({"doc_id": r["doc_id"], "sid": source_id(r["doc_id"]), "domain": r["domain"], "src_text": r["src_text"], "refA": r["refs"].get("refA"), "refPE": r["refs"].get("refPE"),
                         "prompt_instruction": r["prompt_instruction"]})
    if len(keep) != DOC_COUNTS[direction]:
        raise ValueError(f"WMT26 {direction}: {len(keep)} documents, the pinned file has {DOC_COUNTS[direction]}")
    return DatasetDict({"train": Dataset.from_list(keep)})


def references(line) -> list[str]:
    """The human references of a document that exist, refA first (the file has refA, refPE or both)."""
    return [line[k] for k in ("refA", "refPE") if line.get(k) and str(line[k]).strip()]


def _check_row(line, need_instruction: bool = False) -> list[str]:
    for key in ("doc_id", "domain", "src_text") + (("prompt_instruction",) if need_instruction else ()):
        if not line.get(key) or not str(line[key]).strip():
            raise ValueError(f"WMT26 document without {key!r}: {line}")
    refs = references(line)
    if not refs:
        raise ValueError(f"WMT26 document {line['doc_id']}: no human reference")
    return refs


def _specific(line, direction: str, refs: list[str]) -> dict:
    src, tgt, _, _ = DIRECTIONS[direction]
    return {
        "question": line["src_text"],
        "gold": refs[0],
        "refs": {k: line[k] for k in ("refA", "refPE") if line.get(k) and str(line[k]).strip()},
        "lp": f"{src}-{tgt}",
        "domain": line["domain"],
        "doc_id": line["doc_id"],
        "n_lines": len(line["src_text"].split("\n")),
    }


def chat_prompt(line, task_name: str = None, *, direction: str):
    refs = _check_row(line, need_instruction=True)
    query = f"{line['prompt_instruction']}{CHAT_JOIN}{line['src_text']}"          # the official per-document instruction as the file gives it, then the document raw
    return Doc(task_name=task_name, query=query, choices=list(refs), gold_index=list(range(len(refs))), specific=_specific(line, direction, refs))


def base_prompt(line, task_name: str = None, *, direction: str):
    refs = _check_row(line)
    if line.get("sid", source_id(line["doc_id"])) in SHOT_IDS[direction] and not line.get("__few_shots"):
        return None                  # held out: a demonstration only
    _, _, src_name, tgt_name = DIRECTIONS[direction]
    # the golds carry the leading space that follows "phrase:" in a demonstration (query + gold); chrF ignores whitespace
    return Doc(task_name=task_name, query=f"{src_name} phrase: {line['src_text']}\n{tgt_name} phrase:", choices=[" " + r for r in refs], gold_index=list(range(len(refs))), specific=_specific(line, direction, refs))


# ---- the metric -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def _lines(text: str) -> list[str]:
    return [x.strip() for x in str(text).strip().split("\n") if x.strip()]


def score_units(pred, golds) -> tuple[list[tuple[str, list[str]]], bool]:
    """The scored units of one document: ([(hypothesis, [reference per stream])], aligned). Aligned = the answer (empty lines dropped) has as many lines as every reference: one unit per line;
    otherwise ONE unit, the whole answer against the whole references. The references are padded to N_REFS streams by repeating the last (sacrebleu takes the better reference per unit, so a
    repeated reference changes nothing)."""
    golds = [str(g).strip() for g in as_list(golds)]
    if not 1 <= len(golds) <= N_REFS:
        raise ValueError(f"WMT26 document with {len(golds)} references (1 or {N_REFS} expected)")
    hyp_lines = _lines(pred)
    gold_lines = [_lines(g) for g in golds]
    padded = golds + [golds[-1]] * (N_REFS - len(golds))
    padded_lines = gold_lines + [gold_lines[-1]] * (N_REFS - len(golds))
    if hyp_lines and all(len(g) == len(hyp_lines) for g in gold_lines):
        return [(hyp_lines[i], [g[i] for g in padded_lines]) for i in range(len(hyp_lines))], True
    return [(str(pred).strip(), padded)], False


class ChrFAligned(CorpusLevelComputation):
    """Corpus chrF (sacrebleu `CHRF()` defaults: char_order 6, word_order 0, beta 2: "chrF", not chrF++) of one direction over the units of `score_units` (the first prediction of every
    document; the better of refA / refPE per unit); 0..100."""

    def compute_corpus(self, items) -> float:
        import sacrebleu

        hyps, streams = [], [[] for _ in range(N_REFS)]
        for item in items:
            units, _ = score_units(as_list(item.preds)[0], item.golds)
            for hyp, refs in units:
                hyps.append(hyp)
                for k in range(N_REFS):
                    streams[k].append(refs[k])
        return float(sacrebleu.CHRF().corpus_score(hypotheses=hyps, references=streams).score)


class LinesKept(CorpusLevelComputation):
    """The share (0..100) of the documents whose answer kept the line structure of the references (so that chrF could be computed per line)."""

    def compute_corpus(self, items) -> float:
        flags = [score_units(as_list(item.preds)[0], item.golds)[1] for item in items]
        return 100.0 * sum(flags) / len(flags) if flags else 0.0


def chrf_metric() -> CorpusLevelMetric:
    return CorpusLevelMetric(metric_name="chrf", sample_level_fn=GenerativePreparator(), category=SamplingMethod.GENERATIVE, corpus_level_fn=ChrFAligned(), higher_is_better=True)


def lines_kept_metric() -> CorpusLevelMetric:
    return CorpusLevelMetric(metric_name="lines_kept", sample_level_fn=GenerativePreparator(), category=SamplingMethod.GENERATIVE, corpus_level_fn=LinesKept(), higher_is_better=True)


def shot_rows(direction: str) -> list[dict]:
    """The held-out documents in the order shown (fails when one is missing)."""
    by_sid = {r["sid"]: r for r in load_wmt26(direction)["train"]}
    return [dict(by_sid[s]) for s in SHOT_IDS[direction]]


def shot_candidates(direction: str) -> list[dict]:
    """The documents a demonstration may be (the rule behind SHOT_IDS): at most SHOT_MAX_SRC_CHARS source characters."""
    return [dict(r) for r in load_wmt26(direction)["train"] if len(r["src_text"]) <= SHOT_MAX_SRC_CHARS]


def select_shot_ids(direction: str) -> tuple[str, ...]:
    cand = shot_candidates(direction)
    pos = select_shots([r["sid"] for r in cand], labels=[r["domain"] for r in cand], k=5)
    return tuple(cand[p]["sid"] for p in pos)


def _config(name, direction, prompt_function, **extra) -> LightevalTaskConfig:
    return LightevalTaskConfig(
        name=name,
        prompt_function=partial(prompt_function, direction=direction),
        hf_repo=WMT26_REPO,
        hf_subset=direction,
        hf_revision=WMT26_COMMIT,
        hf_avail_splits=["train"],
        evaluation_splits=["train"],
        metrics=[chrf_metric(), lines_kept_metric()],
        version=0,
        **extra,
    )


TASKS_TABLE = [
    _config(f"wmt26_chat:{d}", d, chat_prompt, few_shots_split=None, few_shots_select=None, generation_size=BUDGET, stop_sequence=[]) for d in DIRECTIONS
] + [
    _config(f"wmt26_base:{d}", d, base_prompt, few_shots_rows=partial(shot_rows, d), few_shots_select="sequential", generation_size=BASE_MAX_NEW_TOKENS,
            stop_sequence=[f"\n{DIRECTIONS[d][2]} phrase:"])
    for d in DIRECTIONS
]
