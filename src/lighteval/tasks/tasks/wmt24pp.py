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
WMT24++ (English -> 55 languages and dialects), chat twin and base twin (titan_eval, owner 11-20)

dataset:
google/wmt24pp

abstract:
The 998 English source segments of WMT24++ (arXiv 2502.12404: news, social, speech, literary) translated into 55 target languages / dialects; one HF config per pair
(`en-de_DE`, split `train`). Reference = `target`, the human POST-EDIT (the dataset card: "We recommend using the post-edit as the default reference"). The 38 segments with
`is_bad_source` (HTML, URLs, emoji; incl. the canary row; the same 38 in every pair) are dropped, as the paper and the card recommend: 960 scored segments per pair (the
NeMo Skills preparation script does NOT drop them).
  wmt24pp_chat:<pair>  the user message is the NeMo Skills prompt `multilingual/segment-translation` ("Translate the following segment into {target_lang_name}, without
                       additional explanation.\\n\\n{source}"; target_lang_name = langcodes `Language.get("de_DE").display_name()` = "German (Germany)"), the prompt of the Nemotron 3
                       Nano / Super evaluation (WMT24++ en->xx through Nemo Skills); chat template, thinking switch and sampling from the run's model settings; scored text = after the
                       LAST </think>. Metric here: corpus chrF per pair (sacrebleu, the default CHRF: character 6-grams, beta 2, no word n-grams); the published numbers of the 2026 cards
                       are XCOMET-XXL, which needs a scoring stage that is NOT built (gated model + package: see configs/tasks/lighteval/wmt24pp_chat.yaml). `Doc.specific` carries
                       `question` = the source and `gold` = the reference, so that such a stage reads the stored answers with titan_eval's judge-stage records.
  wmt24pp_base:<pair>  5-shot, plain text, no chat template (the pre-trained protocol of the Gemma 3 report: Table 19 "WMT24++, CHaRacter-level F-score, sampling, 5-shot"; the report
                       gives neither the prompt format, nor the source of the shots, nor the decoding temperature: the choices below are OURS and open for the owner): the format of the
                       fork's own WMT base tasks (sacrebleu.py: "English phrase: {src}\\n{Language} phrase:{ target}"), the shots = 5 held-out segments, the SAME segments for every
                       pair (the sources are identical across pairs; chosen by heldout_shots.select_shots over the 960 good segments, one per domain first), shown in a fixed order and
                       NOT scored (955 scored segments per pair), greedy decoding, stop at the next "English phrase:".

languages:
english (source); 55 target languages / dialects

tags:
translation, multilingual, chat, base

paper:
https://arxiv.org/abs/2502.12404
"""

import logging
from functools import partial

from langcodes import Language

from lighteval.metrics.metrics_corpus import CorpusLevelComputation
from lighteval.metrics.sample_preparator import GenerativePreparator
from lighteval.metrics.utils.metric_utils import CorpusLevelMetric
from lighteval.tasks.lighteval_task import LightevalTaskConfig
from lighteval.tasks.requests import Doc, SamplingMethod
from lighteval.tasks.tasks.chat_evals import BUDGET
from lighteval.tasks.tasks.heldout_shots import rows_by_key
from lighteval.utils.utils import as_list


logger = logging.getLogger(__name__)

REPO, REVISION = "google/wmt24pp", "fd7405c06494bc66a57b25f55d217a72f96e60dc"       # Apache-2.0 (card), 55 jsonl files x 998 rows, split `train` of each config `en-<xx_XX>`
PAIRS = (
    "ar_EG", "ar_SA", "bg_BG", "bn_IN", "ca_ES", "cs_CZ", "da_DK", "de_DE", "el_GR", "es_MX", "et_EE", "fa_IR", "fi_FI", "fil_PH", "fr_CA", "fr_FR", "gu_IN", "he_IL", "hi_IN", "hr_HR", "hu_HU",
    "id_ID", "is_IS", "it_IT", "ja_JP", "kn_IN", "ko_KR", "lt_LT", "lv_LV", "ml_IN", "mr_IN", "nl_NL", "no_NO", "pa_IN", "pl_PL", "pt_BR", "pt_PT", "ro_RO", "ru_RU", "sk_SK", "sl_SI", "sr_RS", "sv_SE",
    "sw_KE", "sw_TZ", "ta_IN", "te_IN", "th_TH", "tr_TR", "uk_UA", "ur_PK", "vi_VN", "zh_CN", "zh_TW", "zu_ZA",
)       # = LANGUAGE_PAIRS of the dataset card without the "en-" prefix (checked by the tests)
SHOT_SEGMENT_IDS = (754, 925, 328, 47, 820)     # base twin: held out of every pair (speech, literary, social, news, literary), rule + evidence in agents/reward_checks/wmt24pp_checks.py
CHAT_PROMPT = "Translate the following segment into {target_lang_name}, without additional explanation.\n\n{source}"        # nemo_skills/prompt/config/multilingual/segment-translation.yaml
SHOT_STOP = ["\nEnglish phrase:"]
BASE_MAX_NEW_TOKENS = 2048      # the longest reference has 1,212 characters (Malayalam / Zulu need about 1 token per character)


def language_name(pair: str) -> str:
    """langcodes display name, as NeMo Skills' prepare.py (`Language.get(tgt_lang).display_name()`): "de_DE" -> "German (Germany)"."""
    return Language.get(pair).display_name()


def _check_row(line) -> None:
    for key in ("source", "target", "is_bad_source", "segment_id", "domain", "document_id"):
        if line.get(key) is None:
            raise ValueError(f"WMT24++ row without {key!r}: {line}")
    if not str(line["source"]).strip() or not str(line["target"]).strip():
        raise ValueError(f"WMT24++ segment {line['segment_id']}: empty source or reference")


def _specific(line, pair: str) -> dict:
    return {"question": line["source"], "gold": line["target"], "lp": f"en-{pair}", "domain": line["domain"], "document_id": line["document_id"], "segment_id": int(line["segment_id"])}


def chat_prompt(line, task_name: str = None, *, pair: str):
    _check_row(line)
    if line["is_bad_source"]:
        return None                  # the card / paper: removed from the evaluation (38 of 998, the canary row included)
    query = CHAT_PROMPT.format(target_lang_name=language_name(pair), source=line["source"])
    return Doc(task_name=task_name, query=query, choices=[line["target"]], gold_index=0, specific=_specific(line, pair))


def base_prompt(line, task_name: str = None, *, pair: str):
    _check_row(line)
    if line["is_bad_source"]:
        return None
    if int(line["segment_id"]) in SHOT_SEGMENT_IDS and not line.get("__few_shots"):
        return None                  # held out: a demonstration only
    name = language_name(pair)
    # the gold carries the leading space that follows "phrase:" in a demonstration (query + gold); chrF ignores whitespace
    return Doc(task_name=task_name, query=f"English phrase: {line['source']}\n{name} phrase:", choices=[" " + line["target"]], gold_index=0, specific=_specific(line, pair))


class ChrFCorpus(CorpusLevelComputation):
    """Corpus chrF of one pair (sacrebleu `CHRF()` defaults: char_order 6, word_order 0, beta 2: "chrF", not chrF++) over the first prediction of every item; 0..100."""

    def compute_corpus(self, items) -> float:
        import sacrebleu

        preds, refs = [], []
        for item in items:
            preds.append(str(as_list(item.preds)[0]))
            refs.append(str(as_list(item.golds)[0]).strip())
        return float(sacrebleu.CHRF().corpus_score(hypotheses=preds, references=[refs]).score)


def chrf_metric() -> CorpusLevelMetric:
    return CorpusLevelMetric(metric_name="chrf", sample_level_fn=GenerativePreparator(), category=SamplingMethod.GENERATIVE, corpus_level_fn=ChrFCorpus(), higher_is_better=True)


def shot_rows(pair: str) -> list[dict]:
    return rows_by_key(REPO, f"en-{pair}", "train", REVISION, lambda row: int(row["segment_id"]), SHOT_SEGMENT_IDS)


def _config(name, pair, prompt_function, **extra) -> LightevalTaskConfig:
    return LightevalTaskConfig(
        name=name,
        prompt_function=partial(prompt_function, pair=pair),
        hf_repo=REPO,
        hf_subset=f"en-{pair}",
        hf_revision=REVISION,
        hf_avail_splits=["train"],
        evaluation_splits=["train"],
        metrics=[chrf_metric()],
        version=0,
        **extra,
    )


TASKS_TABLE = [
    _config(f"wmt24pp_chat:{pair}", pair, chat_prompt, few_shots_split=None, few_shots_select=None, generation_size=BUDGET, stop_sequence=[]) for pair in PAIRS
] + [
    _config(f"wmt24pp_base:{pair}", pair, base_prompt, few_shots_rows=partial(shot_rows, pair), few_shots_select="sequential", generation_size=BASE_MAX_NEW_TOKENS, stop_sequence=SHOT_STOP)
    for pair in PAIRS
]
