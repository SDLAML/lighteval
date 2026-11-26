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

"""Metrics of the titan_eval chat evals (post-trained models: chat template, reasoning block, several samples per prompt).

One metric object scores ALL samples of a prompt (as many as the model returned: the task's own n, or the run's `num_samples`):
  <primary>   mean over the samples of the strict score (math: a `\\boxed{}` answer is required; multiple choice: an anchored
              "Answer: X" is required, `anchored_letter`)
  <second>    the lenient score of the same samples (math: the permissive extraction of `math_500`, an unboxed last expression
              counts; multiple choice: a stray letter anywhere counts), a DIAGNOSTIC number, never the headline
  pass@k      the unbiased estimator of Chen et al. 2021 over the primary scores, for k = 2, 4, 8, 16, 32 with k <= n
              (pass@1 is the primary itself); keys with k > n are simply not returned
The text scored is `model_response.final_text`, i.e. what follows the LAST `</think>` (an unclosed block gives "" under
`--strict-reasoning`); an empty text scores 0 without running the extractors. The samples are scored one by one through fresh
`ModelResponse(text=[sample])` objects (never `model_response[i]`, which drops `text_post_processed` and would score the reasoning).
"""

import copy
import logging
import re
from string import ascii_uppercase
from typing import Callable, Sequence

import numpy as np

from lighteval.metrics.dynamic_metrics import MultilingualExtractiveMatchMetric
from lighteval.metrics.metrics_sample import SampleLevelComputation, SamplingMetric
from lighteval.metrics.utils.extractive_match_utils import (
    ExprExtractionConfig,
    IndicesExtractionConfig,
    LatexExtractionConfig,
)
from lighteval.metrics.utils.metric_utils import SampleLevelMetricGrouping
from lighteval.models.model_output import ModelResponse
from lighteval.tasks.requests import Doc, SamplingMethod
from lighteval.utils.language import Language


logger = logging.getLogger(__name__)

PASS_KS = (2, 4, 8, 16, 32)


def unbiased_pass_at_k(n: int, c: int, k: int) -> float:
    """Chen et al. 2021: 1 - C(n - c, k) / C(n, k) (n samples, c of them correct)."""
    if n - c < k:
        return 1.0
    return float(1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1)))


def _math_extractor() -> MultilingualExtractiveMatchMetric:
    """The scorer of math_500 / math:gen (Metrics.expr_gold_metric): boxed answer first, then expressions; sympy / latex equivalence, precision 5."""
    return MultilingualExtractiveMatchMetric(
        language=Language.ENGLISH,
        fallback_mode="first_match",
        precision=5,
        gold_extraction_target=(ExprExtractionConfig(), LatexExtractionConfig(boxed_match_priority=0)),
        pred_extraction_target=(ExprExtractionConfig(), LatexExtractionConfig(boxed_match_priority=0)),
        aggregation_function=max,
    )


def _letters_extractor() -> MultilingualExtractiveMatchMetric:
    """The DIAGNOSTIC multiple-choice number: any letter at all counts (the upstream gpqa_instruct_metric, try_extract_without_anchor=True). Gold = the letter itself."""
    return MultilingualExtractiveMatchMetric(
        language=Language.ENGLISH,
        gold_extraction_target=[IndicesExtractionConfig(prefix_for_extraction="NativeLetters", try_extract_without_anchor=True)],
        pred_extraction_target=[IndicesExtractionConfig(prefix_for_extraction="NativeLetters", try_extract_without_anchor=True)],
        precision=6,
    )


# The anchored answer: the word "answer" (any case) followed by a colon and/or "is" (at least one of the two), optional markdown / brackets / "$" / \boxed{} \text{} around ONE
# capital letter A-J. Matches "Answer: C", "**Answer:** C", "Answer: $C$", "Answer: \boxed{C}", "Answer:C", "Answer: (C) text", "The answer is (C).", "Therefore, the answer
# is C", "Final answer: C"; not a bare letter, not "Option C is correct", not "answer: c" (the prompt asks for the capital letter), not "the answer I gave" (no colon / "is":
# "I" would be option I of a 10-option question). The LAST match of the text is the model's answer. A HEDGE is no answer: a second letter joined by or / and / "/" / "," / "&"
# right after the first ("Answer: B or C", "Answer: C, A", "\boxed{B \text{ or } C}") gives None, so naming the gold letter first never earns credit
# (agents/reward_checks/multiple_choice.md). (The lighteval anchored extractor misses "$C$", "\boxed{C}", "Answer:C" and "Answer: C) text" -- probed 11-13 -- and credits a
# later line that starts with a letter.)
_ANSWER = re.compile(
    r"(?i:\banswer\b)[ \t]*(?:\*\*)?[ \t]*(?:(?i:is)\b[ \t]*[:\uff1a]?|[:\uff1a])[ \t]*(?:\*\*)?[ \t]*[\(\[]?[ \t]*\$?[ \t]*"
    r"(?:\\(?:boxed|text|textbf|mathrm)\{)?[ \t]*[\(\[]?([A-J])(?![A-Za-z0-9])"
)
_HEDGE = re.compile(r"[ \t]*[\)\]\}\$\*]*[ \t]*(?:/|,|&|(?:\\text\{[ \t]*)?\b(?:or|and)\b(?:[ \t]*\})?)[ \t]*[\(\[]?\$?[ \t]*[A-J](?![A-Za-z0-9])")


def normalize_response(response: str) -> str:
    """Remove the markdown and LaTeX markup that hides an "Answer: X" line, exactly as OpenAI simple-evals does before it matches the answer: `normalize_response` in
    github.com/openai/simple-evals `common.py` (l.355-376; `mmlu_eval.py` l.106 calls it on the response before the answer regex is matched). "**Answer:** **B**" and "Answer: \\(\\boxed{I}\\)"
    become " Answer:  B " and "Answer: I\\)". The ONE change to the simple-evals code: a bold marker `**` becomes a space, not nothing, so that "text**Answer: D**" keeps the word boundary
    before "Answer" (nothing is glued to the previous word; 1 of 196,588 stored MMMLU answers, "...non-ASCII word**Answer: D**", was lost with the plain removal). Used by `anchored_letter`
    and by the BBH letter reader (chat_reasoning._bbh_letter) (A2, owner 11-16)."""
    return (
        response.replace("**", " ")
        .replace("$\\boxed{", "")
        .replace("}$", "")
        .replace("\\$", "")
        .replace("$\\text{", "")
        .replace("$", "")
        .replace("\\mathrm{", "")
        .replace("\\{", "")
        .replace("\\text", "")
        .replace("\\(", "")
        .replace("\\mathbf{", "")
        .replace("{", "")
        .replace("\\boxed", "")
    )


# The localised "Answer" words of OpenAI simple-evals `common.MULTILINGUAL_ANSWER_REGEXES` (the reader of the official MMMLU eval, `mmlu_eval.py`), with their option letters (Arabic / Bengali / fullwidth
# letters are mapped to A-D as `normalize_extracted_answer` does). Opt-in (`localized=True`, the MMMLU task only): the English prompt asks for "Answer: X" but a weak model answers in the language
# of the question ("Antwort: B", "答案：C", "Réponse : D"): 1.7 % of the stored Qwen3.5-2B no-think MMMLU samples (+0.2 pt of accuracy).
_LOCAL_WORDS = [
    "উত্তর", "उत्तर", "উত্তরঃ", "Antwort", "답변", "정답", "답", "答案", "答", "答复", "答曰", "الإجابة", "الجواب", "إجابة", "الإجابة النهائية", "الإجابة الصحيحة", "الإجابة الصحيحة هي",
    "الإجابة هي", "الجواب النهائي", "Respuesta", "Risposta", "答え", "回答", "解答", "Jawaban", "Réponse", "Resposta", "Jibu", "Idahun", "Ìdáhùn", "Idáhùn", "Àmọ̀nà", "Àdáhùn", "Ànúgọ", "Àṣàyàn",
]
_ANSWER_LOCAL = re.compile(
    r"(?i:" + "|".join(re.escape(w) for w in sorted(_LOCAL_WORDS, key=len, reverse=True)) + r")[ \t]*[:\uff1a]?[ \t]*(?:\*\*)?[ \t]*[\(\[]?[ \t]*([A-D\u0623\u0628\u062c\u062f\u0985\u09ac\u09a1\u09a2\uff21-\uff24])(?![A-Za-z0-9])"
)
_LOCAL_LETTER = {"\u0623": "A", "\u0628": "B", "\u062c": "C", "\u062f": "D", "\u0985": "A", "\u09ac": "B", "\u09a1": "C", "\u09a2": "D", "\uff21": "A", "\uff22": "B", "\uff23": "C", "\uff24": "D"}

# MMLU-ProX (owner 11-26 "both make sense to me"; `localized="prox"`, the mmlu_prox_chat / mmlu_prox_lite_chat tasks): the same rule with the benchmark's OWN word for "Answer" in each of its
# 28 non-English languages added to simple-evals' words: element 2 ("<Answer>: Let's think step by step.") of every language of the MMLU-ProX authors' templates, lm-evaluation-harness
# lm_eval/tasks/mmlu_prox/lang_libs.py @ d6de8164 (26 words: hi / mr / ne share उत्तर), and the option letters A-J (up to 10 options; fullwidth Ａ-Ｊ as simple-evals maps fullwidth A-D).
# Stored Nemotron-3-Nano MMLU-ProX-Lite (review 11-26): 8,523 of 14,987 answers end "Antwort: H" / "Réponse : X" / "解答：X" (acc 0.184, any-letter 0.562, card 59.5).
_PROX_WORDS = ['回答', '答案', '답변', 'Réponse', 'Antwort', 'Respuesta', 'Resposta', 'Impendulo', 'Jibu', 'Tontu', 'Ìdáhùn', 'คำตอบ', 'الإجابة', 'उत्तर', 'উত্তর', 'Antwoord', 'సమాధానం', 'جواب', 'Ответ', 'Jawaban', 'Trả lời', 'Odpověď', 'Válasz', 'Risposta', 'Odgovor', 'Відповідь']
_ANSWER_LOCAL_PROX = re.compile(
    r"(?i:" + "|".join(re.escape(w) for w in sorted(set(_LOCAL_WORDS) | set(_PROX_WORDS), key=len, reverse=True)) + r")[ \t]*[:\uff1a]?[ \t]*(?:\*\*)?[ \t]*[\(\[]?[ \t]*"
    r"([A-J\u0623\u0628\u062c\u062f\u0985\u09ac\u09a1\u09a2\uff21-\uff2a])(?![A-Za-z0-9])"
)
_LOCAL_LETTER_PROX = {**_LOCAL_LETTER, **{chr(0xFF21 + i): "ABCDEFGHIJ"[i] for i in range(10)}}


def anchored_letter(pred: str, n_options: int, localized: bool | str = False) -> str | None:
    """The letter of the LAST anchored answer in `pred` ("Answer: X" and its variants, see _ANSWER), None when there is none, when it is a hedge (a second letter
    follows it, see _HEDGE) or when it is not one of the n options. The text is first normalised as simple-evals does (`normalize_response`: bold markers, `$`, `\\(`,
    `\\boxed`, `\\text`, `{` removed), so "**Answer:** **B**" and "Answer: \\(\\boxed{I}\\)" are read; the last-match and the hedge rule are applied to the normalised text."""
    pred = normalize_response(pred)
    found = [(m.start(), None if _HEDGE.match(pred, m.end()) else m.group(1)) for m in _ANSWER.finditer(pred)]
    if localized:       # `Answer:` and the localised words are one family: the LAST anchor of either kind is the answer (True: MMMLU, simple-evals words, A-D; "prox": MMLU-ProX)
        rx, letters = (_ANSWER_LOCAL_PROX, _LOCAL_LETTER_PROX) if localized == "prox" else (_ANSWER_LOCAL, _LOCAL_LETTER)
        found += [(m.start(), None if _HEDGE.match(pred, m.end()) else letters.get(m.group(1), m.group(1))) for m in rx.finditer(pred)]
    last = max(found, key=lambda t: t[0])[1] if found else None
    if last is None or ascii_uppercase.index(last) >= n_options:
        return None
    return last


def _drop_percent(text: str) -> str:
    """Remove percent signs ("\\%", "%"), as hendrycks/math `strip_string` does before comparing answers."""
    return text.replace("\\%", "").replace("%", "")


# Digit groups written with a thin-space escape inside a number: 6\,753, 27\;648, 1\ 000. math-verify reads `6{,}753` and `6,753` as 6753 but `6\,753` as 0 (stored omega_chat, think arm:
# "\boxed{6\,753}" for gold 6753 scored 0; 1 of 55,299 stored samples, review 11-16). Only an escape between a digit and exactly three digits is removed, so a list such as `1\,2` is untouched.
_DIGIT_GROUP_SPACE = re.compile(r"(?<=\d)(?:\\[,;:!]|\\ )(?=\d{3}(?!\d))")


def _math_scores(extractor: MultilingualExtractiveMatchMetric) -> Callable[[Doc, str], dict[str, float]]:
    """One extraction per sample: lenient = the permissive score; strict = the same score when the text holds a \\boxed (the box has priority 0 in
    the extractor, so it is what gets compared), else 0 (exactly BoxedOnlyExtractiveMatchMetric, without its `model_response[i]` slicing)."""

    def score(doc: Doc, pred: str) -> dict[str, float]:
        if not pred or not pred.strip():
            return {"avg@n": 0.0, "avg@n_lenient": 0.0}
        # Percent signs are dropped on both sides, as the official MATH normaliser does (hendrycks/math `strip_string`, also Qwen2.5-Math
        # evaluation): math-verify reads "50\%" as 0.5, so "\boxed{50\%}" scored 0 against gold "50" (GSM8K) and even against gold "$50\%$".
        pred = _DIGIT_GROUP_SPACE.sub("", _drop_percent(pred))
        if any("%" in c for c in doc.choices):
            doc = copy.copy(doc)
            doc.choices = [_drop_percent(c) for c in doc.choices]
        lenient = float(extractor.compute(doc, ModelResponse(text=[pred])))
        return {"avg@n": lenient if "\\boxed" in pred else 0.0, "avg@n_lenient": lenient}

    return score


def _choice_scores(unanchored: MultilingualExtractiveMatchMetric, localized: bool | str = False) -> Callable[[Doc, str], dict[str, float]]:
    def score(doc: Doc, pred: str) -> dict[str, float]:
        if not pred or not pred.strip():
            return {"acc": 0.0, "acc_unanchored": 0.0}
        gold = doc.choices[doc.gold_index if isinstance(doc.gold_index, int) else doc.gold_index[0]]
        a = 1.0 if anchored_letter(pred, len(doc.choices), localized) == gold else 0.0
        u = 1.0 if a == 1.0 else float(unanchored.compute(doc, ModelResponse(text=[pred])))     # an anchored hit is also an any-letter hit
        return {"acc": a, "acc_unanchored": u}

    return score


class ChatSamples(SamplingMetric, SampleLevelComputation):
    """Scores every sample of a prompt with `score(doc, text) -> {name: 0 or 1}` (names = `names`, the first one is the primary); see the module
    docstring. `n` is only the task's DEFAULT number of samples (what lighteval asks the model for unless the run sets `num_samples`)."""

    def __init__(self, n: int, score: Callable[[Doc, str], dict[str, float]], names: Sequence[str], ks: Sequence[int] = PASS_KS):
        super().__init__()
        self.n = n
        self.score = score
        self.names = tuple(names)
        self.primary = self.names[0]
        self.ks = tuple(ks)

    def compute(self, doc: Doc, model_response: ModelResponse, **kwargs) -> dict[str, float]:
        if len(doc.get_golds()) != 1:
            raise ValueError("ChatSamples needs exactly one gold")
        preds = list(model_response.final_text)
        if not preds:
            raise ValueError("no completion in the model response")
        per = [self.score(doc, p) for p in preds]
        out: dict[str, float] = {name: float(np.mean([s[name] for s in per])) for name in self.names}
        n, c = len(preds), int(sum(1 for s in per if s[self.primary] == 1.0))
        for k in self.ks:
            if k <= n:
                out[f"pass@{k}"] = unbiased_pass_at_k(n, c, k)
        return out

    def num_samples(self) -> int:
        return self.n


def _grouping(n: int, score: Callable[[Doc, str], dict[str, float]], names: Sequence[str]) -> SampleLevelMetricGrouping:
    all_names = list(names) + [f"pass@{k}" for k in PASS_KS]
    return SampleLevelMetricGrouping(
        metric_name=all_names,
        sample_level_fn=ChatSamples(n, score, names),
        category=SamplingMethod.GENERATIVE,
        corpus_level_fn={name: np.mean for name in all_names},
        higher_is_better={name: True for name in all_names},
    )


def chat_math_metric(n: int) -> SampleLevelMetricGrouping:
    """avg@n (strict: needs a \\boxed answer), avg@n_lenient (the permissive extraction), pass@k over the strict scores. n = default samples."""
    return _grouping(n, _math_scores(_math_extractor()), ("avg@n", "avg@n_lenient"))


# Global PIQA, generation protocol of the paper (arXiv 2510.24081, section 5.1 / Appendix G, Figure 8), as implemented in EleutherAI/lm-evaluation-harness
# `lm_eval/tasks/global_piqa/nonparallel_generation/_template` (commit f8594275c0ba, "update global piqa (#3816)", 2026-06-02): the reply is read with the template's
# `strict_match` regex, group_select -1 (the LAST match of the reply; take_first), and the extracted letter is compared with the gold letter by exact match (ignore_case, ignore_punctuation).
# Copied verbatim (the three alternatives: "The best / final answer ...", "answer: ...", "\\boxed{X}"; `[^A-B]*` lets anything but a capital A or B stand between the anchor and the letter).
_PIQA_OFFICIAL = re.compile(r"[Tt]he (?:[Bb]est [Aa]nswer|[Ff]inal [Aa]nswer|[Aa]nswer)[^A-B]*([A-B])|[Aa]nswer\s*:[^A-B]*([A-B])|\\boxed\{([A-B])\}")


def piqa_official_letter(pred: str) -> str | None:
    """The letter the official Global PIQA reader takes from a reply: the first non-empty group of the LAST regex match, None when there is no match (the harness' fallback "[invalid]" is never a letter)."""
    matches = _PIQA_OFFICIAL.findall(pred or "")
    if not matches:
        return None
    return next((g for g in matches[-1] if g), None)


def _piqa_scores(unanchored: MultilingualExtractiveMatchMetric) -> Callable[[Doc, str], dict[str, float]]:
    def score(doc: Doc, pred: str) -> dict[str, float]:
        if not pred or not pred.strip():
            return {"acc": 0.0, "acc_anchored": 0.0, "acc_unanchored": 0.0}
        gold = doc.choices[doc.gold_index if isinstance(doc.gold_index, int) else doc.gold_index[0]]
        off = 1.0 if piqa_official_letter(pred) == gold else 0.0
        anch = 1.0 if anchored_letter(pred, len(doc.choices)) == gold else 0.0       # the reader of the other chat letter tasks (hedge = no answer, last anchored line)
        u = 1.0 if (off == 1.0 or anch == 1.0) else float(unanchored.compute(doc, ModelResponse(text=[pred])))
        return {"acc": off, "acc_anchored": anch, "acc_unanchored": u}

    return score


def chat_piqa_metric(n: int) -> SampleLevelMetricGrouping:
    """Global PIQA chat: acc (the paper's / harness' official reader, `piqa_official_letter`; the headline), acc_anchored (the anchored reader of the other chat letter tasks:
    a hedge such as "A or B" is no answer; diagnostic), acc_unanchored (any letter; diagnostic), pass@k over `acc`. n = default samples."""
    s = _piqa_scores(_letters_extractor())
    return _grouping(n, s, ("acc", "acc_anchored", "acc_unanchored"))


def chat_choice_metric(n: int, localized: bool | str = False) -> SampleLevelMetricGrouping:
    """acc (anchored letter), acc_unanchored (any letter: diagnostic), pass@k over the anchored scores. n = default samples. `localized`: also read the localised answer words (True: MMMLU; "prox": MMLU-ProX, see _PROX_WORDS)."""
    return _grouping(n, _choice_scores(_letters_extractor(), localized), ("acc", "acc_unanchored"))
