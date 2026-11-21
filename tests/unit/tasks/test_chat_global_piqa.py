"""Tests of the Global PIQA chat task (tasks/tasks/chat_global_piqa.py) and its readers (metrics/chat_metrics.py piqa_official_letter, chat_piqa_metric).

Plain functions: run with pytest, or `python tests/unit/tasks/test_chat_global_piqa.py`. No dataset is read: the prompt is compared with the harness template rendered
independently, the reader with hand-made replies (the official strict_match regex of lm-evaluation-harness `global_piqa/nonparallel_generation/_template`).
"""

import re

from lighteval.metrics.chat_metrics import anchored_letter, chat_piqa_metric, piqa_official_letter
from lighteval.models.model_output import ModelResponse
from lighteval.tasks.multilingual.tasks import global_piqa as base
from lighteval.tasks.requests import Doc
from lighteval.tasks.tasks import chat_global_piqa as cgp
from lighteval.tasks.tasks.chat_evals import BUDGET


# The harness' doc_to_text (yaml, double-quoted: \n are newlines, \" a quote), the {{field}} placeholders replaced here by a plain regex
HARNESS_TEMPLATE = ("Given the following situation, which option is more likely to be correct?\n\nSituation:\n{{prompt}} ...\n\nOption A: {{solution0}}\n\nOption B: {{solution1}}"
                    "\n\nYour response should end with \"The best answer is: [answer_letter]\" where [answer_letter] is one of A or B.")
HARNESS_REGEX = r'[Tt]he (?:[Bb]est [Aa]nswer|[Ff]inal [Aa]nswer|[Aa]nswer)[^A-B]*([A-B])|[Aa]nswer\s*:[^A-B]*([A-B])|\\boxed\{([A-B])\}'      # the yaml's single-quoted string
LINE = {"prompt": "Someone drops a glass on a stone floor.", "solution0": "It breaks.", "solution1": "It sings.", "label": "0", "language": "eng_latn"}


def _render_harness(line) -> str:
    return re.sub(r"\{\{(\w+)\}\}", lambda m: str(line[m.group(1)]), HARNESS_TEMPLATE)


def _resp(*texts):
    return ModelResponse(text=list(texts), text_post_processed=list(texts))


def _doc(gold: int = 0) -> Doc:
    return Doc(query="q", choices=["A", "B"], gold_index=gold, task_name="t")


def _score(doc, text):
    return chat_piqa_metric(1).sample_level_fn.compute(doc, _resp(text))


def test_prompt_is_the_harness_template_character_for_character():
    d = cgp.global_piqa_chat_prompt(LINE, "global_piqa_chat:eng_latn")
    assert d.query == _render_harness(LINE)
    assert d.query.startswith("Given the following situation, which option is more likely to be correct?\n\nSituation:\n") and "\n\nOption A: It breaks.\n\nOption B: It sings.\n\n" in d.query
    assert d.query.endswith('where [answer_letter] is one of A or B.') and d.choices == ["A", "B"] and d.gold_index == 0 and d.specific["language"] == "eng_latn"
    assert cgp.global_piqa_chat_prompt({**LINE, "label": 1}, "t").gold_index == 1
    braces = cgp.global_piqa_chat_prompt({**LINE, "prompt": "{prompt} {0} }{"}, "t")
    assert "{prompt} {0} }{ ..." in braces.query, "braces in the data are text, not format fields"


def test_the_official_regex_in_the_fork_is_the_harness_regex():
    import lighteval.metrics.chat_metrics as cm
    assert cm._PIQA_OFFICIAL.pattern == HARNESS_REGEX


def test_official_reader_cases():
    f = piqa_official_letter
    assert f("The best answer is: A") == "A" and f("Reasoning...\n\nThe best answer is: B") == "B"
    assert f("The best answer is: **B**") == "B" and f("The best answer is: (A)") == "A" and f("the best answer is B") == "B"
    assert f("The final answer is A.") == "A" and f("Answer: B") == "B" and f("answer : A") == "A" and f("\\boxed{B}") == "B"
    assert f("The best answer is: Option B") == "B", "the harness skips anything that is not a capital A / B between the anchor and the letter"
    assert f("The best answer is: A. Actually no. The best answer is: B") == "B", "the LAST match is the answer (group_select -1)"
    assert f("The best answer is: a") is None and f("no anchor, only B") is None and f("") is None and f(None) is None, "a lower-case letter is not read; no anchor = no answer"
    assert f("Maybe \\boxed{A} first, but the best answer is: B") == "B"


def test_official_reader_known_weaknesses_are_measured_not_hidden():
    # the diagnostics exist because the official reader credits these (agents/reward_checks/multiple_choice.md: hedges, the prompt's own template)
    hedge = "The best answer is: A or B"
    assert piqa_official_letter(hedge) == "A" and anchored_letter(hedge, 2) is None
    echo = 'Your response should end with "The best answer is: [answer_letter]" where [answer_letter] is one of A or B.'
    assert piqa_official_letter(echo) == "A" and anchored_letter(echo, 2) is None, "an echo of the instruction is read as A by the official regex"
    assert _score(_doc(0), echo)["acc"] == 1.0 and _score(_doc(0), echo)["acc_anchored"] == 0.0
    assert _score(_doc(1), echo)["acc"] == 0.0 and _score(_doc(0), hedge)["acc_anchored"] == 0.0 and _score(_doc(1), hedge)["acc"] == 0.0


def test_metric_names_and_think_handling():
    m = chat_piqa_metric(1)
    assert m.metric_name[:3] == ["acc", "acc_anchored", "acc_unanchored"] and m.sample_level_fn.primary == "acc" and m.sample_level_fn.num_samples() == 1
    r = _score(_doc(1), "<think>r</think>\n\nThe best answer is: B")
    assert r["acc"] == 1.0 and r["acc_anchored"] == 1.0 and r["acc_unanchored"] == 1.0
    w = _score(_doc(1), "<think>r</think>\n\nThe best answer is: A")
    assert w["acc"] == 0.0 and w["acc_anchored"] == 0.0
    assert _score(_doc(0), "")["acc"] == 0.0 and _score(_doc(0), "  \n")["acc_unanchored"] == 0.0
    unclosed = ModelResponse(text=["<think>the best answer is: A but I keep going"], text_post_processed=[""])
    assert chat_piqa_metric(1).sample_level_fn.compute(_doc(0), unclosed)["acc"] == 0.0, "an unclosed think block is no answer"
    # no anchor at all: only the diagnostic reads a bare letter
    bare = _score(_doc(1), "B")
    assert bare["acc"] == 0.0 and bare["acc_anchored"] == 0.0 and bare["acc_unanchored"] == 1.0


def test_task_table_is_the_136_configs_of_the_base_task_with_its_pins():
    names = [t.name for t in cgp.TASKS_TABLE]
    assert len(names) == 136 and len(set(names)) == 136 and names == [f"global_piqa_chat:{c}" for c in base._CONFIGS]
    assert "global_piqa_chat:eng_latn" in names, "English is kept: no PIQA chat task runs elsewhere"
    for t in cgp.TASKS_TABLE:
        cfg = t.name.split(":", 1)[1]
        assert t.hf_repo == "mrlbenchmarks/global-piqa-nonparallel" and t.hf_subset == cfg and t.hf_revision == base._REVISION == "7394a871c9257746234b2f189bc585734862aa18"
        assert list(t.evaluation_splits) == ["test"] and t.generation_size == BUDGET and list(t.stop_sequence or []) == [] and t.few_shots_split is None and t.hf_filter is None


def test_row_key_is_stable_and_row_specific():
    k = cgp.global_piqa_row_key(LINE)
    assert k == cgp.global_piqa_row_key(dict(LINE)) and cgp.global_piqa_row_key({**LINE, "label": "1"}) != k and cgp.global_piqa_row_key({**LINE, "solution1": "It hums."}) != k


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
