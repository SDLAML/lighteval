"""Chat math extras (tasks/tasks/chat_math_extra.py): fusion_aya_math_chat (per language), gsm8k_chat, olympiadbench_chat, hmmt_feb_2025_chat.

Plain functions: run with pytest, or `python tests/unit/tasks/test_chat_math_extra.py`. No GPU, no dataset read: the tests use the task
definitions and the metric only.
"""

from lighteval.metrics.chat_metrics import chat_math_metric
from lighteval.models.model_output import ModelResponse
from lighteval.tasks.multilingual.tasks.fusion_aya_math import fusion_aya_gold
from lighteval.tasks.tasks import chat_math_extra as cme


def _cfg(name):
    return next(c for c in cme.TASKS_TABLE if c.name == name)


def _score(task_name, line, text):
    doc = _cfg(task_name).prompt_function(line, "t")
    resp = ModelResponse(text=[text], text_post_processed=[text])
    return chat_math_metric(4).sample_level_fn.compute(doc, resp)


def test_fusion_gold_wraps_only_bare_lists_and_tuples():
    assert fusion_aya_gold("1,3,9,11") == "$1,3,9,11$"
    assert fusion_aya_gold("(6,5)") == "$(6,5)$"
    assert fusion_aya_gold("864") == "864"
    assert fusion_aya_gold("4.25") == "4.25"
    assert fusion_aya_gold("$\\frac{4}{7}$") == "$\\frac{4}{7}$"


def test_fusion_chat_prompt_is_the_math_instruction_with_the_problem_in_its_language():
    line = {"question": "  Berechne $x$.  ", "answer": "5"}
    doc = _cfg("fusion_aya_math_chat:deu").prompt_function(line, "t")
    assert doc.query.endswith("Berechne $x$.") and "\\boxed{ANSWER}" in doc.query
    assert "Problem:" not in doc.query and "Solution:" not in doc.query and "Aufgabe" not in doc.query
    assert doc.choices == ["5"] and doc.gold_index == 0


def test_fusion_chat_scores_boxed_and_the_list_gold_as_a_set():
    line = {"question": "q", "answer": "1,3,9,11"}
    assert _score("fusion_aya_math_chat:eng", line, "so \\boxed{1, 11, 3, 9}")["avg@n"] == 1.0
    assert _score("fusion_aya_math_chat:eng", line, "the numbers are 1, 3, 9, 11")["avg@n"] == 0.0, "strict: no box, no credit"
    line = {"question": "q", "answer": "2400, 1350, 864"}
    assert _score("fusion_aya_math_chat:eng", line, "\\boxed{864}")["avg@n"] == 0.0, "the bare list is not its last number (version 1 rule)"


def test_fusion_chat_languages_revision_and_samples():
    names = [c.name for c in cme.TASKS_TABLE if c.name.startswith("fusion")]
    assert names == [f"fusion_aya_math_chat:{x}" for x in ("eng", "deu", "fra", "ukr")]
    assert all(c.hf_revision == "56c020a524e50e03df8b0cf7d4efbf8ae85a9d9c" for c in cme.TASKS_TABLE if c.name.startswith("fusion"))
    assert all(c.metrics[0].sample_level_fn.num_samples() == 4 for c in cme.TASKS_TABLE if c.name.startswith("fusion"))


def test_gsm8k_chat_gold_is_the_number_after_the_last_hash_marks():
    line = {"question": "How many?", "answer": "She has 1,200 + 34.\n#### 1,234"}
    doc = _cfg("gsm8k_chat").prompt_function(line, "t")
    assert doc.choices == ["1234"]
    assert _score("gsm8k_chat", line, "Total is 1234.\n\nTherefore, the final answer is: $\\boxed{1234}$.")["avg@n"] == 1.0
    assert _score("gsm8k_chat", line, "The total is 1234 people.")["avg@n"] == 0.0, "strict: a \\boxed answer is required"


def test_samples_per_prompt():
    assert _cfg("gsm8k_chat").metrics[0].sample_level_fn.num_samples() == 1
    assert _cfg("olympiadbench_chat").metrics[0].sample_level_fn.num_samples() == 4
    assert _cfg("hmmt_feb_2025_chat").metrics[0].sample_level_fn.num_samples() == 32
    assert _cfg("hmmt_nov_2025_chat").metrics[0].sample_level_fn.num_samples() == 32


def test_hmmt_nov_2025_chat_is_the_protocol_of_hmmt_feb_2026_chat():
    """owner 11-20: same prompt text, same scorer, same n and budget as hmmt_feb_2026_chat (tasks/chat_evals.py); only the dataset differs."""
    from lighteval.tasks.tasks import chat_evals

    nov = _cfg("hmmt_nov_2025_chat")
    feb = next(c for c in chat_evals.TASKS_TABLE if c.name == "hmmt_feb_2026_chat")
    assert (nov.hf_repo, nov.hf_revision, nov.hf_subset, list(nov.evaluation_splits)) == ("MathArena/hmmt_nov_2025", "118dbfb45c4c9467c672268ed55166642897aa46", "default", ["train"])
    assert (nov.generation_size, list(nov.stop_sequence), nov.version) == (feb.generation_size, list(feb.stop_sequence), feb.version) == (32768, [], 0)
    assert nov.metrics[0].metric_name == feb.metrics[0].metric_name == ["avg@n", "avg@n_lenient", "pass@2", "pass@4", "pass@8", "pass@16", "pass@32"]
    line = {"problem": "  Compute $1+1$.\n", "answer": "\\frac{1}{91}", "problem_idx": 3}
    d_nov, d_feb = nov.prompt_function(line, "t"), feb.prompt_function(line, "t")
    assert d_nov.query == d_feb.query == chat_evals.MATH_PROMPT.format(problem="Compute $1+1$.") and d_nov.query.endswith("Compute $1+1$.")
    assert d_nov.choices == d_feb.choices == ["$\\frac{1}{91}$"] and d_nov.gold_index == 0 and d_nov.instruction is None
    assert d_nov.specific == {"problem_idx": 3}
    assert _score("hmmt_nov_2025_chat", line, "so \\boxed{\\frac{1}{91}}")["avg@n"] == 1.0
    assert _score("hmmt_nov_2025_chat", line, "so \\boxed{1/91}")["avg@n"] == 1.0, "the same value in another form"
    assert _score("hmmt_nov_2025_chat", line, "so \\boxed{\\frac{1}{92}}")["avg@n"] == 0.0
    assert _score("hmmt_nov_2025_chat", line, "the answer is 1/91")["avg@n"] == 0.0, "strict: a \\boxed answer is required"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)


def test_percent_signs_are_dropped_as_the_official_math_normaliser_does():
    # generation review 11-14: gsm8k_chat id 772 answered "\boxed{50\%}" for gold 50 and scored 0 (math-verify reads 50\% as 0.5)
    line = {"question": "What percent?", "answer": "half\n#### 50"}
    assert _score("gsm8k_chat", line, "so the answer is \\boxed{50\\%}")["avg@n"] == 1.0
    assert _score("gsm8k_chat", line, "\\boxed{50%}")["avg@n"] == 1.0
    assert _score("gsm8k_chat", line, "\\boxed{51\\%}")["avg@n"] == 0.0
    assert _score("gsm8k_chat", line, "\\boxed{0.5}")["avg@n"] == 0.0, "50% is not read as 0.5"
    line = {"question": "q", "final_answer": ["$50\\%$"]}
    assert _score("olympiadbench_chat", line, "\\boxed{50\\%}")["avg@n"] == 1.0, "a percent gold matches its own form"
    assert _score("olympiadbench_chat", line, "\\boxed{50}")["avg@n"] == 1.0
