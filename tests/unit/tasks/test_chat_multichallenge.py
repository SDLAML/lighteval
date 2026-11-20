"""MultiChallenge chat task (tasks/tasks/chat_multichallenge.py): the doc carries the dataset's conversation unchanged, the judge fields are filled, malformed rows are errors.

Plain functions: run with pytest, or `python tests/unit/tasks/test_chat_multichallenge.py`. The test that reads the pinned dataset skips when it is not in the Hugging Face cache.
"""

import glob
import unittest

from lighteval.models.model_output import ModelResponse
from lighteval.tasks.prompt_manager import PromptManager
from lighteval.tasks.tasks import chat_multichallenge as mc


LINE = {
    "question_id": "q1",
    "axis": "INSTRUCTION_RETENTION",
    "conversation": [{"role": "user", "content": "Always answer in French."}, {"role": "assistant", "content": "D'accord."}, {"role": "user", "content": "What is 2+2?"}],
    "target_question": "Does the response answer in French?",
    "pass_criteria": "YES",
    "num_turns": 3,
}


def test_the_doc_carries_the_conversation_as_it_is_and_the_judge_fields():
    doc = mc.multichallenge_chat_prompt(LINE, "t")
    assert doc.specific["chat_messages"] == [{"role": "user", "content": "Always answer in French."}, {"role": "assistant", "content": "D'accord."}, {"role": "user", "content": "What is 2+2?"}]
    assert doc.query == "What is 2+2?" and doc.instruction is None
    assert doc.specific["question"] == "Does the response answer in French?" and doc.specific["gold"] == "YES"
    assert (doc.specific["axis"], doc.specific["question_id"], doc.specific["num_turns"]) == ("INSTRUCTION_RETENTION", "q1", 3)
    assert doc.choices == ["YES"] and doc.gold_index == 0


def test_a_dict_of_lists_conversation_is_the_same_conversation():
    as_dict = {"role": ["user", "assistant", "user"], "content": ["Always answer in French.", "D'accord.", "What is 2+2?"]}
    assert mc.multichallenge_messages(as_dict) == mc.multichallenge_messages(LINE["conversation"])


def test_the_prompt_manager_sends_exactly_the_conversation_without_a_system_message():
    doc = mc.multichallenge_chat_prompt(LINE, "t")
    assert PromptManager(True, None, None).prepare_prompt_api(doc) == doc.specific["chat_messages"]
    with_system = PromptManager(True, None, "SYS").prepare_prompt_api(doc)
    assert with_system[0] == {"role": "system", "content": "SYS"} and with_system[1:] == doc.specific["chat_messages"]


def _raises(**change):
    try:
        mc.multichallenge_chat_prompt({**LINE, **change}, "t")
    except ValueError:
        return True
    return False


def test_malformed_rows_are_errors_never_repaired():
    user, asst = {"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}
    assert _raises(conversation=[])
    assert _raises(conversation=[asst, user])                      # must start with the user
    assert _raises(conversation=[user, asst])                      # must end with the user
    assert _raises(conversation=[user, user, user])                # roles alternate
    assert _raises(conversation=[user, {"role": "assistant", "content": None}, user])
    assert _raises(pass_criteria="MAYBE") and _raises(pass_criteria="yes")
    assert _raises(axis="OTHER") and _raises(target_question="  ")


def test_the_answered_metric_and_the_task_definition():
    cfg = mc.TASKS_TABLE[0]
    assert cfg.name == "multichallenge_chat" and (cfg.hf_repo, cfg.hf_revision) == ("ScaleAI/MultiChallenge", "670fd81f270314d0f8f82b34fcfe2187fd28f699")
    assert list(cfg.evaluation_splits) == ["test"] and cfg.generation_size == 32768 and list(cfg.stop_sequence) == [] and cfg.version == 0
    assert cfg.metrics[0].metric_name == ["answered"]
    fn = cfg.metrics[0].sample_level_fn
    doc = mc.multichallenge_chat_prompt(LINE, "t")
    assert fn.compute(doc, ModelResponse(text=["Quatre."], text_post_processed=["Quatre."])) == {"answered": 1.0}
    assert fn.compute(doc, ModelResponse(text=["<think>no end"], text_post_processed=[""])) == {"answered": 0.0}, "an unclosed think block is an empty answer"


def test_every_row_of_the_pinned_release_is_a_valid_doc():
    import pandas as pd

    files = glob.glob("/e/scratch/trustllm-eu/wang55/titan_eval/.cache/huggingface/hub/datasets--ScaleAI--MultiChallenge/snapshots/670fd81f270314d0f8f82b34fcfe2187fd28f699/data/*.parquet")
    if not files:
        raise unittest.SkipTest("ScaleAI/MultiChallenge not cached")
    rows = pd.read_parquet(files[0]).to_dict("records")
    assert len(rows) == 266
    ids = set()
    axes = {}
    for row in rows:
        conv = row["conversation"]
        row = {**row, "conversation": [dict(m) for m in conv]} if not isinstance(conv, dict) else row
        doc = mc.multichallenge_chat_prompt(row, "t")
        ids.add(doc.specific["question_id"])
        axes[doc.specific["axis"]] = axes.get(doc.specific["axis"], 0) + 1
        assert doc.specific["chat_messages"][-1]["role"] == "user" and len(doc.specific["chat_messages"]) == int(row["num_turns"])
    assert len(ids) == 266 and axes == {"INFERENCE_MEMORY": 109, "INSTRUCTION_RETENTION": 69, "SELF_COHERENCE": 48, "RELIABLE_VERSION_EDITING": 40}


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try:
                fn()
                print("ok", name)
            except unittest.SkipTest as skip:
                print("skip", name, skip)
