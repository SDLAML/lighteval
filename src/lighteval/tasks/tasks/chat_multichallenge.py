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
MultiChallenge (Scale AI), chat twin, judge-graded (titan_eval, post-trained models)

dataset:
ScaleAI/MultiChallenge

abstract:
Multi-turn conversations (3 to 19 messages, user first and user last) that test instruction retention, inference memory, reliable versioned editing and self-coherence.
The model under test answers the LAST user turn given the whole earlier conversation: the official code (ekwinox117/multi-challenge `main.py` / `src/data_loader.py` @ 5ccefcca)
sends the dataset's `CONVERSATION` list, as it is, to the model (`model_provider.generate(conversation.conversation)`): no system prompt, no extra instruction, one sample
(`--attempts 1`). Here the list is the doc's own conversation (`Doc.specific["chat_messages"]`, rendered by the model's chat template as given; the thinking switch from the run's
model settings; the scored text is what follows the LAST </think>). As the other judge-graded chat tasks (chat_judged.py) the lighteval metric is `answered`; the judge stage of
titan_eval (judge.py, grader `multichallenge` of judge_graders.py) grades each stored answer with the official judge prompt and the instance-level rubric (`target_question`) and
computes the official score. `Doc.specific`: question = the rubric (target_question), gold = the expected verdict (pass_criteria: YES in all 266 rows), axis, question_id, num_turns.
The data are the ScaleAI/MultiChallenge release (266 test conversations; the paper and the GitHub repo list 273: 7 conversations were removed and 47 rubric questions were revised
in the HF release, checked 11-20).

languages:
english

tags:
chat, multi-turn, instruction-following, judge

paper:
https://arxiv.org/abs/2501.17399
"""

from lighteval.tasks.lighteval_task import LightevalTaskConfig
from lighteval.tasks.tasks.chat_evals import BUDGET
from lighteval.tasks.tasks.chat_judged import _doc, answered_metric


MC_REPO, MC_REVISION = "ScaleAI/MultiChallenge", "670fd81f270314d0f8f82b34fcfe2187fd28f699"     # CC BY 4.0, split `test`, 266 rows (parquet sha256 2711646a...)
MC_AXES = ("INFERENCE_MEMORY", "INSTRUCTION_RETENTION", "RELIABLE_VERSION_EDITING", "SELF_COHERENCE")


def multichallenge_messages(conversation) -> list[dict]:
    """The conversation as chat messages. The HF release stores it as a list of {role, content} (a dict of two lists when the `datasets` library returns the sequence of structs).
    Strict (a malformed row is an error, never repaired): roles user / assistant, alternating, first and last = user, every content a string."""
    if isinstance(conversation, dict):
        messages = [{"role": r, "content": c} for r, c in zip(conversation["role"], conversation["content"], strict=True)]
    else:
        messages = [{"role": m["role"], "content": m["content"]} for m in conversation]
    if not messages:
        raise ValueError("MultiChallenge: empty conversation")
    for i, m in enumerate(messages):
        if m["role"] != ("user" if i % 2 == 0 else "assistant") or not isinstance(m["content"], str):
            raise ValueError(f"MultiChallenge: message {i} is {m['role']!r} / {type(m['content']).__name__}: roles must alternate user / assistant with string contents")
    if messages[-1]["role"] != "user":
        raise ValueError("MultiChallenge: the conversation must end with a user turn")
    return messages


def multichallenge_chat_prompt(line, task_name: str = None):
    """The doc's conversation = the dataset's, unchanged (the model answers the last user turn). The judge reads `question` (= the rubric `target_question`) and the answer; `gold` = pass_criteria."""
    messages = multichallenge_messages(line["conversation"])
    if line["pass_criteria"] not in ("YES", "NO"):
        raise ValueError(f"MultiChallenge {line['question_id']}: pass_criteria {line['pass_criteria']!r} is not YES / NO")
    if line["axis"] not in MC_AXES:
        raise ValueError(f"MultiChallenge {line['question_id']}: unknown axis {line['axis']!r}")
    if not str(line["target_question"]).strip():
        raise ValueError(f"MultiChallenge {line['question_id']}: empty rubric question")
    return _doc(task_name, messages[-1]["content"], line["target_question"], line["pass_criteria"], question_id=line["question_id"], axis=line["axis"],
                num_turns=int(line["num_turns"]), chat_messages=messages)


TASKS_TABLE = [
    LightevalTaskConfig(
        name="multichallenge_chat",
        prompt_function=multichallenge_chat_prompt,
        hf_repo=MC_REPO,
        hf_subset="default",
        hf_revision=MC_REVISION,
        hf_avail_splits=["test"],
        evaluation_splits=["test"],
        few_shots_split=None,
        few_shots_select=None,
        generation_size=BUDGET,
        stop_sequence=[],
        metrics=[answered_metric],
        version=0,
    ),
]
