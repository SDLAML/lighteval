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
Global PIQA, chat (titan_eval, post-trained models): the generation protocol of the Global PIQA paper on the non-parallel split

dataset:
mrlbenchmarks/global-piqa-nonparallel @ 7394a871 (the revision of the base task `global_piqa:<config>:mcf_em`; test split only, 136 language varieties x 100 items = 13,600; CC BY-SA 4.0, evaluation only)

abstract:
Chat twin of `global_piqa:mcf_em` (same data, same 136 configs; English `eng_latn` included because no PIQA chat task runs elsewhere). Prompt = the paper's prompted (generation) template,
Appendix G Figure 8, as implemented in EleutherAI/lm-evaluation-harness `lm_eval/tasks/global_piqa/nonparallel_generation/_template` (commit f8594275c0ba): English instruction for every
language, the situation, "Option A: ...", "Option B: ...", and "Your response should end with "The best answer is: [answer_letter]" where [answer_letter] is one of A or B." 0-shot, the model's chat
template, the scored text = what follows the LAST </think> (chat_evals conventions). The reply is read with the harness' own `strict_match` regex (chat_metrics.piqa_official_letter: the last
match of "The best answer is ...", "answer: ..." or \\boxed{X}) = headline `acc`; `acc_anchored` (the reader of the other chat letter tasks, hedges give no answer) and `acc_unanchored` (any letter)
are diagnostics. Sampling and the generation budget are the run's (the paper samples open models at temperature 0.9 / top-p 0.8 with 2,048 new tokens; the harness template says 0.8 / 0.95:
neither is applied here, the model's own chat sampling is, as for every chat task). Opt-in subset: `data.sample_per_group=N` (seeded N items per variety, lighteval.tasks.sampling).

languages:
136 varieties named by their config (ISO 639-3 + ISO 15924 script, sometimes a region): deu_latn, cmn_hans, ...

tags:
multilingual, commonsense, multiple-choice, culture, chat

paper:
https://arxiv.org/abs/2510.24081
"""

import hashlib

from lighteval.metrics.chat_metrics import chat_piqa_metric
from lighteval.tasks.lighteval_task import LightevalTaskConfig
from lighteval.tasks.multilingual.tasks.global_piqa import _CONFIGS, _REVISION
from lighteval.tasks.requests import Doc
from lighteval.tasks.sampling import subset_filter
from lighteval.tasks.tasks.chat_evals import BUDGET


SEED = "chat_global_piqa-v1"           # seed prefix of the opt-in subsets (data.sample_per_group); the full sets use no seed
REPO = "mrlbenchmarks/global-piqa-nonparallel"

# The paper's prompted template (Figure 8) = the harness' `doc_to_text`, character for character ({prompt} etc. = the dataset fields):
#   "Given the following situation, which option is more likely to be correct?\n\nSituation:\n{{prompt}} ...\n\nOption A: {{solution0}}\n\nOption B: {{solution1}}\n\nYour response should end with
#    \"The best answer is: [answer_letter]\" where [answer_letter] is one of A or B."
QUERY = (
    "Given the following situation, which option is more likely to be correct?\n\nSituation:\n{prompt} ...\n\nOption A: {solution0}\n\nOption B: {solution1}"
    "\n\nYour response should end with \"The best answer is: [answer_letter]\" where [answer_letter] is one of A or B."
)


def global_piqa_chat_prompt(line, task_name: str = None):
    return Doc(
        task_name=task_name,
        query=QUERY.format(prompt=line["prompt"], solution0=line["solution0"], solution1=line["solution1"]),
        choices=["A", "B"],
        gold_index=int(line["label"]),
        specific={"language": line.get("language")},
    )


def global_piqa_row_key(line) -> str:
    """Stable id of a row (the dataset has no id column): md5 of the situation, both solutions and the label."""
    parts = [line["prompt"], line["solution0"], line["solution1"], line["label"]]
    return hashlib.md5("\x1f".join(str(p) for p in parts).encode()).hexdigest()


def _build_tasks():
    return [
        LightevalTaskConfig(
            name=f"global_piqa_chat:{cfg}",
            prompt_function=global_piqa_chat_prompt,
            hf_repo=REPO,
            hf_subset=cfg,
            hf_revision=_REVISION,
            hf_avail_splits=["test"],
            evaluation_splits=["test"],
            few_shots_split=None,
            few_shots_select=None,
            generation_size=BUDGET,
            stop_sequence=[],
            hf_filter=subset_filter(f"{SEED}:{cfg}", global_piqa_row_key, ["test"]),
            metrics=[chat_piqa_metric(1)],
            version=1,
        )
        for cfg in _CONFIGS
    ]


TASKS_TABLE = _build_tasks()
