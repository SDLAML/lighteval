"""WMT24++ chat and base twins (tasks/tasks/wmt24pp.py): prompts, the dropped / held-out segments, the chrF corpus metric, the task table.

Plain functions: run with pytest, or `python tests/unit/tasks/test_wmt24pp.py`. The tests that read the pinned dataset skip when it is not in the Hugging Face cache.
"""

import glob
import json
import unittest

import sacrebleu

from lighteval.metrics.sample_preparator import GenerativeCorpusMetricInput
from lighteval.tasks.registry import Registry
from lighteval.tasks.tasks import wmt24pp as w


def _row(**kw):
    row = {"lp": "en-de_DE", "domain": "news", "document_id": "d1", "segment_id": 5, "is_bad_source": False, "source": "Hello world.", "target": "Hallo Welt.", "original_target": "Hallo, Welt."}
    row.update(kw)
    return row


def _cfg(name):
    return next(c for c in w.TASKS_TABLE if c.name == name)


def test_pairs_and_language_names():
    assert len(w.PAIRS) == 55 and len(set(w.PAIRS)) == 55
    assert w.language_name("de_DE") == "German (Germany)" and w.language_name("zh_TW") == "Chinese (Taiwan)" and w.language_name("pt_PT") == "Portuguese (Portugal)"
    assert w.language_name("ar_EG") == "Arabic (Egypt)" and w.language_name("fil_PH") == "Filipino (Philippines)" and w.language_name("sw_TZ") == "Swahili (Tanzania)"
    assert len({w.language_name(p) for p in w.PAIRS}) == 55, "every pair has its own name (dialects are told apart)"


def test_the_pairs_are_the_language_pairs_of_the_dataset_card():
    files = glob.glob(f"/e/scratch/trustllm-eu/wang55/titan_eval/.cache/huggingface/hub/datasets--google--wmt24pp/snapshots/{w.REVISION}/README.md")
    if not files:
        raise unittest.SkipTest("google/wmt24pp not cached")
    text = open(files[0], encoding="utf-8").read()
    block = text[text.index("LANGUAGE_PAIRS = ("): text.index("LANGUAGE_BY_CODE")]
    card = tuple(x[3:] for x in __import__("re").findall(r'"(en-[A-Za-z]+_[A-Z]{2})"', block))
    assert card == w.PAIRS


def test_chat_prompt_is_the_nemo_skills_segment_translation_prompt():
    doc = _cfg("wmt24pp_chat:de_DE").prompt_function(_row(source="Hello\nworld  "), "t")
    assert doc.query == "Translate the following segment into German (Germany), without additional explanation.\n\nHello\nworld  ", "the source is inserted raw (as the NeMo Skills template)"
    assert doc.choices == ["Hallo Welt."] and doc.gold_index == 0 and doc.instruction is None
    assert doc.specific == {"question": "Hello\nworld  ", "gold": "Hallo Welt.", "lp": "en-de_DE", "domain": "news", "document_id": "d1", "segment_id": 5}
    assert _cfg("wmt24pp_chat:pt_BR").prompt_function(_row(lp="en-pt_BR"), "t").query.startswith("Translate the following segment into Portuguese (Brazil),")


def test_bad_sources_are_dropped_and_broken_rows_are_errors():
    for name in ("wmt24pp_chat:de_DE", "wmt24pp_base:de_DE"):
        cfg = _cfg(name)
        assert cfg.prompt_function(_row(is_bad_source=True), "t") is None, name
        for bad in ({"target": " "}, {"source": ""}, {"target": None}):
            try:
                cfg.prompt_function(_row(**bad), "t")
            except ValueError:
                continue
            raise AssertionError((name, bad))


def test_base_prompt_holds_the_shots_out_and_shows_them_as_demonstrations():
    cfg = _cfg("wmt24pp_base:de_DE")
    held = _row(segment_id=w.SHOT_SEGMENT_IDS[0])
    assert cfg.prompt_function(held, "t") is None, "a held-out segment is never scored"
    shot = cfg.prompt_function({**held, "__few_shots": True}, "t")
    assert shot.query == "English phrase: Hello world.\nGerman (Germany) phrase:" and shot.choices == [" Hallo Welt."]
    scored = cfg.prompt_function(_row(segment_id=6), "t")
    assert scored.query == shot.query and scored.specific["segment_id"] == 6
    assert (cfg.generation_size, list(cfg.stop_sequence), cfg.few_shots_select) == (2048, ["\nEnglish phrase:"], "sequential")


def test_chrf_corpus_is_sacrebleu_chrf_on_the_first_prediction_and_ignores_the_gold_space():
    metric = w.chrf_metric()
    corpus = metric.corpus_level_fn
    items = [GenerativeCorpusMetricInput(golds=[" Hallo Welt."], preds=["Hallo Welt."]), GenerativeCorpusMetricInput(golds=[" Guten Morgen, wie geht es dir?"], preds=["Guten Morgen, wie geht es Ihnen?", "ignored"])]
    want = sacrebleu.CHRF().corpus_score(["Hallo Welt.", "Guten Morgen, wie geht es Ihnen?"], [["Hallo Welt.", "Guten Morgen, wie geht es dir?"]]).score
    assert abs(corpus.compute_corpus(items) - want) < 1e-9 and 0 < want < 100
    assert corpus.compute_corpus([GenerativeCorpusMetricInput(golds=[" abc def"], preds=["abc def"])] * 3) == 100.0
    assert corpus.compute_corpus([GenerativeCorpusMetricInput(golds=[" Hallo Welt."], preds=[""])] * 3) == 0.0, "an empty answer scores 0"
    assert corpus.compute_corpus([GenerativeCorpusMetricInput(golds=[" Hallo Welt."], preds=["completely different words here"])] * 3) < 20
    assert metric.metric_name == "chrf" and metric.higher_is_better is True


def test_task_table_and_registry_expansion():
    assert len(w.TASKS_TABLE) == 110
    chat, base = _cfg("wmt24pp_chat:zu_ZA"), _cfg("wmt24pp_base:zu_ZA")
    for cfg in (chat, base):
        assert (cfg.hf_repo, cfg.hf_subset, cfg.hf_revision, list(cfg.evaluation_splits), cfg.version) == ("google/wmt24pp", "en-zu_ZA", "fd7405c06494bc66a57b25f55d217a72f96e60dc", ["train"], 0)
    assert chat.generation_size == 32768 and list(chat.stop_sequence) == []
    assert set(Registry(tasks="wmt24pp_chat|0").load_tasks()) == {f"wmt24pp_chat:{p}|0" for p in w.PAIRS}
    assert set(Registry(tasks="wmt24pp_base|5").load_tasks()) == {f"wmt24pp_base:{p}|5" for p in w.PAIRS}


def test_the_pinned_data_after_the_drops():
    files = sorted(glob.glob(f"/e/scratch/trustllm-eu/wang55/titan_eval/.cache/huggingface/hub/datasets--google--wmt24pp/snapshots/{w.REVISION}/en-*.jsonl"))
    if len(files) != 55:
        raise unittest.SkipTest("google/wmt24pp not cached")
    for f in files:
        pair = f.rsplit("/en-", 1)[1][:-6]
        rows = [json.loads(line) for line in open(f, encoding="utf-8")]
        assert len(rows) == 998 and pair in w.PAIRS
        kept = [r for r in rows if w.chat_prompt(r, "t", pair=pair) is not None]
        scored = [r for r in rows if w.base_prompt(r, "t", pair=pair) is not None]
        assert len(kept) == 960 and len(scored) == 955, (pair, len(kept), len(scored))
        assert {r["segment_id"] for r in kept} - {r["segment_id"] for r in scored} == set(w.SHOT_SEGMENT_IDS)
        assert all(not r["is_bad_source"] for r in kept)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try:
                fn()
                print("ok", name)
            except unittest.SkipTest as skip:
                print("skip", name, skip)
