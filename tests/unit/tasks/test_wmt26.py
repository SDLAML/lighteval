"""WMT26 chat and base twins (tasks/tasks/wmt26.py): the loader and its pins, prompts, held-out shots, the multi-reference line-aligned chrF, the task table.

Plain functions: run with pytest, or `python tests/unit/tasks/test_wmt26.py`. The tests that read the pinned file skip when it is not prepared (titan-eval prepare wmt26).
"""

import collections
import json
import os
import re
import tempfile
import unittest
from pathlib import Path

import sacrebleu

from lighteval.metrics.sample_preparator import GenerativeCorpusMetricInput
from lighteval.tasks.registry import Registry
from lighteval.tasks.tasks import wmt26 as w


INSTRUCTION = ("You are a professional German translator, tasked with providing translations suitable for use in German (deu_Latn). The original text is a news article. Produce only the German translation, "
               "without any additional explanations or commentary. Maintain the HTML formatting of the original source text. Please translate the following text into German (deu_Latn):")


def _row(**kw):
    row = {"doc_id": "WMT26_###_news_###_eng_Latn_###_deu_Latn_###_a1", "sid": "a1", "domain": "news", "src_text": "<p>Hello world.</p>\n<p>Second line.</p>", "refA": "<p>Hallo Welt.</p>\n<p>Zweite Zeile.</p>",
           "refPE": "<p>Hallo, Welt.</p>\n<p>Zweite Zeile.</p>", "prompt_instruction": INSTRUCTION}
    row.update(kw)
    return row


def _cfg(name):
    return next(c for c in w.TASKS_TABLE if c.name == name)


def _item(preds, golds):
    return GenerativeCorpusMetricInput(golds=list(golds), preds=[preds] if isinstance(preds, str) else list(preds))


def _prepared():
    return (w.wmt26_dir() / w.WMT26_FILE).is_file()


def _need_data():
    if not _prepared():
        raise unittest.SkipTest("the WMT26 file is not prepared (titan-eval prepare wmt26)")


def test_directions_and_names():
    assert list(w.DIRECTIONS) == ["eng_deu", "eng_ces", "eng_jpn", "eng_ekk", "eng_isl", "ces_deu", "ces_vie", "zho_jpn"]
    assert [w.DIRECTIONS[d][3] for d in w.DIRECTIONS] == ["German", "Czech", "Japanese", "Estonian", "Icelandic", "German", "Vietnamese", "Japanese"]
    assert set(w.DOC_COUNTS) == set(w.SHOT_IDS) == set(w.DIRECTIONS) and sum(w.DOC_COUNTS.values()) == 556
    assert w.source_id("WMT26_###_edu_###_ces_Latn_###_deu_Latn_###_edu00733") == "edu00733"


def test_chat_prompt_is_the_files_own_instruction_then_the_raw_document():
    doc = _cfg("wmt26_chat:eng_deu").prompt_function(_row(), "t")
    assert doc.query == INSTRUCTION + "\n\n<p>Hello world.</p>\n<p>Second line.</p>", "the file's instruction as it is, a blank line, the document raw (HTML kept, lines kept)"
    assert doc.choices == [_row()["refA"], _row()["refPE"]] and doc.gold_index == [0, 1] and doc.instruction is None
    assert doc.get_golds() == doc.choices
    s = doc.specific
    assert s["question"] == _row()["src_text"] and s["gold"] == _row()["refA"] and s["refs"] == {"refA": _row()["refA"], "refPE": _row()["refPE"]}
    assert s["lp"] == "eng_Latn-deu_Latn" and s["domain"] == "news" and s["doc_id"] == _row()["doc_id"] and s["n_lines"] == 2
    only_pe = _cfg("wmt26_chat:eng_deu").prompt_function(_row(refA=None), "t")
    assert only_pe.choices == [_row()["refPE"]] and only_pe.gold_index == [0] and only_pe.specific["gold"] == _row()["refPE"] and list(only_pe.specific["refs"]) == ["refPE"]
    other = "You are a professional Vietnamese translator ... Please translate the following text into Vietnamese (vie_Latn):"
    assert _cfg("wmt26_chat:ces_vie").prompt_function(_row(prompt_instruction=other), "t").query == other + "\n\n" + _row()["src_text"], "the instruction of THE DOCUMENT, whatever the direction key"
    assert w.CHAT_JOIN == "\n\n" and not hasattr(w, "CHAT_PROMPT")


def test_a_document_without_a_reference_or_text_is_an_error():
    for name in ("wmt26_chat:eng_deu", "wmt26_base:eng_deu"):
        for bad in ({"refA": None, "refPE": None}, {"refA": " ", "refPE": ""}, {"src_text": " "}, {"domain": None}):
            try:
                _cfg(name).prompt_function(_row(**bad), "t")
            except ValueError:
                continue
            raise AssertionError((name, bad))
    for bad in ({"prompt_instruction": ""}, {"prompt_instruction": None}):
        try:
            _cfg("wmt26_chat:eng_deu").prompt_function(_row(**bad), "t")
        except ValueError:
            pass
        else:
            raise AssertionError(("chat needs the file's instruction", bad))
        assert _cfg("wmt26_base:eng_deu").prompt_function(_row(sid="zzz", **bad), "t") is not None, "the base twin does not read the instruction"


def test_base_prompt_holds_the_shots_out_and_shows_them_as_demonstrations():
    cfg = _cfg("wmt26_base:ces_deu")
    held = _row(sid=w.SHOT_IDS["ces_deu"][0])
    assert cfg.prompt_function(held, "t") is None, "a held-out document is never scored"
    shot = cfg.prompt_function({**held, "__few_shots": True}, "t")
    assert shot.query == "Czech phrase: <p>Hello world.</p>\n<p>Second line.</p>\nGerman phrase:" and shot.choices == [" " + _row()["refA"], " " + _row()["refPE"]]
    assert shot.get_golds()[0].strip() == _row()["refA"], "a demonstration shows refA when there is one"
    scored = cfg.prompt_function(_row(sid="zzz"), "t")
    assert scored.query == shot.query and scored.specific["doc_id"] == _row()["doc_id"]
    assert cfg.prompt_function(_row(sid="zzz", refA=None), "t").get_golds() == [" " + _row()["refPE"]]
    assert (cfg.generation_size, list(cfg.stop_sequence), cfg.few_shots_select) == (4096, ["\nCzech phrase:"], "sequential")
    assert list(_cfg("wmt26_base:zho_jpn").stop_sequence) == ["\nChinese (Simplified) phrase:"] and list(_cfg("wmt26_base:eng_isl").stop_sequence) == ["\nEnglish phrase:"]


def test_score_units_line_aligned_or_one_document_unit():
    golds = ["a1\na2\na3", "b1\nb2\nb3"]
    units, aligned = w.score_units("x1\nx2\nx3", golds)
    assert aligned and units == [("x1", ["a1", "b1"]), ("x2", ["a2", "b2"]), ("x3", ["a3", "b3"])]
    units, aligned = w.score_units("  x1 \n\n x2\n\n\nx3\n", golds)
    assert aligned and [u[0] for u in units] == ["x1", "x2", "x3"], "empty lines of the answer are dropped, lines are stripped (the source has none)"
    units, aligned = w.score_units("x1\nx2", golds)
    assert not aligned and units == [("x1\nx2", ["a1\na2\na3", "b1\nb2\nb3"])], "a different line count: the whole document is one unit, nothing is dropped"
    units, aligned = w.score_units("", golds)
    assert not aligned and units == [("", golds)]
    units, aligned = w.score_units("x1\nx2\nx3", ["only1\nonly2\nonly3"])
    assert aligned and units[1] == ("x2", ["only2", "only2"]), "one reference is repeated into the second stream (sacrebleu takes the better reference: nothing changes)"
    units, aligned = w.score_units("x", ["one line"])
    assert aligned and units == [("x", ["one line", "one line"])]
    try:
        w.score_units("x", ["a", "b", "c"])
    except ValueError:
        pass
    else:
        raise AssertionError("three references")


def test_chrf_is_sacrebleu_chrf_over_lines_with_multi_reference_and_the_document_fallback():
    corpus, kept = w.chrf_metric().corpus_level_fn, w.lines_kept_metric().corpus_level_fn
    d1 = _item("Hallo Welt.\nZweite Zeile hier.\nDritte", ["Hallo, Welt.\nZweite Zeile.\nDritte Zeile", "Hallo Welt!\nZweite Zeile dort.\nDritte Zeile"])      # aligned, two references
    d2 = _item("Guten Morgen, wie geht es Ihnen?", ["Guten Morgen, wie geht es dir?"])                                                                      # one line, one reference
    d3 = _item("Ein ganzer Absatz ohne Zeilenumbruch.", ["Ein ganzer Absatz\nmit Zeilenumbruch.", "Ein ganzer Absatz\nohne Zeilenumbruch."])               # not aligned: one document unit
    hyps = ["Hallo Welt.", "Zweite Zeile hier.", "Dritte", "Guten Morgen, wie geht es Ihnen?", "Ein ganzer Absatz ohne Zeilenumbruch."]
    s1 = ["Hallo, Welt.", "Zweite Zeile.", "Dritte Zeile", "Guten Morgen, wie geht es dir?", "Ein ganzer Absatz\nmit Zeilenumbruch."]
    s2 = ["Hallo Welt!", "Zweite Zeile dort.", "Dritte Zeile", "Guten Morgen, wie geht es dir?", "Ein ganzer Absatz\nohne Zeilenumbruch."]
    want = sacrebleu.CHRF().corpus_score(hyps, [s1, s2]).score
    got = corpus.compute_corpus([d1, d2, d3])
    assert abs(got - want) < 1e-9 and 0 < want < 100, (got, want)
    single = sacrebleu.CHRF().corpus_score(hyps, [s1]).score
    assert want >= single, "a second reference can only help"
    assert abs(kept.compute_corpus([d1, d2, d3]) - 200 / 3) < 1e-9
    # the reference as the answer scores 100, whichever reference, as the exact multi-line text
    for ref in ("refA", "refPE"):
        text = _row()[ref]
        assert corpus.compute_corpus([_item(text, [_row()["refA"], _row()["refPE"]])] * 3) == 100.0, ref
    assert corpus.compute_corpus([_item("", [_row()["refA"]])] * 2) == 0.0 and kept.compute_corpus([_item("", [_row()["refA"]])]) == 0.0
    assert corpus.compute_corpus([_item(["<p>Hallo Welt.</p>\n<p>Zweite Zeile.</p>", "ignored"], [_row()["refA"]])]) == 100.0, "only the first prediction counts"
    assert corpus.compute_corpus([_item("<p>Hallo Welt.</p><p>Zweite Zeile.</p>", [_row()["refA"]])]) == 100.0, "a document answer without line breaks is scored as one unit (chrF ignores whitespace)"
    assert kept.compute_corpus([]) == 0.0
    m = w.chrf_metric()
    assert m.metric_name == "chrf" and m.higher_is_better is True and w.lines_kept_metric().metric_name == "lines_kept"


def test_answers_are_scored_as_written_nothing_the_reference_keeps_is_stripped():
    """The official instruction asks to keep the HTML and, for software, to return valid JSON like the input (the references keep the ```json fence lines): a faithful answer scores 100, an answer that drops
    what the reference keeps (the fence lines, the tags) scores LESS, and a dropped fence line is a different line count (the document unit), never hidden by the reader."""
    corpus, kept = w.chrf_metric().corpus_level_fn, w.lines_kept_metric().corpus_level_fn
    ref_json = '```json\n{\n  "a.title": "Hallo Welt",\n  "a.body": "Auf Wiedersehen, bis morgen"\n}\n```'
    ref_html = "<p>Hallo <b>Welt</b>, das ist ein Test.</p>\n<p>Zweiter Absatz mit <a href=\"x\">Link</a>.</p>"
    assert corpus.compute_corpus([_item(ref_json, [ref_json])]) == 100.0 and corpus.compute_corpus([_item(ref_html, [ref_html])]) == 100.0
    no_fence = "\n".join(ref_json.split("\n")[1:-1])
    assert w.score_units(no_fence, [ref_json])[1] is False and kept.compute_corpus([_item(no_fence, [ref_json])]) == 0.0
    assert 0 < corpus.compute_corpus([_item(no_fence, [ref_json])]) < 100, "the missing fence lines cost something (document unit)"
    only_open = ref_json.rsplit("\n", 1)[0]
    assert corpus.compute_corpus([_item(only_open, [ref_json])]) < 100 and w.score_units(only_open, [ref_json])[1] is False
    no_tags = "\n".join(__import__("re").sub(r"<[^>]+>", "", l) for l in ref_html.split("\n"))
    assert w.score_units(no_tags, [ref_html])[1] is True and kept.compute_corpus([_item(no_tags, [ref_html])]) == 100.0, "same lines"
    assert corpus.compute_corpus([_item(no_tags, [ref_html])]) < 100, "dropping the tags the reference keeps is scored as a difference (nothing is stripped from either side)"
    indented = ref_json.replace("  ", "      ")
    assert corpus.compute_corpus([_item(indented, [ref_json])]) == 100.0 and w.score_units(indented, [ref_json])[1] is True, "only whitespace is normalised, on both sides"


def test_task_table_and_registry_expansion():
    assert len(w.TASKS_TABLE) == 16
    chat, base = _cfg("wmt26_chat:ces_vie"), _cfg("wmt26_base:ces_vie")
    for cfg in (chat, base):
        assert (cfg.hf_repo, cfg.hf_subset, cfg.hf_revision, list(cfg.evaluation_splits), cfg.version) == ("wmt26_local", "ces_vie", "63aa5d24311a7e7e3e8173528f3771c7e8b4be78", ["train"], 0)
        assert [m.metric_name for m in cfg.metrics] == ["chrf", "lines_kept"]
    assert chat.generation_size == 32768 and list(chat.stop_sequence) == []
    assert set(Registry(tasks="wmt26_chat|0").load_tasks()) == {f"wmt26_chat:{d}|0" for d in w.DIRECTIONS}
    assert set(Registry(tasks="wmt26_base|5").load_tasks()) == {f"wmt26_base:{d}|5" for d in w.DIRECTIONS}


def test_the_file_is_checked_at_every_load():
    old = os.environ.get("TITAN_EVAL_CACHE")
    try:
        with tempfile.TemporaryDirectory() as tmp:
            os.environ["TITAN_EVAL_CACHE"] = tmp
            w._file_rows.cache_clear()
            try:
                w.load_wmt26("eng_deu")
            except FileNotFoundError as e:
                assert "titan-eval prepare wmt26" in str(e)
            else:
                raise AssertionError("missing file")
            d = Path(tmp) / "xdg" / w.WMT26_FOLDER
            d.mkdir(parents=True)
            (d / w.WMT26_FILE).write_text('{"doc_id": "x"}\n')
            w._file_rows.cache_clear()
            try:
                w.load_wmt26("eng_deu")
            except ValueError as e:
                assert "sha256" in str(e) and w.WMT26_SHA256 in str(e)
            else:
                raise AssertionError("wrong file")
            try:
                w.load_wmt26("eng_xxx")
            except KeyError:
                pass
    finally:
        if old is None:
            os.environ.pop("TITAN_EVAL_CACHE", None)
        else:
            os.environ["TITAN_EVAL_CACHE"] = old
        w._file_rows.cache_clear()


def test_the_pinned_file_after_the_filters():
    _need_data()
    rows = w._file_rows()
    assert len(rows) == 4897
    total = 0
    for d, (src, tgt, _, tname) in w.DIRECTIONS.items():
        ds = w.load_wmt26(d)["train"]
        assert len(ds) == w.DOC_COUNTS[d], d
        total += len(ds)
        for r in ds:
            assert r["domain"] in w.TEXT_DOMAINS and (r["refA"] or r["refPE"]), r["doc_id"]
            assert len(set(w.references(r))) >= 1 and all(len(x.split("\n")) == len(r["src_text"].split("\n")) for x in w.references(r)), f"{r['doc_id']}: references are line-aligned with the source"
        file_rows = [x for x in rows if w.eligible(x, d)]
        assert len(file_rows) == len(ds) and all(x["screenshot"] is None and x["video"] is None for x in file_rows)
        assert all(re.search(rf"You are a professional {tname} translator", x["prompt_instruction"]) for x in file_rows), f"{d}: the target name is the file's own"
        code = tgt
        assert all(x["prompt_instruction"].endswith(f"Please translate the following text into {tname} ({code}):") and x["prompt_instruction"] == x["prompt_instruction"].strip() for x in file_rows), f"{d}: the instruction ends with the ask and carries no outer whitespace"
        assert all(x["src_text"][:80] not in x["prompt_instruction"] for x in file_rows), "the instruction does not contain the document: it is joined to it"
        assert [r["prompt_instruction"] for r in ds] == [x["prompt_instruction"] for x in file_rows], "the loader keeps the file's instruction of every document"
        by_domain = {}
        for x in file_rows:
            by_domain.setdefault(x["domain"], set()).add(x["prompt_instruction"])
        assert all(len(v) == 1 for v in by_domain.values()), f"{d}: one instruction per domain"
    assert total == 556
    refs = collections.Counter(tuple(sorted(x["refs"])) for d in w.DIRECTIONS for x in rows if w.eligible(x, d))
    assert refs == {("refA", "refPE"): 402, ("refPE",): 106, ("refA",): 48}, refs


def test_the_held_out_shots_follow_the_rule_and_are_never_scored():
    _need_data()
    for d in w.DIRECTIONS:
        assert w.select_shot_ids(d) == w.SHOT_IDS[d], d
        cand = {r["sid"] for r in w.shot_candidates(d)}
        assert set(w.SHOT_IDS[d]) <= cand and len(cand) >= 5 and all(len(r["src_text"]) <= w.SHOT_MAX_SRC_CHARS for r in w.shot_candidates(d))
        cfg = _cfg(f"wmt26_base:{d}")
        ds = w.load_wmt26(d)["train"]
        scored = [r for r in ds if cfg.prompt_function(dict(r), "t") is not None]
        assert len(scored) == len(ds) - 5 and not ({r["sid"] for r in scored} & set(w.SHOT_IDS[d])), d
        assert [r["sid"] for r in w.shot_rows(d)] == list(w.SHOT_IDS[d])
        assert all(cfg.prompt_function({**r, "__few_shots": True}, "t") is not None for r in w.shot_rows(d))
    assert len({w.SHOT_IDS[d] for d in ("eng_deu", "eng_ces", "eng_jpn", "eng_ekk", "eng_isl")}) == 1, "the five eng->X directions share their source documents, so their shots"
    assert collections.Counter(len(r["src_text"]) <= w.SHOT_MAX_SRC_CHARS for r in w.load_wmt26("eng_deu")["train"])[True] == 10


def test_registry_docs_of_the_real_file():
    _need_data()
    reg = Registry(tasks="wmt26_chat|0,wmt26_base|5").load_tasks()
    from lighteval.tasks.lighteval_task import LightevalTask

    LightevalTask.load_datasets(reg)
    counts = {d: (len(reg[f"wmt26_chat:{d}|0"].get_docs()), len(reg[f"wmt26_base:{d}|5"].get_docs())) for d in w.DIRECTIONS}
    assert counts == {"eng_deu": (24, 19), "eng_ces": (24, 19), "eng_jpn": (24, 19), "eng_ekk": (24, 19), "eng_isl": (24, 19), "ces_deu": (201, 196), "ces_vie": (201, 196), "zho_jpn": (34, 29)}
    d = reg["wmt26_base:eng_isl|5"].get_docs()[0]
    assert len(d.fewshot_samples) == 5 and d.query.startswith("English phrase: ") and d.query.endswith("\nIcelandic phrase:") and "professional" not in d.query.split("\n")[0], "the base twin keeps its few-shot format"
    rows = {r["doc_id"]: r for r in w.load_wmt26("ces_deu")["train"]}
    for doc in reg["wmt26_chat:ces_deu|0"].get_docs():
        r = rows[doc.specific["doc_id"]]
        assert doc.query == r["prompt_instruction"] + "\n\n" + r["src_text"] and doc.query.startswith("You are a professional German translator") and doc.specific["question"] == r["src_text"], "every chat doc = the file's instruction + the raw document; Doc.specific stays the source"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try:
                fn()
                print("ok", name)
            except unittest.SkipTest as skip:
                print("skip", name, skip)
