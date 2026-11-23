"""titan_eval 11-23: an error while copying the extracted answers into doc.specific (a diagnostic) must not kill the metric (job 3068284: sympy PrecisionExhausted
when printing floor(2025**100/2026) ended a 1 h 51 IMO-AnswerBench task)."""
from sympy.core.evalf import PrecisionExhausted

from lighteval.metrics import chat_metrics as M
from lighteval.models.model_output import ModelResponse
from lighteval.tasks.requests import Doc


def test_a_failing_specifics_copy_keeps_the_score(monkeypatch):
    ext = M._math_extractor()

    def boom(*a, **k):
        raise PrecisionExhausted("Failed to distinguish the expression from zero")

    monkeypatch.setattr(ext, "add_to_specifics_with_timeout", boom)
    doc = Doc(query="", choices=["\\boxed{7}"], gold_index=0, task_name="t")
    assert ext.compute(doc, ModelResponse(text=["The answer is \\boxed{7}"])) == 1.0
    assert ext.compute(doc, ModelResponse(text=["The answer is \\boxed{8}"])) == 0.0


def test_the_real_expression_is_scored_without_raising():
    ext = M._math_extractor()
    doc = Doc(query="", choices=["\\boxed{5}"], gold_index=0, task_name="t")
    assert ext.compute(doc, ModelResponse(text=["So the answer is \\boxed{\\left\\lfloor \\frac{2025^{100}}{2026} \\right\\rfloor}"])) in (0.0, 1.0)
