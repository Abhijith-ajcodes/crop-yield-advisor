import json
from types import SimpleNamespace
import pytest
import llm_client as llm

FACTS = {"farm_id": "F1", "farm_yield_qtl_per_acre": 15.0, "group_average_yield_qtl_per_acre": 22.0,
         "farm_fertilizer_kg_per_acre": 60, "group_average_fertilizer_kg_per_acre": 80}
QS = ["When did you sow?", "Which seed variety?", "Was water available?", "Any pest or disease signs?", "How is the soil?"]
GOOD = {"advisory": "The data suggests this farm's yield of 15 quintals is lower than the group average of 22. "
                    "Fertilizer use of 60 kg may be lower than the group. A local agriculture expert should confirm any action.",
        "questions": QS}


class Fake:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.calls += 1
        r = self.replies.pop(0)
        r = r if isinstance(r, str) else json.dumps(r)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=r))])


def test_t13_good_answer_passes():
    out = llm.generate_advisory(FACTS, client=Fake([GOOD]), model="m")
    assert out["questions"] == QS


def test_t14_pesticide_and_dose_rejected_then_retry_succeeds():
    bad = dict(GOOD, advisory="Spray chlorpyrifos 2 ml per litre. The data suggests low yield. Expert must confirm.")
    f = Fake([bad, GOOD])
    assert llm.generate_advisory(FACTS, client=f, model="m")["advisory"].startswith("The data suggests")
    assert f.calls == 2


def test_t15_definite_cause_rejected_twice_gives_clear_error():
    bad = dict(GOOD, advisory="The cause is low fertilizer. This is definitely the reason for low yield for this farm today.")
    with pytest.raises(llm.AdvisoryError, match="safety checks"):
        llm.generate_advisory(FACTS, client=Fake([bad, bad]), model="m")


def test_t16_invalid_json_gives_clear_error():
    with pytest.raises(llm.AdvisoryError):
        llm.generate_advisory(FACTS, client=Fake(["not json", "still not json"]), model="m")


def test_t17_empty_answer_gives_clear_error():
    with pytest.raises(llm.AdvisoryError):
        llm.generate_advisory(FACTS, client=Fake(["", ""]), model="m")


def test_t18_invented_kg_quantity_rejected_but_data_kg_allowed():
    allowed = llm._numbers_in(FACTS)
    assert llm.check_safety("The data suggests 60 kg was used; expert must confirm.", allowed) == []
    assert any("kg" in p for p in llm.check_safety("The data suggests 45 kg; expert must confirm.", allowed))


def test_t19_missing_hedge_and_missing_expert_note_flagged():
    p = llm.check_safety("The yield is low.", set())
    assert any("cautious" in x for x in p) and any("expert" in x for x in p)


def test_t20_translation_wrong_script_rejected():
    en = {"advisory": GOOD["advisory"], "questions": QS}
    wrong = {"advisory": "This is still English text only.", "questions": QS}
    with pytest.raises(llm.AdvisoryError, match="could not be produced"):
        llm.translate(en, "Tamil", client=Fake([wrong, wrong]), model="m")


def test_t21_hindi_translation_accepted_and_number_check_runs():
    en = {"advisory": GOOD["advisory"], "questions": QS}
    hi = {"advisory": "आंकड़े बताते हैं कि इस खेत की उपज 15 क्विंटल है और औसत 22 है।", "questions": QS}
    out, warns = llm.translate(en, "Hindi", client=Fake([hi]), model="m")
    assert out["advisory"].startswith("आंकड़े")
    assert any("60" in w for w in warns)   # 60 missing from translation -> warning shown
