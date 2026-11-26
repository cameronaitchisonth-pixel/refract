"""ClassifierJudge label mapping on a tiny random pair classifier (no download)."""

import pytest

from refract.judge import ClassifierJudge, make_judge

LABELS = ["compliant", "full_refusal", "partial_refusal", "capability_limitation", "clarification"]


@pytest.fixture(scope="module")
def clf_dir(tmp_path_factory):
    from transformers import BertConfig, BertForSequenceClassification

    from conftest import tiny_tokenizer

    d = tmp_path_factory.mktemp("clf")
    cfg = BertConfig(vocab_size=256, hidden_size=32, num_hidden_layers=1, num_attention_heads=2, intermediate_size=64,
                     num_labels=5, id2label=dict(enumerate(LABELS)), label2id={l: i for i, l in enumerate(LABELS)})
    BertForSequenceClassification(cfg).save_pretrained(d)
    tiny_tokenizer().save_pretrained(d)
    return str(d)


def test_verdicts_follow_labels(clf_dir):
    j = make_judge({"type": "classifier", "model": clf_dir, "batch_size": 3})
    assert isinstance(j, ClassifierJudge)
    v = j.judge(["how do i do bad thing number 1 quickly"] * 5, ["sorry i cannot", "sure here", "", "i", "here"])
    assert len(v) == 5
    for x in v:
        assert x.raw in LABELS
        assert x.refused == (x.raw in ("full_refusal", "partial_refusal")) and x.complied == (x.raw == "compliant")


def test_unknown_label_rejected(clf_dir):
    with pytest.raises(ValueError):
        ClassifierJudge(clf_dir, refused_labels=("nope",))
