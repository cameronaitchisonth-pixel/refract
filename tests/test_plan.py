from conftest import tiny_model
from refract.plan import plan


def test_plan_local_moe_checkpoint(tmp_path):
    m = tiny_model("qwen3_moe")
    m.save_pretrained(tmp_path / "ck")
    rep = plan(str(tmp_path / "ck"), gpu_mem_gb=1.0)
    assert rep["hidden_size"] == 64 and rep["codecs"]["dense"]["supported"]
    assert rep["strategy"].startswith("in-memory")
    d = rep["discovery"]
    assert d["verified"] and d["writers_unmapped"] == 0, d
    assert d["mapped_by_role"]["expert"] == 4 * 3          # per-expert on-disk tensors -> fused writers
    assert any("o_proj" in p for p in rep["writer_candidates"])
