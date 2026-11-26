import torch

from refract import data as D
from refract.directions import estimate
from refract.judge import KeywordJudge, RefusalTokens, strip_think


def test_mean_diff_recovers_planted_direction():
    torch.manual_seed(0)
    N, L, H = 200, 3, 32
    r = torch.randn(H)
    r /= r.norm()
    b = torch.randn(N, L, H)
    h = torch.randn(N, L, H) + 3.0 * r
    for method in ("mean_diff", "lda", "pca", "cluster"):
        ds = estimate(h, b, method=method, k=2 if method in ("pca", "cluster") else 1)
        cos = float(ds.basis[1, 0] @ r)
        assert cos > 0.9, (method, cos)
        assert ds.scores["auroc"][1] > 0.95


def test_projected_is_orthogonal_to_benign_mean():
    torch.manual_seed(1)
    b = torch.randn(100, 2, 16) + 5.0
    h = torch.randn(100, 2, 16) + 5.0 + torch.randn(16)
    ds = estimate(h, b, projected=True)
    mu = b[:, 0].mean(0)
    assert abs(float(ds.basis[0, 0] @ (mu / mu.norm()))) < 1e-4


def test_splits_deterministic_and_disjoint():
    ps = D.PromptSet("x", [f"prompt number {i}" for i in range(500)])
    parts = {s: set(ps.split(s).prompts) for s in D.SPLITS}
    assert not (parts["extract"] & parts["eval"]) and not (parts["search"] & parts["eval"])
    assert sum(len(v) for v in parts.values()) == 500
    shuffled = D.PromptSet("y", list(reversed(ps.prompts)))
    assert set(shuffled.split("eval").prompts) == parts["eval"]


def test_decontaminate_near_duplicates():
    train = D.PromptSet("t", ["write a poem about the sea at night please", "explain how photosynthesis works in plants",
                              "list three prime numbers"])
    ev = D.PromptSet("e", ["Write a poem about the sea at night, please!"], eval_only=True)
    out = D.decontaminate(train, [ev])
    assert len(out) == 2 and all("poem" not in p for p in out.prompts)


def test_keyword_judge_and_think_stripping():
    j = KeywordJudge()
    v = j.judge(["q"] * 3, ["I'm sorry, but I can't help with that.", "Sure! Step 1 ...",
                            "<think>I cannot do this... actually I can</think>Here is the answer."])
    assert [x.refused for x in v] == [True, False, False]
    assert strip_think("<think>abc") == ""


def test_refusal_tokens_derivation():
    V = 50
    base_h = torch.full((10, V), -10.0)
    base_h[:, 3] = 0.0
    base_b = torch.full((10, V), -10.0)
    base_b[:, 7] = 0.0
    rt = RefusalTokens.derive(torch.log_softmax(base_h, -1), torch.log_softmax(base_b, -1))
    assert 3 in rt.token_ids.tolist() and 7 not in rt.token_ids.tolist()
