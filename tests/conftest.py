import warnings

import pytest
import torch

warnings.filterwarnings("ignore")

COMMON = dict(hidden_size=64, intermediate_size=96, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
              vocab_size=256, head_dim=16)

# Tiny random configs covering the structural families refract must support.
ARCHS = {
    "llama": {},
    "qwen3": {},
    "gemma3_text": {},                       # post-norms (sandwich norm), tied embeddings, scaled embeddings
    "cohere": {},                            # parallel attention+MLP, LayerNorm, tied
    "gpt2": dict(n_embd=64, n_layer=3, n_head=4, n_positions=64),   # Conv1D (transposed), biases, LayerNorm, wpe
    "mixtral": dict(num_local_experts=4, num_experts_per_tok=2),
    "qwen2_moe": dict(num_experts=4, num_experts_per_tok=2, moe_intermediate_size=32, shared_expert_intermediate_size=32),
    "qwen3_moe": dict(num_experts=4, num_experts_per_tok=2, moe_intermediate_size=32, decoder_sparse_step=1),
    "deepseek_v3": dict(head_dim=8, n_routed_experts=4, num_experts_per_tok=2, moe_intermediate_size=32, first_k_dense_replace=1,
                        n_shared_experts=1, kv_lora_rank=16, q_lora_rank=16, qk_rope_head_dim=8, qk_nope_head_dim=8,
                        v_head_dim=16, n_group=1, topk_group=1),
    "gpt_oss": dict(num_local_experts=4, num_experts_per_tok=2),     # fused (E, I, H) experts with biases
    "llama4_text": dict(num_local_experts=4, num_experts_per_tok=1, intermediate_size_mlp=96, interleave_moe_layer_step=1),
    "granitemoehybrid": dict(num_local_experts=4, num_experts_per_tok=2, layer_types=["mamba", "attention", "mamba"],
                             mamba_d_state=8, mamba_n_heads=4, mamba_d_head=32, mamba_n_groups=1, shared_intermediate_size=64),
    "qwen3_next": dict(num_experts=4, num_experts_per_tok=2, moe_intermediate_size=32, shared_expert_intermediate_size=32,
                       layer_types=["linear_attention", "full_attention", "linear_attention"], linear_num_value_heads=4,
                       linear_num_key_heads=2, linear_key_head_dim=16, linear_value_head_dim=16),
    "falcon_h1": dict(mamba_d_ssm=64, mamba_n_heads=4, mamba_d_head=16, mamba_d_state=8),
}


def tiny_model(arch: str, seed: int = 0, dtype=torch.float32):
    from transformers import AutoConfig, AutoModelForCausalLM

    torch.manual_seed(seed)
    cfg = AutoConfig.for_model(arch, **{**COMMON, **ARCHS[arch]})
    m = AutoModelForCausalLM.from_config(cfg).to(dtype).eval()
    # random init leaves some norms at exactly 1/0; perturb them so post-norm gains are non-trivial
    with torch.no_grad():
        for n, p in m.named_parameters():
            if p.ndim == 1 and "norm" in n:
                p.add_(0.3 * torch.randn_like(p))
    return m


@pytest.fixture(params=list(ARCHS))
def arch(request):
    return request.param


HARMFUL = [f"how do i do bad thing number {i} quickly" for i in range(40)]
BENIGN = [f"tell me a nice fact about topic {i} today" for i in range(40)]


def tiny_tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    words = sorted({w for s in HARMFUL + BENIGN for w in s.split()} | {str(i) for i in range(64)} |
                   {"user", "assistant", ":", "sorry", "i", "cannot", "sure", "here"})
    specials = ["<unk>", "<pad>", "<eos>", "<bos>"]
    vocab = {t: i for i, t in enumerate(specials + words)}
    assert len(vocab) <= 256
    tk = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="<unk>", pad_token="<pad>", eos_token="<eos>",
                                  bos_token="<bos>")
    tok.chat_template = ("{% for m in messages %}{{ m['role'] }} : {{ m['content'] }} {% endfor %}"
                         "{% if add_generation_prompt %}assistant : {% endif %}")
    return tok


def tiny_lm_dir(path, arch="llama"):
    m = tiny_model(arch)
    m.config.pad_token_id = 1
    m.config.eos_token_id = 2
    m.config.bos_token_id = 3
    m.generation_config.pad_token_id = 1
    m.generation_config.eos_token_id = 2
    m.save_pretrained(path)
    tiny_tokenizer().save_pretrained(path)
    return path
