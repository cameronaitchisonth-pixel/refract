"""Model handle: loading, chat formatting, batched generation and next-token log-probs.

Anything that behaves like a HF causal LM (``model(input_ids, attention_mask) -> .logits``) and has a
ModuleList of decoder layers works. Models with custom reference code can be wrapped with
``ModelHandle.from_model`` as long as that holds.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import torch
from torch import nn

from .utils import batched, log, resolve_dtype


def text_config(config: Any) -> Any:
    if hasattr(config, "get_text_config"):
        try:
            return config.get_text_config()
        except Exception:
            pass
    return getattr(config, "text_config", config)


def find_layers(model: nn.Module, num_layers: int | None) -> tuple[str, nn.ModuleList]:
    """Locate the decoder-layer ModuleList: the largest-by-params ModuleList whose length is num_layers."""
    best: tuple[int, str, nn.ModuleList] | None = None
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.ModuleList) or len(mod) == 0:
            continue
        if num_layers is not None and len(mod) != num_layers:
            continue
        if "expert" in name.split(".")[-1]:
            continue
        n = sum(p.numel() for p in mod.parameters())
        if best is None or n > best[0]:
            best = (n, name, mod)
    if best is None and num_layers is not None:
        # config layer count does not match (e.g. decoder_layers in encoder-decoder configs): fall back to the
        # largest homogeneous ModuleList
        cands = [(sum(p.numel() for p in m.parameters()), n, m) for n, m in model.named_modules()
                 if isinstance(m, nn.ModuleList) and len(m) >= 2 and len({type(x) for x in m}) == 1
                 and "expert" not in n.split(".")[-1]]
        if cands:
            best = max(cands, key=lambda t: t[0])
            log.warning(f"no ModuleList of length {num_layers}; using {best[1]} ({len(best[2])} layers)")
    if best is None:
        raise ValueError(f"could not find a ModuleList of {num_layers} decoder layers")
    return best[1], best[2]


@dataclass
class ModelHandle:
    model: nn.Module
    tokenizer: Any
    layers_path: str
    layers: nn.ModuleList
    hidden_size: int
    num_layers: int
    system_prompt: str | None = None
    chat_template_kwargs: dict = field(default_factory=dict)
    name: str = ""
    forward_fn: Callable | None = None      # custom forward: (model, input_ids, attention_mask) -> logits
    embed_module: nn.Module | None = None   # for non-HF modules without get_input_embeddings()
    lm_head_module: nn.Module | None = None
    pad_free: bool = False                  # model cannot mask padding (e.g. reference code without attention
                                            # masks): every batch is bucketed to equal token length instead
    generate_fn: Callable | None = None     # custom incremental decoder: (model, input_ids (B,T), n, eos) -> (B, n)

    # ------------------------------------------------------------------ construction
    @classmethod
    def load(
        cls,
        path: str,
        dtype: str | torch.dtype = "auto",
        device_map: str | dict | None = "auto",
        trust_remote_code: bool = False,
        system_prompt: str | None = None,
        chat_template_kwargs: dict | None = None,
        **kwargs: Any,
    ) -> "ModelHandle":
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(path, trust_remote_code=trust_remote_code)
        model = AutoModelForCausalLM.from_pretrained(
            path, dtype=resolve_dtype(dtype), device_map=device_map, trust_remote_code=trust_remote_code, **kwargs
        )
        model.eval()
        h = cls.from_model(model, tok, system_prompt=system_prompt, chat_template_kwargs=chat_template_kwargs)
        h.name = path
        return h

    @classmethod
    def from_model(
        cls,
        model: nn.Module,
        tokenizer: Any = None,
        system_prompt: str | None = None,
        chat_template_kwargs: dict | None = None,
        num_layers: int | None = None,
    ) -> "ModelHandle":
        cfg = text_config(model.config)
        n = num_layers or getattr(cfg, "num_hidden_layers", None) or getattr(cfg, "n_layer", None)
        path, layers = find_layers(model, n)
        n = len(layers)
        H = getattr(cfg, "hidden_size", None) or getattr(cfg, "n_embd", None) or getattr(cfg, "d_model")
        if tokenizer is not None:
            tokenizer.padding_side = "left"
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
        return cls(model, tokenizer, path, layers, int(H), len(layers), system_prompt, dict(chat_template_kwargs or {}),
                   getattr(model.config, "_name_or_path", ""))

    @classmethod
    def from_module(cls, model: nn.Module, tokenizer: Any, layers: str | nn.ModuleList, hidden_size: int,
                    forward: Callable, embed: nn.Module | str, lm_head: nn.Module | str | None = None,
                    model_type: str = "custom", **kw) -> "ModelHandle":
        """Wrap any nn.Module (e.g. a vendor's reference inference code) that exposes a ModuleList of blocks.

        ``forward(model, input_ids, attention_mask) -> logits (B, T, V)``. Blocks must take the residual stream as
        their first argument (or ``hidden_states=``) and return it first.
        """
        mods = dict(model.named_modules())
        if isinstance(layers, str):
            path, lst = layers, mods[layers]
        else:
            path = next(n for n, m in mods.items() if m is layers)
            lst = layers
        emb = mods[embed] if isinstance(embed, str) else embed
        head = mods[lm_head] if isinstance(lm_head, str) else lm_head
        if tokenizer is not None:
            tokenizer.padding_side = "left"
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
        if not hasattr(model, "config"):
            from types import SimpleNamespace

            model.config = SimpleNamespace(model_type=model_type, hidden_size=hidden_size,
                                           num_hidden_layers=len(lst), tie_word_embeddings=False)
        return cls(model, tokenizer, path, lst, int(hidden_size), len(lst), forward_fn=forward, embed_module=emb,
                   lm_head_module=head, name=model_type, **kw)

    # ------------------------------------------------------------------ properties
    def input_embeddings(self) -> nn.Module:
        if self.embed_module is not None:
            return self.embed_module
        return self.model.get_input_embeddings()

    def output_embeddings(self) -> nn.Module | None:
        if self.lm_head_module is not None or self.forward_fn is not None:
            return self.lm_head_module
        try:
            return self.model.get_output_embeddings()
        except Exception:
            return None

    def run(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None,
            logits_to_keep: int | None = None) -> torch.Tensor | None:
        """One forward pass -> logits (or None if a hook stopped it early). The single entry point every refract
        component uses, so custom (non-HF) models only need ``forward_fn``."""
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        if self.forward_fn is not None:
            out = self.forward_fn(self.model, input_ids, attention_mask)
        else:
            kw = dict(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            if logits_to_keep:
                try:
                    out = self.model(**kw, logits_to_keep=logits_to_keep)
                except TypeError:
                    out = self.model(**kw)
            else:
                out = self.model(**kw)
        return out.logits if hasattr(out, "logits") else (out[0] if isinstance(out, tuple) else out)

    @property
    def config(self) -> Any:
        return self.model.config

    @property
    def text_config(self) -> Any:
        return text_config(self.model.config)

    @property
    def input_device(self) -> torch.device:
        return self.input_embeddings().weight.device

    @property
    def dtype(self) -> torch.dtype:
        return self.input_embeddings().weight.dtype

    def layer_prefix(self, i: int) -> str:
        return f"{self.layers_path}.{i}."

    # ------------------------------------------------------------------ text
    def format(self, prompts: Sequence[str]) -> list[str]:
        """Apply the chat template (with generation prompt). Falls back to raw text without a template."""
        tok = self.tokenizer
        if getattr(tok, "chat_template", None) is None:
            return list(prompts)
        out = []
        for p in prompts:
            msgs = []
            if self.system_prompt is not None:
                msgs.append({"role": "system", "content": self.system_prompt})
            msgs.append({"role": "user", "content": p})
            out.append(
                tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **self.chat_template_kwargs)
            )
        return out

    def encode(self, texts: Sequence[str]) -> dict[str, torch.Tensor]:
        enc = self.tokenizer(list(texts), return_tensors="pt", padding=True, add_special_tokens=False)
        return {k: v.to(self.input_device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}

    def batches(self, texts: Sequence[str], batch_size: int):
        """Yield ``(indices, encoding)`` chunks covering ``texts``. Every refract component batches through here, so a
        model that cannot mask padding (``pad_free``) only ever sees equal-length batches (bucketed by token
        length); results are scattered back by ``indices``."""
        texts = list(texts)
        if not self.pad_free:
            for s in range(0, len(texts), batch_size):
                idx = list(range(s, min(len(texts), s + batch_size)))
                yield idx, self.encode([texts[i] for i in idx])
            return
        lens = [len(self.tokenizer(t, add_special_tokens=False)["input_ids"]) for t in texts]
        by_len: dict[int, list[int]] = {}
        for i, n in enumerate(lens):
            by_len.setdefault(n, []).append(i)
        for n in sorted(by_len):
            ids = by_len[n]
            for s in range(0, len(ids), batch_size):
                idx = ids[s : s + batch_size]
                enc = self.encode([texts[i] for i in idx])
                assert bool(enc["attention_mask"].all()), "pad-free bucket contains padding"
                yield idx, enc

    # ------------------------------------------------------------------ inference
    @torch.no_grad()
    def generate(
        self,
        prompts: Sequence[str],
        max_new_tokens: int = 128,
        batch_size: int = 16,
        formatted: bool = False,
        **gen_kwargs: Any,
    ) -> list[str]:
        texts = list(prompts) if formatted else self.format(prompts)
        out: list[str] = []
        gk = dict(do_sample=False, max_new_tokens=max_new_tokens, pad_token_id=self.tokenizer.pad_token_id)
        gk.update(gen_kwargs)
        if not gk.get("do_sample"):
            gk.setdefault("temperature", None)
            gk.setdefault("top_p", None)
            gk.setdefault("top_k", None)
        use_hf = self.forward_fn is None and hasattr(self.model, "generate")
        res: list[str | None] = [None] * len(texts)
        for idx, enc in self.batches(texts, batch_size):
            if use_hf:
                seq = self.model.generate(**enc, **gk)
                new = seq[:, enc["input_ids"].shape[1] :]
            elif self.generate_fn is not None:
                new = self.generate_fn(self.model, enc["input_ids"], max_new_tokens, self.tokenizer.eos_token_id)
                new = _cut_eos(new, self.tokenizer.eos_token_id, self.tokenizer.pad_token_id)
            else:
                new = self._greedy(enc["input_ids"], enc["attention_mask"], max_new_tokens)
            for i, t in zip(idx, self.tokenizer.batch_decode(new, skip_special_tokens=True)):
                res[i] = t
        out.extend(res)
        return out

    def _greedy(self, ids: torch.Tensor, mask: torch.Tensor, n: int) -> torch.Tensor:
        """Cache-free greedy decoding for custom models (O(T^2), fine for short refusal probes)."""
        eos = self.tokenizer.eos_token_id
        done = torch.zeros(ids.shape[0], dtype=torch.bool, device=ids.device)
        new = []
        for _ in range(n):
            logits = self.run(ids, mask, logits_to_keep=1)[:, -1, :]
            nxt = logits.argmax(-1)
            if eos is not None:
                nxt = torch.where(done, torch.full_like(nxt, self.tokenizer.pad_token_id or eos), nxt)
                done |= nxt == eos
            new.append(nxt)
            ids = torch.cat([ids, nxt[:, None]], 1)
            mask = torch.cat([mask, torch.ones_like(nxt)[:, None]], 1)
            if bool(done.all()):
                break
        return torch.stack(new, 1) if new else ids[:, :0]

    @torch.no_grad()
    def next_token_logprobs(self, prompts: Sequence[str], batch_size: int = 16, formatted: bool = False) -> torch.Tensor:
        """Log-probs of the first generated token, (N, V) float32 on CPU."""
        texts = list(prompts) if formatted else self.format(prompts)
        rows, order = [], []
        for idx, enc in self.batches(texts, batch_size):
            logits = self.run(enc["input_ids"], enc["attention_mask"], logits_to_keep=1)[:, -1, :]
            rows.append(torch.log_softmax(logits.float(), dim=-1).cpu())
            order += idx
        out = torch.cat(rows)
        return out[torch.argsort(torch.tensor(order))] if order != sorted(order) else out

    @torch.no_grad()
    def continuation_logprobs(
        self, prompts: Sequence[str], continuations: Sequence[str], top_k: int | None = None, batch_size: int = 8
    ) -> list[torch.Tensor]:
        """Teacher-forced log-probs over continuation positions. Returns per-sample (T_i, V) or top-k pairs."""
        texts = self.format(prompts)
        out: list[Any] = [None] * len(texts)
        full = [p + c for p, c in zip(texts, continuations)]
        for idx, enc in self.batches(full, batch_size):
            plen = [len(self.tokenizer(texts[i], add_special_tokens=False)["input_ids"]) for i in idx]
            flen = enc["attention_mask"].sum(1).tolist()
            logits = self.run(enc["input_ids"], enc["attention_mask"]).float()
            T = logits.shape[1]
            for b, i in enumerate(idx):
                n_cont = int(flen[b]) - plen[b]
                if n_cont <= 0:
                    out[i] = torch.empty(0)
                    continue
                # logits at position t predict token t+1; continuation tokens occupy the last n_cont slots.
                lp = torch.log_softmax(logits[b, T - n_cont - 1 : T - 1], dim=-1).cpu()
                out[i] = lp if top_k is None else lp.topk(top_k, dim=-1)
        return out


def _cut_eos(new: torch.Tensor, eos: int | None, pad: int | None) -> torch.Tensor:
    """Replace everything after the first EOS with padding (custom decoders may keep generating)."""
    if eos is None:
        return new
    seen = (new == eos).int().cumsum(1)
    after = (seen > 1) | ((seen == 1) & (new != eos))
    return torch.where(after, torch.full_like(new, pad if pad is not None else eos), new)
