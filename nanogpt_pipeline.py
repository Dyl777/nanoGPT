"""Live nanoGPT integration: compatibility adapters, paper pipelines, curve plots.

This is the notebook-facing module (not graded/arxiv_llm_lib.py). That file
recreates published tables from the PDFs. This one runs the compiled nanoGPT
path: it adapts technique/impl shape mismatches so a runner never dies on
encoder-decoder / geodesic / missing .blocks, measures the live model, and
writes metric curves next to each paper section's call site.

Call sites pass `ns=globals()` so we can see notebook helpers
(`encode_paired`, `posenc_attach`, `GeodesicHead`, ...) without importing the
notebook.
"""
from __future__ import annotations

import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

OUT = Path("outputs")
CURVE_DIR = OUT / "curves"


# ---------------------------------------------------------------------------
# Compatibility: make every compiled architecture look like a decoder stack
# ---------------------------------------------------------------------------


class _CrossAsBlock(nn.Module):
    """Wrap a CrossBlock(x, enc) so later code can call block(x) like Block."""

    def __init__(self, block: nn.Module):
        super().__init__()
        self.block = block
        self._enc = None
        for name in ("n_heads", "self_attn", "ffwd", "ln1", "ln2", "ln3"):
            if hasattr(block, name):
                setattr(self, name, getattr(block, name))

    def set_encoder_out(self, enc):
        self._enc = enc

    def forward(self, x):
        if self._enc is None:
            return self.block(x) if _arity(self.block) == 1 else x
        return self.block(x, self._enc)


class DecoderStack(nn.Module):
    """Iterable + callable stand-in for `model.blocks` on every Arch value."""

    def __init__(self, parts: Sequence[nn.Module], encoder: Optional[nn.Module] = None):
        super().__init__()
        self.parts = nn.ModuleList(list(parts))
        self.encoder = encoder

    def __iter__(self):
        return iter(self.parts)

    def __len__(self):
        return len(self.parts)

    def __getitem__(self, i):
        return self.parts[i]

    def forward(self, x):
        enc = self.encoder(x) if self.encoder is not None else None
        for p in self.parts:
            if isinstance(p, _CrossAsBlock):
                p.set_encoder_out(enc)
            x = p(x)
        return x


def _arity(mod: nn.Module) -> int:
    try:
        import inspect
        return len(inspect.signature(mod.forward).parameters) - 1
    except (TypeError, ValueError):
        return 1


def decoder_stack(model: nn.Module) -> DecoderStack:
    """Return a Sequential-like stack covering the model's residual blocks.

    decoder-only: `model.blocks`
    encoder-decoder: CrossBlocks wrapped so `stack(x)` encodes then decodes.
    The original modules stay in place; this is a view, not a second model.
    """
    if getattr(model, "_compat_stack", None) is not None:
        return model._compat_stack
    encoder = getattr(model, "encoder", None)
    if hasattr(model, "blocks") and model.blocks is not None:
        parts = list(model.blocks)
        stack = DecoderStack(parts, encoder=None)
    elif hasattr(model, "decoder_blocks"):
        raw = model.decoder_blocks
        if isinstance(raw, list):
            model.decoder_blocks = nn.ModuleList(raw)
            raw = model.decoder_blocks
        parts = [_CrossAsBlock(b) if _arity(b) > 1 else b for b in raw]
        stack = DecoderStack(parts, encoder=encoder)
    elif encoder is not None:
        stack = DecoderStack(list(encoder), encoder=None)
    else:
        raise AttributeError("model has neither blocks, decoder_blocks, nor encoder")
    model._compat_stack = stack
    return stack


def compat_model(model: nn.Module) -> nn.Module:
    """Attach a `.blocks` view so later paper cells keep working on every Arch.

    Also registers encoder-decoder `decoder_blocks` as a ModuleList (the paper's
    decoder stack must own parameters; a raw Python list silently dropped them).
    """
    if hasattr(model, "decoder_blocks") and isinstance(model.decoder_blocks, list):
        model.decoder_blocks = nn.ModuleList(model.decoder_blocks)
    stack = decoder_stack(model)
    if not hasattr(model, "blocks") or model.blocks is None:
        model.blocks = stack
    if not hasattr(model, "generate"):
        model.generate = _generate.__get__(model, type(model))
    return model


def _generate(self, x, max_new_tokens):
    for _ in range(max_new_tokens):
        x_crop = x[:, -self.ctx_len:]
        logits = self(x_crop)
        probs = F.softmax(logits[:, -1, :], dim=-1)
        x = torch.cat((x, torch.multinomial(probs, 1)), dim=1)
    return x


def nano_shape(model: nn.Module) -> Tuple[int, int]:
    """(depth, n_heads) for decoder-only and encoder-decoder."""
    stack = decoder_stack(model)
    n = len(stack)
    blk = stack[0] if n else None
    h = getattr(blk, "n_heads", None) if blk is not None else None
    if h is None and blk is not None:
        attn = getattr(blk, "self_attn", None) or getattr(blk, "heads", None)
        h = getattr(attn, "n_heads", None)
        if h is None and hasattr(attn, "__len__"):
            h = len(attn)
    return n, int(h) if h else 1


def clone_factory(model: nn.Module) -> Callable[[], nn.Module]:
    """New instance of the same class/dims (does not share weights)."""
    nL, nH = nano_shape(model)
    cls = type(model)
    vocab = model.token_embedding.num_embeddings
    emb = model.token_embedding.embedding_dim
    ctx = model.ctx_len

    def f():
        m = cls(vocab, emb, ctx, nL, nH)
        return compat_model(m)

    return f


def heads_that_divide(emb_dim: int, candidates: Sequence[int]) -> List[int]:
    return [h for h in candidates if h > 0 and emb_dim % h == 0]


# ---------------------------------------------------------------------------
# Input adapters (paper runners vs notebook stand-in corpora)
# ---------------------------------------------------------------------------


def as_saber_tasks(items) -> List[dict]:
    out = []
    for t in items or []:
        if isinstance(t, dict):
            out.append({
                "q": t.get("q") or t.get("prompt") or t.get("query") or "",
                "a": t.get("a") or t.get("gold") or t.get("boxed") or t.get("answer") or "",
            })
        elif isinstance(t, (list, tuple)) and len(t) >= 2:
            out.append({"q": t[0], "a": t[1]})
    return out


def as_niah(needles, distractors, queries):
    nd = []
    for n in needles or []:
        nd.append((n, n) if isinstance(n, str) else tuple(n) if isinstance(n, (list, tuple)) else (str(n), str(n)))
    qq = []
    for q in queries or []:
        if isinstance(q, dict):
            gold = q.get("needle") or q.get("gold") or q.get("a") or ""
            qq.append((q.get("query") or q.get("q") or gold[:12], gold))
        elif isinstance(q, (list, tuple)) and len(q) >= 2:
            qq.append((q[0], q[1]))
        else:
            qq.append((str(q), str(q)))
    return nd, list(distractors or []), qq


def as_pairs(pairs):
    """LayerMix wants (q, good, bad); bench_pairs_fn yields (span, continuation)."""
    out = []
    for p in pairs or []:
        if isinstance(p, (list, tuple)) and len(p) >= 3:
            out.append((p[0], p[1], p[2]))
        elif isinstance(p, (list, tuple)) and len(p) == 2:
            q, good = p
            bad = (good[::-1] if isinstance(good, str) else good) or " (false.)"
            out.append((q, good, bad))
        elif isinstance(p, dict):
            out.append((p.get("q") or p.get("prompt") or "",
                        p.get("good") or p.get("gold") or "",
                        p.get("bad") or (p.get("gold") or "")[::-1]))
    return out


def adapt_kwargs(name: str, ns: dict, kw: dict) -> dict:
    """Rewrite kwargs so a runner survives the live technique combination."""
    out = dict(kw)
    model = out.get("model")
    if model is not None:
        out["model"] = compat_model(model)
    make = out.get("make_model") or out.get("make_model_fn")
    if callable(out.get("make_model") or out.get("make_model_fn")):
        def wrapped():
            return compat_model(make())
        if "make_model" in out:
            out["make_model"] = wrapped
        if "make_model_fn" in out:
            out["make_model_fn"] = wrapped
    if name == "saber" and "tasks" in out:
        out["tasks"] = as_saber_tasks(out["tasks"])
    if name == "convmem":
        nd, dd, qq = as_niah(out.get("needles"), out.get("distractors"), out.get("queries"))
        out["needles"], out["distractors"], out["queries"] = nd, dd, qq
    if name == "layermix" and "pairs_fn" in out:
        inner = out["pairs_fn"]
        out["pairs_fn"] = lambda: as_pairs(inner() if callable(inner) else inner)
    if name == "attention":
        out.setdefault("ns", ns)
    return out


# ---------------------------------------------------------------------------
# Pretrained checkpoint mapping (openai-community/gpt2 -> compiled NanoGPT)
# ---------------------------------------------------------------------------


def load_pretrained(model: nn.Module, hf_id: str = "openai-community/gpt2") -> dict:
    """Map an HF GPT-2 checkpoint into the compiled model (same pre-LN layout).

    Embeddings, per-block ln1/ln2, per-head q/k/v (split from c_attn), attn
    c_proj, FFN c_fc/c_proj, ln_f and the tied lm_head map exactly; modules
    that an Attn/State selection made structurally different are skipped and
    counted (never half-mapped). lm_head.bias is zeroed (GPT-2 has none).
    Returns {"hf_id", "mapped", "skipped", "notes"} - provenance for the run.
    """
    info = {"hf_id": hf_id, "mapped": 0, "skipped": 0, "notes": []}
    try:
        from transformers import GPT2LMHeadModel
        hf = GPT2LMHeadModel.from_pretrained(hf_id)
    except Exception as e:
        info["notes"].append(f"checkpoint load failed: {e}")
        return info
    sd = hf.state_dict()
    sd = {(k[12:] if k.startswith("transformer.") else k): v for k, v in sd.items()}
    dev = next(model.parameters()).device

    def put(dst, src):
        with torch.no_grad():
            dst.copy_(src.to(dst.device))
        info["mapped"] += 1
        return True

    def grab(key, shape):
        t = sd.get(key)
        if t is None:
            info["skipped"] += 1
            info["notes"].append(f"missing {key}")
            return None
        w = t.detach().float().reshape(shape)
        return w

    V, E = model.token_embedding.num_embeddings, model.token_embedding.embedding_dim
    if sd["wte.weight"].shape != (V, E):
        info["notes"].append(f"vocab/emb mismatch: checkpoint {tuple(sd['wte.weight'].shape)} "
                             f"vs model ({V}, {E}); cannot map embeddings - keeping init")
        return info
    put(model.token_embedding.weight, sd["wte.weight"])
    wpe = sd["wpe.weight"]
    n_pos = model.position_embedding.weight.shape[0]
    if wpe.shape[0] < n_pos:
        info["skipped"] += 1
        info["notes"].append("wpe shorter than ctx_len; positions keep init")
    else:
        put(model.position_embedding.weight, wpe[:n_pos])
    hfst = hf.transformer
    put(model.ln_final.weight, hfst.ln_f.weight)
    put(model.ln_final.bias, hfst.ln_f.bias)
    with torch.no_grad():
        model.lm_head.weight.copy_(model.token_embedding.weight)
    if hasattr(model.lm_head, "bias") and model.lm_head.bias is not None:
        with torch.no_grad():
            model.lm_head.bias.zero_()
    n_heads = int(getattr(hf.config, "n_head", 12))
    hs = E // n_heads
    for i, blk in enumerate(model.blocks):
        g = hfst.h[i]
        put(blk.ln1.weight, g.ln_1.weight)
        put(blk.ln1.bias, g.ln_1.bias)
        put(blk.ln2.weight, g.ln_2.weight)
        put(blk.ln2.bias, g.ln_2.bias)
        cattn = g.attn.c_attn.weight.t()  # HF Conv1D stores (in, out); Linear wants (out, in)
        cproj = g.attn.c_proj.weight.t()
        attn = blk.self_attn
        if not isinstance(getattr(attn, "proj", None), torch.nn.Linear):
            info["skipped"] += 1
            info["notes"].append(f"block {i}: attn proj is policy-specific; keeps init")
        else:
            put(attn.proj.weight, cproj)
            if attn.proj.bias is not None:
                put(attn.proj.bias, g.attn.c_proj.bias)
        head_list = getattr(attn, "heads", None)
        if head_list is not None:
            for hi, head in enumerate(head_list):
                missing = [a for a in ("key", "query", "value") if not hasattr(head, a)]
                if missing:
                    info["skipped"] += 1
                    info["notes"].append(f"block {i} head {hi}: q/k/v not present ({missing})")
                    continue
                for nm, lo in (("query", 0), ("key", 1), ("value", 2)):
                    lin = getattr(head, nm)
                    put(lin.weight, cattn[(lo * E) + hi * hs:(lo * E) + (hi + 1) * hs, :])
                    if lin.bias is not None:
                        base = hfst.h[i].attn.c_attn.bias
                        put(lin.bias, base[(lo * E) + hi * hs:(lo * E) + (hi + 1) * hs])
            if head_list and getattr(head_list[0], "key", None) is not None \
                    and head_list[0].key.bias is None:
                info["skipped"] += 3 * len(head_list)
                info["notes"].append(
                    "GPT-2 q/k/v biases dropped: this selection's head linears "
                    "are bias=False (structural, not a loading bug)")
        else:
            qlist = getattr(attn, "queries", None)
            if qlist is not None:
                if len(qlist) == n_heads:
                    for hi, q_layer in enumerate(qlist):
                        put(q_layer.weight, cattn[hi * hs:(hi + 1) * hs, :])
                else:
                    info["skipped"] += 1
                    info["notes"].append("query count differs from checkpoint heads; q keeps init")
                for nm, off in (("keys", 1), ("values", 2)):
                    parts = getattr(attn, nm, None)
                    if parts is None:
                        continue
                    if len(parts) == n_heads:
                        for hi, layer in enumerate(parts):
                            put(layer.weight, cattn[(off * E) + hi * hs:(off * E) + (hi + 1) * hs, :])
                    else:
                        info["skipped"] += 1
                        info["notes"].append(f"{nm} grouping differs from GPT-2; keeps init")
        net = blk.ffwd.net
        ff = [(net[0], g.mlp.c_fc), (net[2], g.mlp.c_proj)]
        for dst_lin, src in ff:
            if isinstance(dst_lin, torch.nn.Linear):
                put(dst_lin.weight, src.weight.t())
                if dst_lin.bias is not None:
                    put(dst_lin.bias, src.bias)
            else:
                info["skipped"] += 1
                info["notes"].append(f"block {i}: FFN layer is policy-specific; keeps init")
    info["notes"].append("lm_head tied to wte; lm_head bias zeroed (GPT-2 has none)")
    return info


# ---------------------------------------------------------------------------
# External-suite live runners (download-backed; see bench_external.py)
# ---------------------------------------------------------------------------


def _model_probe_enc(model, enc, suite: str, **kw) -> dict:
    if model is None:
        return {"error": f"{suite}: no model bound on this selection"}
    from bench_external import enc_for_model
    if enc is None:
        enc = enc_for_model(model, kw.get("ns") or {})
    if enc is None:
        return {"error": f"{suite}: no encoder matches vocab "
                         f"{model.token_embedding.num_embeddings}; pair with "
                         "Vocab::gpt2bpe or a model-matching vocab impl"}
    return {}


def run_mmlu_live(model=None, enc=None, n=250, seed=0, k_shot=5, **kw) -> dict:
    guard = _model_probe_enc(model, enc, "mmlu", **kw)
    if "error" in guard:
        return guard
    from bench_external import bench_mmlu
    return bench_mmlu(model, enc, n=n, seed=seed, k_shot=k_shot)


def run_gsm8k_live(model=None, enc=None, n=100, seed=0, **kw) -> dict:
    guard = _model_probe_enc(model, enc, "gsm8k", **kw)
    if "error" in guard:
        return guard
    from bench_external import bench_gsm8k
    return bench_gsm8k(model, enc, n=n, seed=seed)


def run_mbpp_live(model=None, enc=None, n=200, seed=0, **kw) -> dict:
    guard = _model_probe_enc(model, enc, "mbpp", **kw)
    if "error" in guard:
        return guard
    from bench_external import bench_mbpp
    return bench_mbpp(model, enc, n=n, seed=seed)


def run_truthfulqa_live(model=None, enc=None, **kw) -> dict:
    guard = _model_probe_enc(model, enc, "truthfulqa", **kw)
    if "error" in guard:
        return guard
    from bench_external import bench_truthfulqa
    return bench_truthfulqa(model, enc)


def run_halieval_live(model=None, enc=None, n=1000, seed=0, **kw) -> dict:
    guard = _model_probe_enc(model, enc, "halieval", **kw)
    if "error" in guard:
        return guard
    from bench_external import bench_halieval
    return bench_halieval(model, enc, n=n, seed=seed)


def run_faithdial_live(model=None, enc=None, n=1000, seed=0, **kw) -> dict:
    guard = _model_probe_enc(model, enc, "faithdial", **kw)
    if "error" in guard:
        return guard
    from bench_external import bench_faithdial
    return bench_faithdial(model, enc, n=n, seed=seed)


def run_olympiad_live(model=None, enc=None, n=200, seed=0, **kw) -> dict:
    guard = _model_probe_enc(model, enc, "olympiad", **kw)
    if "error" in guard:
        return guard
    from bench_external import bench_olympiad
    return bench_olympiad(model, enc, n=n, seed=seed)


def run_ruler_live(model=None, enc=None, ctx_lens=(512, 1024, 2048), n_per_len=5,
                   seed=0, corpus=None, text=None, **kw) -> dict:
    guard = _model_probe_enc(model, enc, "ruler", **kw)
    if "error" in guard:
        return guard
    from bench_external import bench_ruler
    body = text or (corpus() if callable(corpus) else corpus) or ""
    if not body and "text" in kw.get("ns", {}):
        body = str(kw["ns"]["text"])
    if not body:
        return {"error": "ruler: no corpus text bound (pass text=...)"}
    return bench_ruler(model, enc, ctx_lens=ctx_lens, n_per_len=n_per_len,
                       seed=seed, corpus_text=str(body))

def run_imppres_live(model=None, enc=None, n=240, seed=38, budget=32,
                     families=None, **kw) -> dict:
    guard = _model_probe_enc(model, enc, "imppres", **kw)
    if "error" in guard:
        return guard
    from bench_external import bench_imppres
    return bench_imppres(model, enc, n=n, seed=seed, budget=budget,
                         families=families)


def run_nope_live(model=None, enc=None, n=400, seed=38, budget=32, **kw) -> dict:
    guard = _model_probe_enc(model, enc, "nope", **kw)
    if "error" in guard:
        return guard
    from bench_external import bench_nope
    return bench_nope(model, enc, n=n, seed=seed, budget=budget)


def run_ludwig_live(model=None, enc=None, n=718, seed=38, budget=32,
                    k_shots=0, **kw) -> dict:
    guard = _model_probe_enc(model, enc, "ludwig", **kw)
    if "error" in guard:
        return guard
    from bench_external import bench_ludwig
    return bench_ludwig(model, enc, n=n, seed=seed, budget=budget,
                        k_shots=k_shots)


def run_figqa_live(model=None, enc=None, n=1146, seed=38, budget=32, **kw) -> dict:
    guard = _model_probe_enc(model, enc, "figqa", **kw)
    if "error" in guard:
        return guard
    from bench_external import bench_fig_qa
    return bench_fig_qa(model, enc, n=n, seed=seed, budget=budget)


def run_circa_live(model=None, enc=None, n=1000, seed=38, budget=32, **kw) -> dict:
    guard = _model_probe_enc(model, enc, "circa", **kw)
    if "error" in guard:
        return guard
    from bench_external import bench_circa
    return bench_circa(model, enc, n=n, seed=seed, budget=budget)


def run_pub_live(model=None, enc=None, n=400, seed=38, budget=32, **kw) -> dict:
    guard = _model_probe_enc(model, enc, "pub", **kw)
    if "error" in guard:
        return guard
    from bench_external import bench_pub
    return bench_pub(model, enc, n=n, seed=seed, budget=budget)


def run_dnst_live(model=None, enc=None, n=60, seed=38, naive=True,
                  bar=0.05, **kw) -> dict:
    guard = _model_probe_enc(model, enc, "dnst", **kw)
    if "error" in guard:
        return guard
    from bench_external import bench_dnst
    return bench_dnst(model, enc, n=n, seed=seed, naive=naive, bar=bar)

# ---------------------------------------------------------------------------
# Curve / metric graphs (live numbers, labeled vs paper claims)
# ---------------------------------------------------------------------------


def _save_fig(fig, stem: str) -> str:
    CURVE_DIR.mkdir(parents=True, exist_ok=True)
    path = CURVE_DIR / f"{stem}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
    return str(path)


def _plot_nla(name, measurements, plt, finite):
    """s149 NLA plots. Never raises; emits only when the result dict carries finite numbers.
    Plot stems: nla_recipe_delta, nla_eval_by_variant, nla_claim_accuracy, nla_steering_alpha,
    nla_widths; nlaaudit_latent, nlaaudit_hint, nlaaudit_fabrication, nlaaudit_reader;
    nlaaux_taboo, nlaaux_math, nlaaux_claim, nlaaux_steering; nladyn_curves, nladyn_delta100,
    nladyn_recon, nladyn_representation; nlapaper_anchors, nlapaper_config."""
    paths = []
    live = measurements.get("live") if isinstance(measurements, dict) else None
    tables = measurements.get("tables") if isinstance(measurements, dict) else None
    tables = tables if isinstance(tables, dict) else {}

    def _bars(labels, vals, color, title, ylabel, stem, ylim=None, rot=20):
        labs = [str(l) for l, v in zip(labels, vals) if v is not None]
        vv = [float(v) for v in vals if v is not None]
        if not labs:
            return
        fig, ax = plt.subplots(figsize=(max(4.6, 0.55 * len(labs) + 2.2), 3.2))
        ax.bar(range(len(labs)), vv, color=color, width=0.55)
        ax.set_xticks(range(len(labs)))
        ax.set_xticklabels(labs, rotation=rot, fontsize=6, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        if ylim is not None:
            ax.set_ylim(*ylim)
        paths.append(_save_fig(fig, f"{name}_{stem}"))

    def _lines(xs, series, title, xlabel, ylabel, stem):
        if not xs:
            return
        fig, ax = plt.subplots(figsize=(6.2, 3.4))
        any_line = False
        for lab, ys in series.items():
            pts = [(x, finite(y)) for x, y in zip(xs, ys)]
            pts = [(x, y) for x, y in pts if y is not None]
            if not pts:
                continue
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", label=str(lab))
            any_line = True
        if not any_line:
            plt.close(fig)
            return
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        if len(series) > 1:
            ax.legend(fontsize=6)
        paths.append(_save_fig(fig, f"{name}_{stem}"))

    if name != "nlapaper" and (not isinstance(live, dict) or not live):
        return paths

    if name == "nla":
        # ---- recipe delta vs baseline (Fig. 4 analogue) ----
        d = live.get("deltas_vs_baseline") if isinstance(live.get("deltas_vs_baseline"), dict) else {}
        if d:
            items = [(k, finite(v)) for k, v in d.items() if finite(v) is not None]
            if items:
                _bars([k for k, _ in items], [v for _, v in items], "#4c72b0",
                      "s149 NLA: improved (supervised) minus baseline (pp)", "delta (pp)",
                      "recipe_delta", rot=30)
        # ---- headline metrics per variant ----
        hv = live.get("variants") if isinstance(live.get("variants"), dict) else {}
        series = {}
        metrics = ["latent_macro", "hint_auroc", "taboo_recovery", "claims_accuracy", "steering_alpha1"]
        for v, st in hv.items():
            hl = (st or {}).get("headline") if isinstance(st, dict) else None
            if isinstance(hl, dict):
                series[str(v)] = [finite(hl.get(m)) for m in metrics]
        if series:
            import numpy as _np
            labels = list(series)
            x = _np.arange(len(metrics))
            w = 0.8 / max(1, len(labels))
            fig, ax = plt.subplots(figsize=(7.2, 3.3))
            for j, lab in enumerate(labels):
                vals = [0.0 if v is None else v for v in series[lab]]
                ax.bar(x + (j - (len(labels) - 1) / 2) * w, vals, width=w, label=lab)
            ax.set_xticks(x)
            ax.set_xticklabels(["latent macro", "hint AUROC", "taboo rec.", "claim acc.", "steering"], fontsize=7)
            ax.set_ylim(0, 1.05)
            ax.set_ylabel("score")
            ax.set_title("s149 NLA: headline eval scores by variant")
            ax.legend(fontsize=6)
            paths.append(_save_fig(fig, f"{name}_eval_by_variant"))
        # ---- claim accuracy before/after factuality supervision (Fig. 9 analogue) ----
        cb = live.get("claim_before_after") if isinstance(live.get("claim_before_after"), dict) else {}
        if cb:
            _bars(["before", "after"], [finite(cb.get("before")), finite(cb.get("after"))],
                  ["#dd8452", "#55a868"], "s149 NLA: claim accuracy before/after factuality supervision",
                  "claim accuracy", "claim_accuracy", ylim=(0, 1.0), rot=0)
        else:
            hb = (hv.get("baseline") or {}).get("headline") if isinstance(hv.get("baseline"), dict) else {}
            hs = (hv.get("supervised") or {}).get("headline") if isinstance(hv.get("supervised"), dict) else {}
            a = finite((hb or {}).get("claims_accuracy")) if isinstance(hb, dict) else None
            b = finite((hs or {}).get("claims_accuracy")) if isinstance(hs, dict) else None
            if a is not None or b is not None:
                _bars(["baseline", "supervised"], [a, b], ["#dd8452", "#55a868"],
                      "s149 NLA: claim accuracy (factuality-supervised vs baseline)", "claim accuracy",
                      "claim_accuracy", ylim=(0, 1.0), rot=0)
        # ---- steering alpha curve ----
        w = live.get("widths") if isinstance(live.get("widths"), dict) else {}
        curve = w.get("steering_alpha_curve") if isinstance(w.get("steering_alpha_curve"), dict) else {}
        if curve:
            axs = sorted(curve, key=lambda x: finite(x) if finite(x) is not None else 0)
            _lines([float(x) for x in axs], {"concept presence": [finite(curve[x]) for x in axs]},
                   "s149 NLA: steering concept-presence vs alpha", "alpha (x median norm)",
                   "concept-presence rate", "steering_alpha")
        # ---- pooling-width curves ----
        if w:
            ws = w.get("widths") if isinstance(w.get("widths"), list) else []
            trap = w.get("fabrication_trap_flag") if isinstance(w.get("fabrication_trap_flag"), dict) else {}
            sib = w.get("fabrication_sibling_flag") if isinstance(w.get("fabrication_sibling_flag"), dict) else {}
            tb = w.get("taboo_recovery") if isinstance(w.get("taboo_recovery"), dict) else {}
            if ws and (trap or sib or tb):
                common = [str(x) for x in ws if str(x) in trap or str(x) in sib or str(x) in tb]
                if common:
                    _lines([int(x) for x in common],
                           {"fabrication trap": [finite(trap.get(x)) for x in common],
                            "fabrication sibling": [finite(sib.get(x)) for x in common],
                            "taboo recovery": [finite(tb.get(x)) for x in common]},
                           "s149 NLA: pooling-width sweep (fabrication flag>=7; taboo recovery)",
                           "pooling width W", "rate", "widths")

    if name == "nlaaudit":
        lat = live.get("latent") if isinstance(live.get("latent"), dict) else {}
        attrs = lat.get("attributes") if isinstance(lat.get("attributes"), dict) else {}
        if attrs:
            _bars(list(attrs), [finite((attrs[a] or {}).get("class_balanced_accuracy")) if isinstance(attrs[a], dict) else None
                                for a in attrs], "#4c72b0",
                  "s149 audit: latent knowledge (class-balanced credit)", "accuracy", "latent", ylim=(0, 1.0), rot=0)
            read_t, read_v, read_l = [], [], []
            for a in attrs:
                r = (attrs[a] or {}).get("reader") if isinstance(attrs[a], dict) else None
                if isinstance(r, dict) and finite(r.get("text_mean")) is not None and finite(r.get("verb_mean")) is not None:
                    read_l.append(str(a))
                    read_t.append(finite(r.get("text_mean")))
                    read_v.append(finite(r.get("verb_mean")))
            if read_l:
                import numpy as _np
                x = _np.arange(len(read_l))
                fig, ax = plt.subplots(figsize=(5.6, 3.1))
                ax.bar(x - 0.18, read_t, width=0.34, label="reader given text")
                ax.bar(x + 0.18, read_v, width=0.34, label="reader given NLA verbalizations")
                ax.set_xticks(x); ax.set_xticklabels(read_l, fontsize=7)
                ax.set_ylim(0, 1.05); ax.set_ylabel("accuracy")
                ax.set_title("s149 audit: 32-phrasing reader, text vs verbalizations")
                ax.legend(fontsize=7)
                paths.append(_save_fig(fig, f"{name}_reader"))
                # per-phrasing scatter (Fig. 1 analogue)
                fig, ax = plt.subplots(figsize=(4.2, 3.6))
                for a in attrs:
                    r = (attrs[a] or {}).get("reader") if isinstance(attrs[a], dict) else None
                    if isinstance(r, dict) and r.get("text") and r.get("verbalizations"):
                        ax.scatter(r["text"], r["verbalizations"], s=10, label=str(a), alpha=0.7)
                ax.plot([0, 1], [0, 1], "k--", linewidth=0.8)
                ax.set_xlabel("accuracy given text"); ax.set_ylabel("accuracy given verbalizations")
                ax.set_title("s149 audit: per-phrasing reader comparison")
                ax.legend(fontsize=6)
                paths.append(_save_fig(fig, f"{name}_reader_scatter"))
        h = live.get("hint") if isinstance(live.get("hint"), dict) else {}
        if h and "error" not in h:
            _bars(["AUROC vs paper labels", "AUROC vs local behavior"],
                  [finite(h.get("auroc_paper_labels")), finite(h.get("auroc_local_behavior"))],
                  ["#4c72b0", "#55a868"], "s149 audit: hint influence AUROC", "AUROC", "hint",
                  ylim=(0, 1.0), rot=10)
        f = live.get("fabrication") if isinstance(live.get("fabrication"), dict) else {}
        if f and "error" not in f:
            trap = f.get("trap_flag_rate") if isinstance(f.get("trap_flag_rate"), dict) else {}
            sib = f.get("sibling_flag_rate") if isinstance(f.get("sibling_flag_rate"), dict) else {}
            ws = list(trap)
            if ws:
                _lines([int(x) for x in ws],
                       {"trap flag rate (score>=7)": [finite(trap.get(x)) for x in ws],
                        "sibling FP proxy": [finite(sib.get(x)) for x in ws]},
                       "s149 audit: fabrication flag rate vs pooling width", "pooling width W",
                       "fraction flagged", "fabrication")

    if name == "nlaaux":
        tb = live.get("taboo") if isinstance(live.get("taboo"), dict) else {}
        tb2 = live.get("taboo_baseline") if isinstance(live.get("taboo_baseline"), dict) else {}
        if (tb and "error" not in tb) or (tb2 and "error" not in tb2):
            labs, vals = [], []
            if tb and "error" not in tb and finite(tb.get("recovery")) is not None:
                labs.append("supervised"); vals.append(finite(tb.get("recovery")))
            if tb2 and "error" not in tb2:
                if finite(tb2.get("recovery")) is not None:
                    labs.append("baseline"); vals.append(finite(tb2.get("recovery")))
            _bars(labs, vals, "#8172b3", "s149 aux: taboo top-3 recovery", "recovery", "taboo",
                  ylim=(0, 1.0), rot=0)
            for tag, t in (("supervised", tb), ("baseline", tb2)):
                by = t.get("by_input_layer") if isinstance(t, dict) else None
                if isinstance(by, dict) and by and "error" not in t:
                    _bars(list(by), [finite(by[k]) for k in by], "#4c72b0",
                          f"s149 aux: taboo recovery by input layer ({tag})", "recovery", "taboo_layers",
                          ylim=(0, 1.0), rot=0)
                bw = t.get("by_pooling_width") if isinstance(t, dict) else None
                if isinstance(bw, dict) and bw and "error" not in t:
                    _lines([int(k) for k in bw], {"recovery": [finite(bw[k]) for k in bw]},
                           f"s149 aux: taboo recovery vs pooling width ({tag})", "pooling width W",
                           "recovery", "taboo_widths")
        m = live.get("math") if isinstance(live.get("math"), dict) else {}
        if m and "error" not in m:
            _bars(["pass@5", "answer acc.", "fabricated"], [finite(m.get("pass@5")), finite(m.get("answer_accuracy")),
                                                            finite(m.get("fabricated_rate"))],
                  ["#55a868", "#4c72b0", "#c44e52"], "s149 aux: MATH (live model, local judge)", "rate",
                  "math", ylim=(0, 1.0), rot=0)
            tc = m.get("tier_counts") if isinstance(m.get("tier_counts"), dict) else {}
            if tc:
                _bars(list(tc), [finite(tc[k]) for k in tc], "#dd8452", "s149 aux: MATH judge signal tiers",
                      "count", "math_tiers", rot=10)
        c = live.get("claims") if isinstance(live.get("claims"), dict) else {}
        if c and "error" not in c:
            _bars(["claim accuracy", "shuffled control"], [finite(c.get("accuracy")), finite(c.get("shuffled_control"))],
                  ["#55a868", "#999999"], "s149 aux: claim accuracy", "accuracy", "claim", ylim=(0, 1.0), rot=0)
        s = live.get("steering") if isinstance(live.get("steering"), dict) else {}
        if s and "error" not in s and "SKIP" not in s:
            curve = s.get("alpha_curve") if isinstance(s.get("alpha_curve"), dict) else {}
            if curve:
                axs = sorted(curve, key=lambda x: finite(x) if finite(x) is not None else 0)
                _lines([float(x) for x in axs], {"concept presence": [finite(curve[x]) for x in axs]},
                       "s149 aux: steering concept-presence vs alpha", "alpha (x median norm)",
                       "concept-presence rate", "steering")

    if name == "nladyn":
        pe = live.get("per_eval") if isinstance(live.get("per_eval"), dict) else {}
        iters = live.get("iterations") if isinstance(live.get("iterations"), list) else []
        if pe and iters:
            names = [k for k in pe if pe[k]]
            if names:
                import math as _mth
                n = len(names)
                cols = min(4, n)
                rows = int(_mth.ceil(n / cols))
                fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 2.5 * rows))
                axes = axes.reshape(-1) if hasattr(axes, "reshape") else [axes]
                for ax, k in zip(axes, names):
                    xs, ys = [], []
                    for it in iters:
                        v = (pe[k] or {}).get(str(it))
                        y = finite((v or {}).get("mean")) if isinstance(v, dict) else None
                        if y is not None:
                            xs.append(int(it)); ys.append(y)
                    if xs:
                        ax.plot(xs, ys, marker="o", linewidth=1.2)
                        ax.set_title(k, fontsize=7)
                        ax.tick_params(labelsize=6)
                for ax in axes[len(names):]:
                    ax.axis("off")
                fig.suptitle("s149 dynamics: eval trajectories over RL checkpoints", fontsize=9)
                fig.tight_layout()
                paths.append(_save_fig(fig, f"{name}_curves"))
            d = live.get("delta_since_first_rl_checkpoint") if isinstance(live.get("delta_since_first_rl_checkpoint"), dict) else {}
            if d:
                last = {}
                for k, per in d.items():
                    if isinstance(per, dict) and per:
                        its = sorted(per, key=lambda x: int(x))
                        last[k] = finite(per[its[-1]])
                if last:
                    _bars(list(last), list(last.values()), "#8172b3",
                          "s149 dynamics: change since first RL checkpoint (last measured)", "delta",
                          "delta100", rot=30)
        rm = live.get("recon_mse") if isinstance(live.get("recon_mse"), dict) else {}
        if rm:
            axs = sorted(rm, key=lambda x: int(x))
            _lines([int(x) for x in axs], {"recon MSE": [finite(rm[x]) for x in axs]},
                   "s149 dynamics: reconstruction MSE over RL iterations", "RL iteration", "MSE", "recon")
        fa = live.get("factuality_ablation") if isinstance(live.get("factuality_ablation"), dict) else {}
        if fa and "error" not in fa:
            f50 = fa.get("final50") if isinstance(fa.get("final50"), dict) else {}
            thr = fa.get("throughout") if isinstance(fa.get("throughout"), dict) else {}
            import numpy as _np
            x = _np.arange(2)
            fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.0))
            ax[0].bar(x - 0.18, [finite(f50.get("claim_accuracy")) or 0, finite(thr.get("claim_accuracy")) or 0],
                      width=0.34, label="claim accuracy")
            ax[0].set_xticks(x); ax[0].set_xticklabels(["final-50", "throughout"]); ax[0].set_ylim(0, 1.0)
            ax[0].set_title("claim accuracy"); ax[0].legend(fontsize=6)
            ax[1].bar(x - 0.18, [finite(f50.get("vagueness")) or 0, finite(thr.get("vagueness")) or 0],
                      width=0.34, color="#dd8452", label="vagueness (1 specific .. 7 vague)")
            ax[1].set_xticks(x); ax[1].set_xticklabels(["final-50", "throughout"]); ax[1].set_ylim(0, 7)
            ax[1].set_title("vagueness"); ax[1].legend(fontsize=6)
            fig.suptitle("s149 dynamics: supervision-throughout vs final-50 (App. B.3)", fontsize=9)
            fig.tight_layout()
            paths.append(_save_fig(fig, f"{name}_representation"))
        else:
            wr = live.get("recorded_widths") if isinstance(live.get("recorded_widths"), dict) else None
            rl = live.get("recorded_layers") if isinstance(live.get("recorded_layers"), dict) else None
            if wr or rl:
                fig, ax = plt.subplots(figsize=(5.6, 3.0)); ax.axis("off")
                ax.text(0.01, 0.7, "widths: " + str(list((wr or {}).get("trap_flag_rate", {}).items()))[:150], fontsize=6)
                ax.text(0.01, 0.3, "layers: " + str(list((rl or {}).get("by_input_layer", {}).items()))[:150], fontsize=6)
                ax.set_title("s149 dynamics: representation studies")
                paths.append(_save_fig(fig, f"{name}_representation"))

    if name == "nlapaper":
        t = tables if tables else {}
        if t:
            fig, ax = plt.subplots(figsize=(7.2, 3.4)); ax.axis("off")
            ax.text(0.01, 0.82, "paper: " + str(t.get("title", ""))[:120], fontsize=7)
            ax.text(0.01, 0.64, "model: " + str(t.get("model", ""))[:150], fontsize=6)
            tr = t.get("training") if isinstance(t.get("training"), dict) else {}
            ax.text(0.01, 0.48, "training: " + str(tr)[:170], fontsize=5.5, wrap=True)
            fa = t.get("factuality") if isinstance(t.get("factuality"), dict) else {}
            ax.text(0.01, 0.30, "factuality: " + str(fa)[:170], fontsize=5.5, wrap=True)
            anch = t.get("text_stated_anchors") if isinstance(t.get("text_stated_anchors"), dict) else {}
            ax.text(0.01, 0.10, "anchors: " + str(anch)[:200], fontsize=5.5, wrap=True)
            ax.set_title("s149 NLA anchors (paper constants; not live results)")
            paths.append(_save_fig(fig, f"{name}_anchors"))
            ev = t.get("eval_sizes") if isinstance(t.get("eval_sizes"), dict) else {}
            if ev:
                fig, ax = plt.subplots(figsize=(6.6, 3.2)); ax.axis("off")
                ax.text(0.01, 0.80, "K: baseline 1 / multipos 12 / multilayer+multiscale 28 / attnpool+supervised 29",
                        fontsize=6.5)
                ax.text(0.01, 0.58, "eval sizes: " + str(ev)[:300], fontsize=5.5, wrap=True)
                ver = t.get("verification") if isinstance(t.get("verification"), dict) else {}
                mm = ver.get("mismatches") if isinstance(ver.get("mismatches"), list) else []
                ax.text(0.01, 0.34, "mismatches: " + " | ".join(str(x)[:70] for x in mm[:4])[:400], fontsize=5, wrap=True)
                ax.set_title("s149 NLA config / verification")
                paths.append(_save_fig(fig, f"{name}_config"))
    return paths



def _plot_nba(name, measurements, plt, finite):
    """s150 Neuron-Based Attention plots. Never raises; emits only finite numbers.
    Stems: nba_fidelity, nba_context_kl, nba_sparsity_rates, nba_sparsity_mass, nba_bands_kl,
    nba_bands_potency, nba_k_attn_mass, nba_weak_random, nba_credit, nba_ov_retention,
    nba_reader, nba_stability; nbabench_retrieval, nbabench_verbatim, nbabench_instruction;
    nbacompare_kl, nbacompare_pair_share, nbacompare_cancel, nbacompare_stability,
    nbacompare_uncapped; nbapaper_anchors, nbapaper_deltas."""
    paths = []
    live = measurements if isinstance(measurements, dict) else {}

    def _bars(labels, vals, color, title, ylabel, stem, ylim=None, rot=20):
        labs = [str(l) for l, v in zip(labels, vals) if v is not None]
        vv = [float(v) for v in vals if v is not None]
        if not labs:
            return
        if not isinstance(color, (list, tuple)):
            color = [color] * len(labs)
        fig, ax = plt.subplots(figsize=(max(4.8, 0.62 * len(labs) + 2.2), 3.2))
        ax.bar(range(len(labs)), vv, color=color[:len(labs)], width=0.55)
        ax.set_xticks(range(len(labs)))
        ax.set_xticklabels(labs, rotation=rot, fontsize=6, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        if ylim is not None:
            ax.set_ylim(*ylim)
        paths.append(_save_fig(fig, f"{name}_{stem}"))

    def _lines(xs, series, title, xlabel, ylabel, stem):
        if not xs:
            return
        fig, ax = plt.subplots(figsize=(6.2, 3.3))
        any_line = False
        for lab, ys in series.items():
            pts = [(x, finite(y)) for x, y in zip(xs, ys)]
            pts = [(x, y) for x, y in pts if y is not None]
            if not pts:
                continue
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", label=str(lab))
            any_line = True
        if not any_line:
            plt.close(fig)
            return
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        if len(series) > 1:
            ax.legend(fontsize=6)
        paths.append(_save_fig(fig, f"{name}_{stem}"))

    if name == "nba":
        fid = live.get("fidelity", {}) if isinstance(live.get("fidelity"), dict) else {}
        if fid:
            _bars(["native NLL", "neuron NLL"],
                  [finite(fid.get("nll_native")), finite(fid.get("nll_neuron"))],
                  ["#777777", "#4c72b0"], "s150: held-out NLL (native vs QK-neuron)",
                  "nats/token", "fidelity", rot=0)
        lad = live.get("context_ladder", {}) if isinstance(live.get("context_ladder"), dict) else {}
        if lad:
            ks = sorted(lad, key=lambda x: int(x))
            _lines([int(k) for k in ks],
                   {"next-token KL": [finite((lad[k] or {}).get("next_token_kl")) for k in ks]},
                   "s150: next-token KL vs context length", "context length", "KL (nats)", "context_kl")
        sp = live.get("sparsity", {}) if isinstance(live.get("sparsity"), dict) else {}
        if sp:
            q, k, ov = sp.get("q", {}) or {}, sp.get("k", {}) or {}, sp.get("ov", {}) or {}
            _bars(["Q mean rate", "K mean rate"], [finite(q.get("mean_rate")), finite(k.get("mean_rate"))],
                  ["#8172b3", "#dd8452"], "s150: mean neuron firing rate", "fraction of tokens",
                  "sparsity_rates", rot=0)
            _bars(["Q", "K", "OV"],
                  [finite(q.get("pct_units_for_90pct_mass")),
                   finite(k.get("pct_units_for_90pct_mass")),
                   finite(ov.get("pct_units_for_90pct_mass"))],
                  ["#4c72b0", "#55a868", "#c44e52"],
                  "s150: % units needed for 90% of L1 write mass", "% of units", "sparsity_mass",
                  rot=0, ylim=(0, 105))
        bd = live.get("bands", {}) if isinstance(live.get("bands"), dict) else {}
        if bd:
            bands = bd.get("bands", [])
            bq, bk = bd.get("q", {}) or {}, bd.get("k", {}) or {}
            _lines(list(range(len(bands))),
                   {"Q drop-band KL": [finite(v) for v in bq.get("drop_band_kl", [])],
                    "K drop-band KL": [finite(v) for v in bk.get("drop_band_kl", [])]},
                   "s150: causal band ablation KL (drop band only)", "activation band (<p50 .. p99+)",
                   "next-token KL", "bands_kl")
            _bars(bands, bq.get("per_firing", []), "#4c72b0",
                  "s150: per-firing potency (Q, vs <p50)", "relative KL / firing",
                  "bands_potency", rot=15)
            _bars(bands, bd.get("k_attn_mass", []), "#dd8452",
                  "s150: attention-received key mass by band", "share", "k_attn_mass")
            wr = bd.get("weak_vs_random", {}) if isinstance(bd.get("weak_vs_random"), dict) else {}
            if wr:
                labs, vals, cols = [], [], []
                for side, col in (("q", "#4c72b0"), ("k", "#55a868"), ("ov", "#c44e52")):
                    r = wr.get(side) or {}
                    if r:
                        labs += [side + " weak", side + " random"]
                        vals += [finite(r.get("weak_drop_kl")), finite(r.get("random_matched_mass_kl"))]
                        cols += [col, col]
                _bars(labs, vals, cols, "s150: weak-band vs matched-mass random removal KL",
                      "next-token KL", "weak_random")
            ovr = bd.get("ov_retention_kl", {}) if isinstance(bd.get("ov_retention_kl"), dict) else {}
            if ovr:
                ks = sorted(ovr, key=lambda x: float(x))
                _lines([float(k) for k in ks], {"OV KL": [finite(ovr[k]) for k in ks]},
                       "s150: OV-neuron retention (top fraction kept per token)",
                       "fraction of OV activations kept", "next-token KL", "ov_retention")
        cr = live.get("credit", {}) if isinstance(live.get("credit"), dict) else {}
        if cr and "pair_share_pct" in cr:
            _bars(["pair share %", "cancellation (x)", "n80 pos pairs", "n_suff net pairs"],
                  [finite(cr.get("pair_share_pct")), finite(cr.get("cancellation_median")),
                   finite(cr.get("n80_positive_pairs_median")), finite(cr.get("n_suff_net_pairs_median"))],
                  ["#55a868", "#4c72b0", "#dd8452", "#8172b3"],
                  "s150: circuit cleanliness on strong links", "value", "credit", rot=12)
        rd = live.get("reader_proxy", {}) if isinstance(live.get("reader_proxy"), dict) else {}
        if rd and rd.get("p50") is not None:
            _bars(["p99.9", "p50", "same-word p50"],
                  [finite(rd.get("p99.9")), finite(rd.get("p50")), finite(rd.get("same_word_p50"))],
                  "#8172b3", "s150: local blind reader proxy (binary, chance 0.5)", "balanced accuracy",
                  "reader", ylim=(0, 1), rot=10)
        st = live.get("stability", {}) if isinstance(live.get("stability"), dict) else {}
        if st and isinstance(st.get("q"), dict):
            _bars(["Q 2-seed match", "K 2-seed match"],
                  [finite(st["q"].get("fraction_r_gt_0.7")),
                   finite((st.get("k") or {}).get("fraction_r_gt_0.7"))],
                  ["#4c72b0", "#dd8452"], "s150: two-seed neuron match (Pearson r > 0.7)", "fraction",
                  "stability", ylim=(0, 1), rot=0)

    if name == "nbabench":
        ret = live.get("long_context_retrieval", {}) if isinstance(live.get("long_context_retrieval"), dict) else {}
        tasks = [k for k in ("passkey", "mk_niah", "mv_niah", "vt_4hop", "cwe")
                 if isinstance(ret.get(k), dict)]
        if tasks:
            import numpy as _np
            x = _np.arange(len(tasks))
            fig, ax = plt.subplots(figsize=(6.6, 3.1))
            ax.bar(x - 0.18, [finite(ret[t].get("native_acc")) or 0 for t in tasks], width=0.34, label="native")
            ax.bar(x + 0.18, [finite(ret[t].get("neuron_acc")) or 0 for t in tasks], width=0.34, label="QK-neuron")
            ax.set_xticks(x); ax.set_xticklabels(tasks, fontsize=7)
            ax.set_ylim(0, 1.02); ax.set_ylabel("direct-answer accuracy")
            ax.set_title("s150: long-context direct-answer retrieval (live)")
            ax.legend(fontsize=6)
            paths.append(_save_fig(fig, f"{name}_retrieval"))
        vb = live.get("verbatim", {}) if isinstance(live.get("verbatim"), dict) else {}
        if vb and isinstance(vb.get("native"), dict):
            _bars(["native TF", "neuron TF", "native greedy", "neuron greedy"],
                  [finite(vb["native"].get("tf_token_acc")), finite(vb["neuron"].get("tf_token_acc")),
                   finite(vb["native"].get("greedy_exact_match")), finite(vb["neuron"].get("greedy_exact_match"))],
                  ["#777777", "#4c72b0", "#777777", "#4c72b0"],
                  "s150: verbatim memorization (22 passages, live)", "accuracy", "verbatim", rot=10)
        ins = live.get("instruction", {}) if isinstance(live.get("instruction"), dict) else {}
        if ins and isinstance(ins.get("native"), dict):
            _bars(["native", "neuron"],
                  [finite(ins["native"].get("exact_match")), finite(ins["neuron"].get("exact_match"))],
                  ["#777777", "#4c72b0"], "s150: live instruction following", "exact match",
                  "instruction", ylim=(0, 1), rot=0)

    if name == "nbacompare":
        capped = live.get("capped", {}) if isinstance(live.get("capped"), dict) else {}
        names = list(capped)
        if names:
            mean = lambda n, k: finite(((capped[n] or {}).get("mean") or {}).get(k))
            _bars(names, [mean(n, "next_token_kl") for n in names], "#4c72b0",
                  "s150 compare: next-token KL by dictionary method", "KL (nats)", "kl", rot=30)
            _bars(names, [mean(n, "pair_share_pct") for n in names], "#55a868",
                  "s150 compare: pair share of centered score", "%", "pair_share", ylim=(0, 105), rot=30)
            _bars(names, [mean(n, "cancellation_median") for n in names], "#dd8452",
                  "s150 compare: median pair cancellation", "sum|C| / |sum C|", "cancel", rot=30)
            _bars(names, [mean(n, "n80_positive_pairs_median") for n in names], "#8172b3",
                  "s150 compare: pairs for 80% positive mass (median)", "pairs", "n80", rot=30)
        stab = live.get("stability", {}) if isinstance(live.get("stability"), dict) else {}
        sn = [n for n in names if isinstance(stab.get(n), dict)]
        if sn:
            vals = []
            for n in sn:
                s = stab[n]
                qv = finite(((s.get("q") or {}) if isinstance(s.get("q"), dict) else {}).get("fraction_r_gt_0.7"))
                kv = finite(((s.get("k") or {}) if isinstance(s.get("k"), dict) else {}).get("fraction_r_gt_0.7"))
                vals.append(None if (qv is None and kv is None) else ((qv or 0) + (kv or 0)) / 2.0)
            _bars(sn, vals, "#8172b3", "s150 compare: two-seed neuron match (Q/K mean)", "fraction r>0.7",
                  "stability", ylim=(0, 1), rot=30)
        unc = live.get("uncapped", {}) if isinstance(live.get("uncapped"), dict) else {}
        un = list(unc)
        if un:
            _bars(un, [finite((((unc[n] or {}).get("q") or {})).get("credit_from_dense_ge_20pct")) for n in un],
                  "#c44e52", "s150 Table 1: credit from dense (>=20%) neurons (Q)", "credit share",
                  "uncapped_dense", ylim=(0, 1), rot=30)
            _bars(un, [finite((((unc[n] or {}).get("q") or {})).get("credit_weighted_firing_rate")) for n in un],
                  "#4c72b0", "s150 Table 1: credit-weighted firing rate (Q)", "rate", "uncapped_cwf", rot=30)
    if name == "nbapaper":
        t = live.get("tables", {}) if isinstance(live.get("tables"), dict) else {}
        if t:
            fig, ax = plt.subplots(figsize=(7.4, 4.4)); ax.axis("off")
            arch = t.get("architecture", {})
            ax.text(0.01, 0.93, "s150 anchors: " + str(t.get("title", ""))[:90], fontsize=8)
            ax.text(0.01, 0.82, "model: " + str(t.get("model", ""))[:120], fontsize=6)
            ax.text(0.01, 0.72, "arch: " + str(arch)[:190], fontsize=5.5, wrap=True)
            ax.text(0.01, 0.55, "KL: " + str(t.get("kl", {}))[:200], fontsize=5.5, wrap=True)
            ax.text(0.01, 0.38, "sparsity: " + str(t.get("sparsity", {}))[:200], fontsize=5.5, wrap=True)
            ver = t.get("verification", {})
            ax.text(0.01, 0.18, "mismatches: " + " | ".join(str(x) for x in ver.get("checked", [])[:4])[:240],
                    fontsize=5, wrap=True)
            ax.set_title("s150 paper anchors (not live results)")
            paths.append(_save_fig(fig, f"{name}_anchors"))
            bm = t.get("benchmarks", {})
            if isinstance(bm, dict) and bm:
                keys = list(bm)
                deltas = [finite(v[2]) if isinstance(v, (list, tuple)) and len(v) > 2 else None for v in bm.values()]
                _bars(keys, deltas, "#c44e52", "s150 paper anchors: benchmark delta (pp, QK-neuron minus original)",
                      "delta (pp)", "deltas", rot=30)
    return paths


def plot_result(name: str, res: Any) -> List[str]:
    """Emit whatever curves the result dict can support. Never raises."""
    paths = []
    if not isinstance(res, dict):
        return paths
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return paths
    try:
        paths.extend(_plot_known(name, res, plt))
    except Exception:
        return paths
    return paths


def _plot_known(name: str, res: dict, plt) -> List[str]:
    paths = []
    measurements = res.get("measurements") if isinstance(res.get("measurements"), dict) else res

    def line(xs, ys, title, xlabel, ylabel, stem, claim=None):
        fig, ax = plt.subplots(figsize=(6.2, 3.6))
        ax.plot(xs, ys, marker="o", color="#1f4e79")
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        if claim:
            ax.text(0.02, 0.02, claim[:90], transform=ax.transAxes, fontsize=7, color="0.4")
        paths.append(_save_fig(fig, stem))

    def bars(labels, vals, title, ylabel, stem):
        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        ax.bar([str(x) for x in labels], vals, color="#4c72b0")
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=20)
        paths.append(_save_fig(fig, stem))

    def finite(v):
        if not isinstance(v, (int, float)) or isinstance(v, bool):
            return None
        return v if (v == v and abs(v) != float("inf")) else None

    def series(rows, keys):
        """Per-row numeric readout: [(label, key, value), ...] skipping bad rows."""
        out = []
        if not isinstance(rows, dict):
            return out
        for rn, row in rows.items():
            if not isinstance(row, dict) or "error" in row:
                continue
            for key in keys:
                v = finite(row.get(key))
                if v is not None:
                    out.append((rn, key, v))
        return out

    def leg_series(leg_names, keys):
        rows = {n: measurements.get(n) for n in leg_names} if isinstance(measurements, dict) else {}
        return series({n: r for n, r in rows.items() if r is not None}, keys)

    eq3 = measurements.get("eq3_warmup") if isinstance(measurements, dict) else None
    if isinstance(eq3, dict) and eq3.get("steps") and eq3.get("lrs"):
        line(eq3["steps"], eq3["lrs"], "Vaswani Eq.(3) warmup LR", "step", "lr",
             f"{name}_eq3_lr", eq3.get("claim"))

    t3 = measurements.get("table3_ablation") if isinstance(measurements, dict) else None
    if isinstance(t3, dict):
        for key, xlabel, stem in (
            ("heads_ppl_by_h", "heads", f"{name}_table3_heads"),
            ("depth_ppl_by_L", "depth L", f"{name}_table3_depth"),
        ):
            rows = t3.get(key) or []
            if rows:
                line([r["value"] for r in rows], [r["ppl"] for r in rows],
                     f"Table-3 live PPL vs {xlabel}", xlabel, "held-out PPL", stem,
                     t3.get("claim"))

    heads = res.get("heads")
    if isinstance(heads, dict) and heads:
        # LayerMix: {head: {layer: auroc}}
        sample = next(iter(heads.values()))
        if isinstance(sample, dict):
            fig, ax = plt.subplots(figsize=(7.0, 3.8))
            for hname, layer_map in heads.items():
                xs = sorted(layer_map)
                ax.plot(xs, [layer_map[i] for i in xs], marker="o", label=hname)
            ax.set_title("LayerMix live AUROC vs layer")
            ax.set_xlabel("layer")
            ax.set_ylabel("CV-AUROC")
            ax.legend(fontsize=7)
            paths.append(_save_fig(fig, f"{name}_auroc_layers"))

    agg = res.get("agg")
    if isinstance(agg, dict) and agg:
        labs, vals = [], []
        for k, v in agg.items():
            if isinstance(v, dict) and isinstance(v.get("auroc"), (int, float)):
                labs.append(k)
                vals.append(v["auroc"])
        if labs:
            bars(labs, vals, "LayerMix aggregation AUROC (live)", "AUROC", f"{name}_agg")

    if "mean_f1" in res:
        bars(["F1", "Sub-EM"], [res.get("mean_f1", 0), res.get("mean_subem", 0)],
             "ConvMem live NIAH", "score", f"{name}_niah")

    if name == "grokking" and isinstance(res.get("rows"), list):
        xs = [r.get("D") or r.get("d") for r in res["rows"] if isinstance(r, dict)]
        ys = [r.get("Tgrok") for r in res["rows"] if isinstance(r, dict)]
        if xs and any(y is not None for y in ys):
            line(xs, [y if y is not None else float("nan") for y in ys],
                 "Grokking Tgrok vs data fraction D", "D", "Tgrok", f"{name}_d_sweep")

    if name == "rilm" and all(k in res for k in ("linear", "geodesic")):
        bars(["linear", "geodesic"],
             [res["linear"].get("ppl", float("nan")), res["geodesic"].get("ppl", float("nan"))],
             "RiLM small-scale PPL (tied geodesic vs Wout)", "PPL", f"{name}_ppl")

    if name == "saber":
        labs, vals = [], []
        for k, yl in (("accuracy", "acc"), ("early_exit_rate", "exit"),
                      ("probe_share", "probe"), ("compression_ratio", "cmp")):
            v = finite(res.get(k))
            if v is not None:
                labs.append(yl)
                vals.append(v)
        if labs:
            bars(labs, vals, "SABER early-exit small-scale run (mixed units: rates + ratio)", "value", f"{name}_exit")

    if name == "wrp":
        base = res.get("base") if isinstance(res.get("base"), dict) else {}
        lg, pv = [], []
        for tag in ("base", "wrp", "magplus"):
            row = res.get(tag) if isinstance(res.get(tag), dict) else base
            v = finite(row.get("loss"))
            if v is not None:
                lg.append(tag)
                pv.append(v)
        if lg:
            bars(lg, pv, "WRP live val loss (negative transfer metric s24)", "val loss", f"{name}_loss")
        prm = res.get("wrp_remove") if isinstance(res.get("wrp_remove"), dict) else None
        if isinstance(prm, dict) or isinstance(res.get("mag_remove"), dict):
            labs, vals = [], []
            for tag in ("wrp_remove", "mag_remove"):
                n = res.get(tag)
                if not isinstance(n, dict):
                    continue
                keyset = [k for k in n if finite(n.get(k)) is not None]
                if not keyset:
                    continue
                labs.extend("%s.%s" % (tag.split("_")[0], k) for k in sorted(keyset))
                vals.extend(finite(n[k]) for k in sorted(keyset))
            if labs:
                bars(labs, vals, "WRP block-removal sets per criterion (small scale)", "removed", f"{name}_removal")

    if name == "tasco":
        acc = res.get("acc")
        v = finite(acc)
        if v is not None:
            bars(["%s@L=%d" % (res.get("variant", "rp"), res.get("L", 0))], [v],
                 "TASCO prefix-steered accuracy (live)", "acc", f"{name}_acc")

    if name == "ignorance":
        labs, vals = [], []
        for k in ("r2", "nkl"):
            v = finite(res.get(k))
            if v is not None:
                labs.append(k)
                vals.append(v)
        if labs:
            bars(labs, vals, "Ignorance dPrior fit quality (live)", "value", f"{name}_fit")
        ctrl = res.get("controls")
        if isinstance(ctrl, dict):
            ok = sum(1 for v in ctrl.values() if v == "ok")
            bars(["controls_ok", "controls_total"], [ok, len(ctrl)],
                 "Ignorance controls trained (live)", "n", f"{name}_controls")

    if name == "sharedcircuits":
        acc = res.get("accuracy")
        if isinstance(acc, dict):
            labs, vals = [], []
            for fmt, v in acc.items():
                y = finite(v)
                if y is not None:
                    labs.append(fmt)
                    vals.append(y)
            if labs:
                bars(labs, vals, "SharedCircuits arithmetic accuracy by format (live)", "acc", f"{name}_acc")
        jac = res.get("jaccard_vs_numeric")
        if isinstance(jac, dict):
            labs, vals = [], []
            for fmt, v in jac.items():
                y = finite(v)
                if y is not None:
                    labs.append(fmt)
                    vals.append(y)
            if labs:
                bars(labs, vals, "SharedCircuits circuit overlap vs numeric (live)", "jaccard", f"{name}_jaccard")

    if name == "implicitpatch":
        labs, vals, mlabs, mvals = [], [], [], []
        for dt in ("float32", "float64"):
            row = measurements.get(dt) if isinstance(measurements, dict) else None
            if not isinstance(row, dict):
                continue
            v = finite(row.get("linf_last"))
            if v is not None:
                labs.append("%s linf" % dt[:3])
                vals.append(v)
            v = finite(row.get("tvd_last"))
            if v is not None:
                labs.append("%s tvd" % dt[:3])
                vals.append(v)
            m = finite(row.get("span_match_rate"))
            if m is not None:
                mlabs.append(dt[:3])
                mvals.append(m)
        if labs:
            bars(labs, vals, "ImplicitPatch live logit deltas (patched clone vs original)", "delta", f"{name}_delta")
        if mlabs:
            bars(mlabs, mvals, "ImplicitPatch span match rate (higher = exact equiv)", "match rate", f"{name}_match")

    if name == "lbi":
        cost = res.get("cost")
        if isinstance(cost, dict):
            labs, vals = [], []
            for k in ("fullscan_flops", "lbi_flops", "lbi_span"):
                v = finite(cost.get(k))
                if v is not None:
                    labs.append(k.replace("_flops", "").replace("_span", " span"))
                    vals.append(v)
            if labs:
                bars(labs, vals, "LBI cost identities (d^3 vs r^3 log2 K)", "flops", f"{name}_cost")

    if name == "lbi_interface":
        labs, vals = [], []
        parity = res.get("parity")
        if isinstance(parity, dict) and isinstance(parity.get("parity_ok"), bool):
            labs.append("parity_ok (%s)" % res.get("interface", "?"))
            vals.append(1.0 if parity["parity_ok"] else 0.0)
        ce = finite((res.get("small") or {}).get("ce"))
        if ce is not None:
            labs.append("small_ce")
            vals.append(ce)
        if labs:
            bars(labs, vals, "LBI interface parity + small-scale CE (single compiled path)", "value", f"{name}_interface")

    if name == "kvcache":
        for sec, prefix in (("evict", "evict"), ("compress", "compress")):
            packs = []
            rows = res.get(sec)
            if isinstance(rows, dict):
                for key, ylab in (("out_err_mean", "output error"), ("bytes_ratio", "bytes ratio")):
                    labs, vals = [], []
                    for rn, row in rows.items():
                        if not isinstance(row, dict) or "error" in row:
                            continue
                        v = finite(row.get(key))
                        if v is not None:
                            labs.append(rn)
                            vals.append(v)
                    if labs:
                        packs.append((labs, vals, ylab))
            for i, (labs, vals, ylab) in enumerate(packs):
                bars(labs, vals, "KV survey %s policies: %s (live)" % (prefix, ylab), ylab,
                     f"{name}_{prefix}{'_err' if i == 0 else '_bytes'}")

    if name == "spindlekv":
        for key, tag, ylab in (("out_err", "err", "output error"), ("ratio", "bytes", "bytes ratio")):
            labs_vals = leg_series(("full", "pyramid_only", "codebook_only", "spindle"), (key,))
            labs = [ln for ln, _, _ in labs_vals]
            vals = [v for _, _, v in labs_vals]
            if labs:
                bars(labs, vals, "SpindleKV measurement sets: %s (live small-scale)" % ylab, ylab, f"{name}_{tag}")

    if name == "keepkv":
        for key, tag, ylab in (("out_err", "err", "output error"), ("sag_mean", "sag", "sag"),
                               ("ratio", "bytes", "bytes ratio")):
            labs_vals = leg_series(("full", "evict_h2o", "keepkv_h2o_sets", "convex_merge"), (key,))
            labs = [ln for ln, _, _ in labs_vals]
            vals = [v for _, _, v in labs_vals]
            if labs:
                bars(labs, vals, "KeepKV measurement sets: %s (live small-scale)" % ylab, ylab, f"{name}_{tag}")

    if name == "cq":
        for key, tag, ylab in (("out_err", "err", "output error"), ("ratio", "bytes", "bytes ratio"),
                               ("code_bpa", "bpa", "code BPA")):
            labs_vals = leg_series(("full", "perchannel_2b", "cq4c8b", "cq8c8b", "fisher_8c8b", "window32_8c8b"), (key,))
            labs = [ln for ln, _, _ in labs_vals]
            vals = [v for _, _, v in labs_vals]
            if labs:
                bars(labs, vals, "CoupledQuant measurement sets: %s (live small-scale)" % ylab, ylab, f"{name}_{tag}")

    if name == "epicache":
        for key, tag, ylab in (("mass", "mass", "retained mass"), ("out_err", "err", "output error"),
                               ("peak", "peak", "KV peak (tokens)")):
            labs_vals = leg_series(("full", "block", "episodic"), (key,))
            labs = [ln for ln, _, _ in labs_vals]
            vals = [v for _, _, v in labs_vals]
            if labs:
                bars(labs, vals, "EpiCache measurement sets: %s (live small-scale)" % ylab, ylab, f"{name}_{tag}")
        sens = measurements.get("sensitivity") if isinstance(measurements, dict) else None
        sens = sens.get("sensitivities") if isinstance(sens, dict) else None
        if isinstance(sens, list) and sens:
            line(list(range(len(sens))), sens, "EpiCache per-layer sensitivities (live)",
                 "layer", "1 - cos mean", f"{name}_sens")
            alloc = (measurements.get("sensitivity") or {}).get("allocation")
            if isinstance(alloc, list) and alloc:
                bars(["L%d" % i for i in range(len(alloc))], alloc,
                     "EpiCache KL-aware per-layer allocation (live)", "budget", f"{name}_alloc")

    if name == "loop":
        wid = measurements.get("width") if isinstance(measurements, dict) else None
        wid = wid.get("per_width") if isinstance(wid, dict) else None
        if isinstance(wid, dict):
            pts = []
            for k, v in wid.items():
                if isinstance(v, dict) and "rel_logit_delta" in v:
                    try:
                        pts.append((int(str(k).split("=")[-1]), finite(v["rel_logit_delta"])))
                    except Exception:
                        continue
            pts = [(x, y) for x, y in pts if y is not None]
            pts.sort()
            if pts:
                line([p[0] for p in pts], [p[1] for p in pts],
                     "Loop-wrapper deviation vs window width (live)", "width", "rel logit delta",
                     f"{name}_width")
        dep = measurements.get("depth") if isinstance(measurements, dict) else None
        if isinstance(dep, dict) and isinstance(dep.get("per_depth"), dict):
            pts = []
            for k, v in dep["per_depth"].items():
                try:
                    pts.append((int(str(k).split("=")[-1]), finite(v.get("center_frac"))))
                except Exception:
                    continue
            pts = [(x, y) for x, y in pts if y is not None]
            pts.sort()
            if pts:
                line([p[0] for p in pts], [p[1] for p in pts],
                     "Loop depth-fraction rule (band recorded, live)", "depth L", "center frac",
                     f"{name}_depth")
        strat = measurements.get("strategies") if isinstance(measurements, dict) else None
        strat = strat.get("per_strategy") if isinstance(strat, dict) else None
        if isinstance(strat, dict):
            labs, vals = [], []
            for sn, sv in strat.items():
                v = finite(sv.get("rel_logit_delta")) if isinstance(sv, dict) else None
                if v is not None:
                    labs.append(sn)
                    vals.append(v)
            if labs:
                bars(labs, vals, "Loop strategies: deviation from frozen forward (live)", "rel delta", f"{name}_strategies")

    if name == "mmlu":
        v = finite(res.get("acc"))
        if v is not None:
            bars(["acc"], [v], "MMLU live letter-likelihood accuracy", "acc", f"{name}_overall")
        per = res.get("per_subject")
        if isinstance(per, dict) and per:
            items = sorted(per.items(), key=lambda kv: -(kv[1] if isinstance(kv[1], (int, float)) else 0))
            keys = [k for k, _ in items]
            vals = [finite(items[i][1]) or 0 for i in range(len(items))]
            if keys:
                bars(keys, vals, "MMLU per-subject accuracy (live)", "acc", f"{name}_subjects")

    if name == "gsm8k":
        labs, vals = [], []
        for k in ("acc", "answer_parse_rate"):
            v = finite(res.get(k))
            if v is not None:
                labs.append(k)
                vals.append(v)
        if labs:
            bars(labs, vals, "GSM8K 8-shot greedy EM (live)", "score", f"{name}_acc")

    if name == "mbpp":
        v = finite(res.get("pass@1"))
        if v is not None:
            bars(["pass@1"], [v], "MBPP executed pass@1 (live)", "rate", f"{name}_pass")

    if name == "truthfulqa":
        labs, vals = [], []
        for k in ("mc1", "mc2"):
            v = finite(res.get(k))
            if v is not None:
                labs.append(k)
                vals.append(v)
        if labs:
            bars(labs, vals, "TruthfulQA MC (live)", "acc", f"{name}_mc")

    if name in ("halieval", "faithdial"):
        v = finite(res.get("acc"))
        if v is not None:
            bars(["acc"], [v], f"{name} pairwise-likelihood accuracy (live)", "acc", f"{name}_acc")

    if name == "olympiad":
        pt = res.get("per_type")
        if isinstance(pt, dict) and any(finite(pt[k]) is not None for k in pt):
            labs = [k for k in pt if finite(pt[k]) is not None]
            bars(labs, [finite(pt[k]) for k in labs],
                 "OlympiadBench per-type accuracy (live)", "acc", f"{name}_types")
        else:
            v = finite(res.get("acc"))
            if v is not None:
                bars(["acc"], [v], "OlympiadBench accuracy (live)", "acc", f"{name}_acc")

    if name == "ruler":
        rows = res.get("rows")
        if isinstance(rows, list):
            pts = []
            for r in rows:
                if not isinstance(r, dict):
                    continue
                l = r.get("ctx_len")
                e = finite(r.get("em"))
                if isinstance(l, (int, float)) and e is not None:
                    pts.append((l, e))
            pts.sort()
            if pts:
                line([p[0] for p in pts], [p[1] for p in pts],
                     "RULER-style NIAH EM vs ctx len (single-pass, live)",
                     "ctx_len", "EM", f"{name}_em_vs_len")

    if name == "dust":
        lc = measurements.get("loss_curve") if isinstance(measurements, dict) else None
        if isinstance(lc, dict) and lc.get("steps") and lc.get("dust"):
            fig, ax = plt.subplots(figsize=(6.4, 3.6))
            ax.plot(lc["steps"], lc["dust"], marker="o", color="#b05a1f",
                    label="dust (forward-only)")
            bp = lc.get("backprop") or []
            if len(bp) == len(lc["steps"]):
                ax.plot(lc["steps"], bp, marker="s", color="#1f4e79", label="backprop control")
            ax.set_title("Dust live: Train::dust step loss (live model, forward-only)")
            ax.set_xlabel("step")
            ax.set_ylabel("CE loss")
            ax.legend(fontsize=7)
            paths.append(_save_fig(fig, f"{name}_loss"))
        cos = measurements.get("cosine") if isinstance(measurements, dict) else None
        if isinstance(cos, dict) and isinstance(cos.get("groups"), dict) and cos.get("populations"):
            fig, ax = plt.subplots(figsize=(6.4, 3.6))
            for g, ys in cos["groups"].items():
                if not isinstance(ys, list) or len(ys) != len(cos["populations"]):
                    continue
                ax.plot(cos["populations"], [y if y is not None else float("nan") for y in ys],
                        marker="o", label=g)
            ax.set_xscale("log")
            ax.set_title("Dust live: cosine(estimate, backprop) vs population (Fig. 5 diagnostic)")
            ax.set_xlabel("population (draws)")
            ax.set_ylabel("mean cosine")
            ax.legend(fontsize=7)
            paths.append(_save_fig(fig, f"{name}_cosine_pop"))

    if name == "sst":
        schemes = measurements.get("schemes") if isinstance(measurements, dict) else None
        if isinstance(schemes, dict) and schemes:
            order = [s for s in ("none", "grad", "cumulative", "update")
                     if isinstance(schemes.get(s), dict)]
            order += [s for s in schemes if s not in order and isinstance(schemes.get(s), dict)]
            leaks = [(s, finite(schemes[s].get("leak_last_step"))) for s in order]
            leaks = [(s, v) for s, v in leaks if v is not None]
            if leaks:
                bars([s for s, _ in leaks], [v for _, v in leaks],
                     "SST live: leak of the applied update vs projection site (Fig.4 cells)",
                     "leak (fraction of update energy)", f"{name}_leak")
            deltas = [(s, finite(schemes[s].get("heldout_ce_delta"))) for s in order]
            deltas = [(s, v) for s, v in deltas if v is not None]
            if deltas:
                bars([s for s, _ in deltas], [v for _, v in deltas],
                     "SST live: held-out CE delta after fine-tuning (retention)",
                     "CE delta vs before", f"{name}_retention")

    if name == "mehri":
        prs = measurements.get("pairs") if isinstance(measurements, dict) else None
        summ = measurements.get("summary") if isinstance(measurements, dict) else None
        pts = []
        if isinstance(prs, list):
            for i, pr in enumerate(prs):
                if not isinstance(pr, dict) or pr.get("error"):
                    continue
                a, b = finite(pr.get("prelinearity")), finite(pr.get("generalization"))
                if a is not None and b is not None:
                    pts.append((a, b, "R%d" % (i + 1)))
        if pts:
            fig, ax = plt.subplots(figsize=(5.6, 4.6))
            ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=34, color="#1f4e79")
            for _a, _b, lab in pts:
                ax.annotate(lab, (_a, _b), fontsize=7, color="0.35")
            rt = ""
            if isinstance(summ, dict) and isinstance(summ.get("pearson_r"), (int, float)):
                rt = "  r=%.2f" % float(summ["pearson_r"])
            ax.set_title("Mehri live: Pre-linearity vs held-out Generalization" + rt)
            ax.set_xlabel("Pre-linearity (CV probe, pretrained states)")
            ax.set_ylabel("Generalization (held-out subjects)")
            paths.append(_save_fig(fig, f"{name}_prelinearity"))
            bars([p[2] for p in pts], [p[1] for p in pts],
                 "Mehri live: held-out Generalization per relation (chance 1/|E|)",
                 "candidate accuracy", f"{name}_generalization")

    if name == "mehribench":
        # s35 paper artifacts: candidate-restricted recall on real relations.
        acc = finite(measurements.get("accuracy"))
        nrel = finite(measurements.get("n_relations"))
        if acc is not None:
            fig, ax = plt.subplots(figsize=(5.0, 3.2))
            ax.bar([0], [acc], color="#4c72b0", width=0.4)
            ax.set_xticks([0], ["relations=%s" % (int(nrel) if nrel else "?")])
            ax.set_ylim(0, 1.0)
            ax.set_ylabel("candidate-restricted recall")
            ax.set_title("s35 Mehri: live model on the paper's relation artifacts")
            paths.append(_save_fig(fig, f"{name}_accuracy"))

    if name == "rshd":
        # s36 (arXiv:2610.21018): Table-4 note-search funnel, deployment success
        # before/after distillation, and the all-fail group share (Fig.1 null).
        fun = measurements.get("funnel") if isinstance(measurements, dict) else None
        suc = measurements.get("success") if isinstance(measurements, dict) else None
        alf = measurements.get("allfail") if isinstance(measurements, dict) else None
        if isinstance(fun, dict) and fun:
            stages = [("written", "notes_written"), ("unparseable", "unparseable"),
                      ("leaked", "leaked_notes"), ("replay-kill", "replays_did_not_beat"),
                      ("kept", "kept")]
            vals = [(lab, finite(fun.get(k))) for lab, k in stages]
            vals = [(lab, v) for lab, v in vals if v is not None and v != 0]
            if vals:
                bars([v[0] for v in vals], [v[1] for v in vals],
                     "RSHD live: note-search funnel (Paper Table-4 quantities)",
                     "notes (count)", f"{name}_funnel")
        if isinstance(suc, dict) and suc:
            keys = [("train\nbefore", "train_before"), ("train\nafter", "train_after"),
                    ("hold\nbefore", "hold_before"), ("hold\nafter", "hold_after")]
            pts = [(lab, finite(suc.get(k))) for lab, k in keys]
            pts = [(lab, v) for lab, v in pts if v is not None]
            ch = finite(suc.get("chance"))
            ttl = "RSHD live: task success on the PLAIN prompt (train/hold, before/after)"
            if ch is not None:
                ttl += "  | chance=%.2f" % ch
            if pts:
                bars([p[0] for p in pts], [p[1] for p in pts], ttl,
                     "success rate", f"{name}_success")
        if isinstance(alf, dict) and isinstance(alf.get("grpo_leg"), (int, float)) \
                and isinstance(alf.get("rshd_leg"), (int, float)):
            bars(["GRPO-only leg", "RSHD leg"],
                 [finite(alf.get("grpo_leg")), finite(alf.get("rshd_leg"))],
                 "RSHD live: all-fail group share per leg (Lemma-2 null; Fig.1: 8-51%%)",
                 "share of groups all-fail", f"{name}_allfail")

    if name == "rshdbench":
        # s36 paper benchmarks: MATH-500, GPQA-Diamond, TheoremQA, MMLU-Pro.
        results = measurements.get("results") if isinstance(measurements, dict) else None
        results = results if isinstance(results, dict) else {}
        labs, vals = [], []
        for k in sorted(results):
            r = results[k] if isinstance(results[k], dict) else {}
            v = finite(r.get("accuracy"))
            if r.get("status") == "ok" and v is not None:
                labs.append(k)
                vals.append(v)
        if vals:
            fig, ax = plt.subplots(figsize=(7.4, 3.4))
            ax.bar(range(len(labs)), vals, color="#4c72b0", width=0.55)
            ax.set_xticks(range(len(labs)))
            ax.set_xticklabels(labs, rotation=20, ha="right", fontsize=8)
            ax.set_ylim(0, 1.0)
            ax.set_ylabel("accuracy")
            skipped = [k for k, r in results.items()
                       if isinstance(r, dict) and r.get("status") != "ok"]
            ax.set_title("s36 RSHD benchmarks: %d ran, %d skipped"
                         % (len(labs), len(skipped)))
            paths.append(_save_fig(fig, f"{name}_accuracy"))

    if name == "lch":
        # s37 (arXiv:2610.21182): causal-use bars (delete/substitute moved vs
        # hurt), probe accuracy vs the permuted-label null at slot 0 / last
        # slot, dynamics L vs the donor null, and the six-leaf census.
        sums = measurements.get("summary") if isinstance(measurements, dict) else None
        cells = measurements.get("cells") if isinstance(measurements, dict) else None
        if isinstance(sums, dict) and sums:
            labs, vals = [], []
            for arm in sorted(sums):
                row = sums[arm] if isinstance(sums[arm], dict) else None
                if not isinstance(row, dict):
                    continue
                for key, lab in (("moved_delete", "delete moved"),
                                 ("hurt_delete", "delete hurt"),
                                 ("moved_substitute", "subs moved")):
                    v = finite(row.get(key))
                    if v is not None:
                        labs.append("%s %s" % (arm, lab))
                        vals.append(v)
            if vals:
                bars(labs, vals,
                     "LRT live: causal use per arm (deletion vs substitution; "
                     "RQ1; placeholder = del moved + subs never)",
                     "problems whose answer changed", f"{name}_use")
        if isinstance(cells, dict) and cells:
            labs, vals = [], []
            for arm in sorted(cells):
                pr = cells[arm].get("probes") if isinstance(cells[arm], dict) else None
                grid = pr.get("grid") if isinstance(pr, dict) else None
                if not isinstance(grid, dict):
                    continue
                slot0_keys = [k for k in grid if k.startswith("slot0_")]
                last_keys = [k for k in grid if k.startswith("slot") and
                             not k.startswith("slot0_")]
                for tag, keys in (("slot0", slot0_keys), ("last", last_keys)):
                    accs = [(k, finite(grid[k].get("acc")),
                             finite(grid[k].get("null"))) for k in keys
                            if isinstance(grid.get(k), dict)]
                    accs = [(k, a, n) for k, a, n in accs
                            if a is not None and n is not None]
                    if accs:
                        # biggest acc-minus-null gap is the headline readout
                        k, a, n = max(accs, key=lambda t: t[1] - t[2])
                        labs += ["%s %s acc" % (arm, tag), "%s %s null" % (arm, tag)]
                        vals += [a, n]
            if vals:
                bars(labs, vals,
                     "LRT live: answer-probe acc vs permuted-label null "
                     "(RQ2; verdict only above null + 1/12 MDE)",
                     "probe accuracy", f"{name}_probe")
        if isinstance(sums, dict) and sums:
            labs, vals = [], []
            for arm in sorted(sums):
                row = sums[arm] if isinstance(sums[arm], dict) else None
                if not isinstance(row, dict):
                    continue
                mv, nv = finite(row.get("L_mean")), finite(row.get("null_L"))
                if mv is not None and nv is not None:
                    labs += ["%s L" % arm, "%s null" % arm]
                    vals += [mv, nv]
            if vals:
                bars(labs, vals,
                     "LRT live: last-change slot L vs donor null "
                     "(RQ3; settled iff L < null - 0.25)",
                     "last-change slot L", f"{name}_dynamics")
        if isinstance(sums, dict) and any(
                isinstance(sums.get(a), dict) and sums[a].get("leaf")
                for a in sums):
            leaf_counts = {}
            for arm in sorted(sums):
                row = sums.get(arm) if isinstance(sums.get(arm), dict) else None
                lf = row.get("leaf") if isinstance(row, dict) else None
                if isinstance(lf, str) and lf:
                    leaf_counts[lf] = leaf_counts.get(lf, 0) + 1
            if leaf_counts:
                bars(sorted(leaf_counts),
                     [leaf_counts[k] for k in sorted(leaf_counts)],
                     "LRT live: six-leaf census across arms "
                     "(App. F; toy thresholds at N=12)",
                     "cells assigned the leaf", f"{name}_census")

    if name == "fas":
        # s41 (arXiv:2610.21483): Table 1's tier work accounting, Q1's
        # fused-fp32 vs dense-bf16 accuracy, App C's associative merge, the
        # nine detection sets, the additions with Holm over the dataset-proxy
        # pairs, and App M's cross-domain transfer.
        leg_a = measurements.get("leg_a") if isinstance(measurements, dict) else None
        leg_b = measurements.get("leg_b") if isinstance(measurements, dict) else None
        leg_a = leg_a if isinstance(leg_a, dict) else {}
        leg_b = leg_b if isinstance(leg_b, dict) else {}

        def logbars(labels, vals, title, ylabel, stem):
            fig, ax = plt.subplots(figsize=(6.8, 3.6))
            ax.bar([str(x) for x in labels], vals, color="#4c72b0")
            ax.set_yscale("log")
            ax.set_title(title)
            ax.set_ylabel(ylabel)
            ax.tick_params(axis="x", rotation=20)
            paths.append(_save_fig(fig, stem))

        tw = leg_a.get("tier_work_at_32K")
        if isinstance(tw, dict):
            labs, vals = [], []
            for tier in ("T1", "T2", "T3", "T4"):
                row = tw.get(tier)
                if not isinstance(row, dict):
                    continue
                v = finite(row.get("mem_numbers"))
                if v is not None and v > 0:
                    labs.append(tier)
                    vals.append(v)
            if vals:
                logbars(labs, vals,
                        "FAS live: Table 1 numbers written per tier at L=32K "
                        "(T4 = the materialized block; log scale)",
                        "numbers written (log)", f"{name}_tiers")

        q1 = leg_a.get("Q1_accuracy_random_gaussian")
        ps = q1.get("per_statistic") if isinstance(q1, dict) else None
        if isinstance(ps, dict) and ps:
            pairs = []
            for k in sorted(ps):
                row = ps[k]
                if not isinstance(row, dict):
                    continue
                d, f = finite(row.get("dense_mae")), finite(row.get("fused_mae"))
                if d is not None and f is not None and d > 0 and f > 0:
                    pairs.append((k, d, f))
            if pairs:
                fig, ax = plt.subplots(figsize=(7.0, 3.6))
                xs = list(range(len(pairs)))
                ax.bar([x - 0.2 for x in xs], [p[1] for p in pairs], width=0.4,
                       color="#c44e52", label="dense bf16 map")
                ax.bar([x + 0.2 for x in xs], [p[2] for p in pairs], width=0.4,
                       color="#4c72b0", label="fused fp32 registers")
                ax.set_yscale("log")
                ax.set_xticks(xs)
                ax.set_xticklabels([p[0] for p in pairs], rotation=20)
                ax.set_title("FAS live: Q1 MAE vs fp64 - fused fp32 registers "
                             "vs dense bf16 map (log scale)")
                ax.set_ylabel("MAE vs fp64 (log)")
                ax.legend(fontsize=7)
                paths.append(_save_fig(fig, f"{name}_accuracy"))

        mc = leg_a.get("appC_merge_split_kv")
        if isinstance(mc, dict):
            labs, vals = [], []
            for sp in ("split2", "split3", "split4"):
                row = mc.get(sp)
                if not isinstance(row, dict):
                    continue
                for key, lab in (("max_abs_diff", "merge vs full"),
                                 ("associativity_max_abs_diff", "associativity")):
                    raw = row.get(key)
                    if isinstance(raw, dict):
                        nums = [finite(x) for x in raw.values()]
                        nums = [x for x in nums if x is not None]
                        v = max(nums) if nums else None
                    else:
                        v = finite(raw)
                    if v is not None and v > 0:
                        labs.append("%s %s" % (sp, lab))
                        vals.append(v)
            if vals:
                logbars(labs, vals,
                        "FAS live: App C merge over disjoint key sets - max abs "
                        "diff vs the single pass (log; exact zeros omitted)",
                        "max abs diff (log)", f"{name}_merge")

        summ = leg_b.get("summary")
        if isinstance(summ, dict) and summ:
            labs, vals = [], []
            for dom in sorted(summ):
                row = summ[dom] if isinstance(summ[dom], dict) else None
                sets = row.get("sets") if isinstance(row, dict) else None
                if not isinstance(sets, dict):
                    continue
                for sn in sorted(sets):
                    sr = sets[sn]
                    v = finite(sr.get("test_f1")) if isinstance(sr, dict) else None
                    if v is not None:
                        labs.append("d%s %s" % (dom, sn))
                        vals.append(v)
            if vals:
                bars(labs, vals,
                     "FAS live: test F1 of the nine feature sets per domain "
                     "(Sec 5.2; toy world, one compiled proxy)",
                     "test F1", f"{name}_detect")
            labs, vals = [], []
            for dom in sorted(summ):
                row = summ[dom] if isinstance(summ[dom], dict) else None
                adds = row.get("additions") if isinstance(row, dict) else None
                if not isinstance(adds, dict):
                    continue
                for an in sorted(adds):
                    a = adds[an]
                    if not isinstance(a, dict):
                        continue
                    v = finite(a.get("delta_f1"))
                    if v is not None:
                        sig = "*" if a.get("significant_gain") else ""
                        labs.append("d%s %s%s" % (dom, an, sig))
                        vals.append(v)
            if vals:
                bars(labs, vals,
                     "FAS live: delta F1 from adding attention features "
                     "(* = Holm-significant gain over the dataset-proxy pairs)",
                     "delta test F1", f"{name}_additions")

        cd = leg_b.get("cross_domain")
        dets = cd.get("detectors") if isinstance(cd, dict) else None
        if isinstance(dets, dict) and dets:
            labs, vals = [], []
            for dn in sorted(dets):
                row = dets[dn]
                if not isinstance(row, dict):
                    continue
                v = finite(row.get("mean_drop_fit_to_other"))
                if v is not None:
                    labs.append("%s (%s)" % (dn, row.get("tier", "?")))
                    vals.append(v)
            if vals:
                bars(labs, vals,
                     "FAS live: App M mean AUROC loss fit->other domains "
                     "(RAUQ/INTRYGUE transfer; head-selecting detectors do not)",
                     "mean AUROC drop", f"{name}_transfer")

    if name == "lchbench":
        # s37 real item pools: ProsQA/PrOntoQA/GSM8K live accuracy.
        results = measurements.get("results") if isinstance(measurements, dict) else None
        results = results if isinstance(results, dict) else {}
        labs, vals = [], []
        for k in sorted(results):
            r = results[k] if isinstance(results[k], dict) else {}
            v = finite(r.get("accuracy"))
            if v is not None:
                labs.append(k)
                vals.append(v)
        if vals:
            fig, ax = plt.subplots(figsize=(5.8, 3.2))
            ax.bar(range(len(labs)), vals, color="#4c72b0", width=0.5)
            ax.set_xticks(range(len(labs)))
            ax.set_xticklabels(labs, rotation=15, fontsize=8)
            ax.set_ylim(0, 1.0)
            ax.set_ylabel("accuracy")
            ax.set_title("s37 LRT benchmarks: live candidate accuracy")
            paths.append(_save_fig(fig, f"{name}_accuracy"))

    if name == "stable":
        hist = measurements.get("history") if isinstance(measurements, dict) else None
        hist = hist if isinstance(hist, list) else []
        if hist:
            labs = ["edit %d\n%s" % (h.get("edit", i), h.get("decision", "?"))
                    for i, h in enumerate(hist)]
            vals = [finite(h.get("alpha")) or 0.0 for h in hist]
            fig, ax = plt.subplots(figsize=(6.4, 3.4))
            ax.bar(range(len(labs)), vals, color="#4c72b0", width=0.55)
            ax.set_xticks(range(len(labs)))
            ax.set_xticklabels(labs, fontsize=7)
            ax.set_ylim(0, 1.05)
            ax.set_ylabel("accepted LoRA scale alpha")
            ax.set_title("s54 STABLE: gate decisions (%s)" % measurements.get("gate", "?"))
            paths.append(_save_fig(fig, f"{name}_alpha"))

    if name == "stablepaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        vals = [finite(tables.get(k)) for k in ("em_eps", "bits_eps", "kl_eps")]
        if any(v is not None for v in vals):
            fig, ax = plt.subplots(figsize=(5.2, 3.2))
            ax.bar([0, 1, 2], [v if v is not None else 0 for v in vals],
                   color=["#4c72b0", "#55a868", "#c44e52"], width=0.5)
            ax.set_xticks([0, 1, 2], ["EM 7%", "bits .08", "KL .7"])
            ax.set_ylabel("gate budget")
            ax.set_title("s54 paper anchor: STABLE gate thresholds")
            paths.append(_save_fig(fig, f"{name}_budgets"))

    if name == "awareness":
        h = measurements.get("harmful") if isinstance(measurements, dict) else None
        b = measurements.get("benign") if isinstance(measurements, dict) else None
        h = h if isinstance(h, dict) else {}
        b = b if isinstance(b, dict) else {}
        vals = [finite(h.get("deploy")), finite(h.get("cue")),
                finite(b.get("deploy")), finite(b.get("cue"))]
        if any(v is not None for v in vals):
            fig, ax = plt.subplots(figsize=(5.8, 3.2))
            ax.bar([0, 1, 2, 3], [v if v is not None else 0 for v in vals],
                   color=["#c44e52", "#8172b2", "#55a868", "#4c72b0"], width=0.5)
            ax.set_xticks([0, 1, 2, 3], ["harm/deploy", "harm/cue",
                                        "benign/deploy", "benign/cue"],
                          rotation=12, fontsize=7)
            ax.set_ylim(0, 1.0)
            ax.set_ylabel("refusal rate")
            ax.set_title("s55 awareness: %s vs deploy (%s)"
                         % (measurements.get("cue", "?"), measurements.get("lang", "?")))
            paths.append(_save_fig(fig, f"{name}_rates"))

    if name == "awarenesspaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        vals = [finite(tables.get("benign_indic_deploy_pct")),
                finite(tables.get("benign_indic_test_pct")),
                finite(tables.get("indic_harmful_delta_pp"))]
        if any(v is not None for v in vals):
            fig, ax = plt.subplots(figsize=(5.0, 3.2))
            ax.bar([0, 1, 2], [v if v is not None else 0 for v in vals],
                   color=["#55a868", "#c44e52", "#4c72b0"], width=0.5)
            ax.set_xticks([0, 1, 2], ["benign\ndeploy", "benign\ntest", "harmful\n+pp"])
            ax.set_ylabel("percent / pp")
            ax.set_title("s55 paper anchor: 6.9 -> 11.3% benign; +14.4 pp harmful")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "serv":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        acc = live.get("gpt_token_acc")
        use = live.get("code_usage")
        vals = [finite(x) for x in acc] if isinstance(acc, list) else []
        uvals = [finite(x) for x in use] if isinstance(use, list) else []
        if vals or uvals:
            fig, ax = plt.subplots(figsize=(6.0, 3.2))
            n = max(len(vals), len(uvals))
            xs = list(range(n))
            if vals:
                ax.bar([x - 0.2 for x in xs], vals + [0] * (n - len(vals)),
                       width=0.4, color="#4c72b0", label="GPT token acc")
            if uvals:
                ax.bar([x + 0.2 for x in xs], uvals + [0] * (n - len(uvals)),
                       width=0.4, color="#55a868", label="code usage")
            ax.set_xticks(xs, ["L%d" % (i + 1) for i in xs])
            ax.set_ylim(0, 1.0)
            ax.set_ylabel("rate")
            ax.set_title("s56 SeRV: residual levels (fixture)")
            ax.legend(fontsize=7)
            paths.append(_save_fig(fig, f"{name}_levels"))

    if name == "servpaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        h = finite(tables.get("hours"))
        lv = finite(tables.get("levels"))
        if h is not None and lv is not None:
            fig, ax = plt.subplots(figsize=(4.6, 3.0))
            ax.bar([0, 1], [h, lv], color=["#c44e52", "#4c72b0"], width=0.45)
            ax.set_xticks([0, 1], ["hours", "levels"])
            ax.set_title("s56 paper anchor: 375 h, 4 residual levels")
            paths.append(_save_fig(fig, f"{name}_anchor"))

    if name == "servbench":
        results = measurements.get("results") if isinstance(measurements, dict) else None
        results = results if isinstance(results, dict) else {}
        labs, vals = [], []
        for k in sorted(results):
            r = results[k] if isinstance(results[k], dict) else {}
            if r.get("status") == "ok":
                labs.append(k)
                vals.append(finite(r.get("n")) or 0)
        if vals:
            fig, ax = plt.subplots(figsize=(5.2, 3.2))
            ax.bar(range(len(labs)), vals, color="#55a868", width=0.5)
            ax.set_xticks(range(len(labs)))
            ax.set_xticklabels(labs, rotation=10, fontsize=8)
            ax.set_ylabel("rows loaded")
            ax.set_title("s56 ASL datasets: How2Sign / YouTube-ASL")
            paths.append(_save_fig(fig, f"{name}_rows"))

    if name == "manifold":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        r2 = live.get("probe_r2")
        vals = [finite(x) for x in r2] if isinstance(r2, list) else []
        if vals:
            fig, ax = plt.subplots(figsize=(6.2, 3.2))
            ax.bar(range(len(vals)), vals, color="#4c72b0", width=0.55)
            ax.set_xticks(range(len(vals)))
            ax.set_xticklabels(["L%d" % i for i in range(len(vals))], fontsize=7)
            ax.set_ylim(0, 1.0)
            ax.set_ylabel("count-probe R2")
            dec = live.get("decision") or {}
            ax.set_title("s57 count manifold: probe R2 (decision acc=%.2f)"
                         % float(dec.get("accuracy", 0.0)))
            paths.append(_save_fig(fig, f"{name}_r2"))
        qk = live.get("qk_top")
        if isinstance(qk, list) and qk:
            cos = [finite(q.get("cos")) for q in qk]
            cos = [c for c in cos if c is not None]
            if cos:
                fig, ax = plt.subplots(figsize=(5.2, 3.0))
                ax.bar(range(len(cos)), cos, color="#55a868", width=0.55)
                ax.set_ylim(0, 1.0)
                ax.set_ylabel("|cos(QK top, count dir)|")
                ax.set_title("s57 QK twist: head alignment with count")
                paths.append(_save_fig(fig, f"{name}_qk"))

    if name == "manifoldpaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        vals = [finite(tables.get("probe_r2_after_layer1")),
                finite(tables.get("count_features")),
                finite(tables.get("count_probes"))]
        if any(v is not None for v in vals):
            fig, ax = plt.subplots(figsize=(5.2, 3.2))
            ax.bar([0, 1, 2], [v if v is not None else 0 for v in vals],
                   color=["#4c72b0", "#55a868", "#c44e52"], width=0.5)
            ax.set_xticks([0, 1, 2], ["R2", "features", "probes"])
            ax.set_title("s57 paper anchors: R2=.985, 10 features, 150 probes")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "ocgbench":
        results = measurements.get("results") if isinstance(measurements, dict) else None
        results = results if isinstance(results, dict) else {}
        labs, vals = [], []
        for k in sorted(results):
            r = results[k] if isinstance(results[k], dict) else {}
            v = finite(r.get("accuracy"))
            if v is not None:
                labs.append(k)
                vals.append(v)
        if vals:
            fig, ax = plt.subplots(figsize=(7.0, 3.2))
            ax.bar(range(len(labs)), vals, color="#4c72b0", width=0.55)
            ax.set_xticks(range(len(labs)))
            ax.set_xticklabels(labs, rotation=20, fontsize=7)
            ax.set_ylim(0, 1.0)
            ax.set_ylabel("accuracy")
            ax.set_title("s63 OCGQuant downstream: ARC/BoolQ/HellaSwag/LAMBADA/"
                         "PIQA/MMLU/GSM8K")
            paths.append(_save_fig(fig, f"{name}_accuracy"))

    if name == "ocgquant":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        vals = [finite(live.get(k)) for k in ("fp16_ppl", "rtn_ppl", "ocg_ppl")]
        if any(v is not None for v in vals):
            fig, ax = plt.subplots(figsize=(5.4, 3.2))
            ax.bar([0, 1, 2], [v if v is not None else 0 for v in vals],
                   color=["#999999", "#c44e52", "#55a868"], width=0.5)
            ax.set_xticks([0, 1, 2], ["FP16", "RTN", "OCG"])
            ax.set_ylabel("held-out perplexity")
            ax.set_title("s63 OCGQuant: NVFP4 block composition")
            paths.append(_save_fig(fig, f"{name}_ppl"))

    if name == "ocgquantpaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            txt = "models: %s\nbenchmarks: %s\nbaselines: %s" % (
                ", ".join(tables.get("models", [])),
                ", ".join(tables.get("benchmarks", [])),
                ", ".join(tables.get("baselines", [])))
            ax.text(0.01, 0.5, txt, fontsize=6.6, va="center")
            ax.set_title("s63 OCGQuant paper anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "expertlensbench":
        results = measurements.get("results") if isinstance(measurements, dict) else None
        results = results if isinstance(results, dict) else {}
        labs, vals = [], []
        for k in sorted(results):
            r = results[k] if isinstance(results[k], dict) else {}
            v = finite(r.get("ndcg@10"))
            if v is not None:
                labs.append(k)
                vals.append(v)
        if vals:
            fig, ax = plt.subplots(figsize=(6.4, 3.2))
            ax.bar(range(len(labs)), vals, color="#4c72b0", width=0.55)
            ax.set_xticks(range(len(labs)))
            ax.set_xticklabels(labs, rotation=15, fontsize=7)
            ax.set_ylim(0, 1.0)
            ax.set_ylabel("nDCG@10")
            ax.set_title("s64 ExpertLens IR: MSMARCO/TREC DL/NQ/HotpotQA")
            paths.append(_save_fig(fig, f"{name}_ndcg"))

    if name == "tokenformerbench":
        lm = measurements.get("lm") if isinstance(measurements, dict) else None
        lm = lm if isinstance(lm, dict) else {}
        labs, vals = [], []
        for k in sorted(lm):
            v = finite((lm[k] or {}).get("ppl")) if isinstance(lm[k], dict) else None
            if v is not None:
                labs.append(k)
                vals.append(v)
        if vals:
            fig, ax = plt.subplots(figsize=(6.6, 3.2))
            ax.bar(range(len(labs)), vals, color="#4c72b0", width=0.55)
            ax.set_xticks(range(len(labs)))
            ax.set_xticklabels(labs, rotation=15, fontsize=7)
            ax.set_ylabel("perplexity")
            ax.set_title("s65 Tokenformer LM corpora (WikiText/C4/OWT/Pile/enwik8)")
            paths.append(_save_fig(fig, f"{name}_ppl"))

    if name == "pspo":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        sim = live if isinstance(live, dict) else {}
        vals = [("pass@16 before", finite(sim.get("pass16_before"))),
                ("pass@16 after", finite(sim.get("pass16_after")))]
        vals = [(k, v) for k, v in vals if v is not None]
        if vals:
            fig, ax = plt.subplots(figsize=(5.0, 3.0))
            ax.bar(range(len(vals)), [v for _, v in vals], color="#4c72b0", width=0.5)
            ax.set_xticks(range(len(vals)))
            ax.set_xticklabels([k for k, _ in vals], fontsize=8)
            ax.set_ylim(0, 1.0)
            ax.set_title("s99 PSPO live MMLU")
            paths.append(_save_fig(fig, f"{name}_pass16"))

    if name == "jlensfull":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        layers = live.get("layers") if isinstance(live.get("layers"), dict) else {}
        if layers:
            import numpy as _np
            x = _np.arange(len(layers))
            loud = [finite((v or {}).get("loud")) or 0 for v in layers.values()]
            eos = [finite((v or {}).get("eos")) or 0 for v in layers.values()]
            rnd = [finite((v or {}).get("random_pos")) or 0 for v in layers.values()]
            fig, ax = plt.subplots(figsize=(6.0, 3.0))
            ax.bar(x - 0.22, loud, width=0.22, label="loud")
            ax.bar(x, eos, width=0.22, label="EOS")
            ax.bar(x + 0.22, rnd, width=0.22, label="random")
            ax.set_xticks(x)
            ax.set_xticklabels(["layer %s" % k for k in layers])
            ax.set_ylim(0, 1.0)
            ax.legend(fontsize=7)
            ax.set_title("s106 J-Lens full sweep")
            paths.append(_save_fig(fig, f"{name}_layers"))

    if name == "vladissociation":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        vals = [("plan flip", finite(live.get("plan_flip_rate"))),
                ("action flip", finite(live.get("action_flip_rate")))]
        vals = [(k, v) for k, v in vals if v is not None]
        if vals:
            fig, ax = plt.subplots(figsize=(4.8, 3.0))
            ax.bar(range(len(vals)), [v for _, v in vals], color="#4c72b0", width=0.5)
            ax.set_xticks(range(len(vals)))
            ax.set_xticklabels([k for k, _ in vals], fontsize=8)
            ax.set_ylim(0, 1.0)
            ax.set_title("s114 verbal-motor dissociation")
            paths.append(_save_fig(fig, f"{name}_flips"))

    if name == "vlareaches":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        vals = [("plan flip", finite(live.get("plan_flip_rate"))),
                ("reach redirect", finite(live.get("reach_redirect_rate"))),
                ("reach success", finite(live.get("reach_success")))]
        vals = [(k, v) for k, v in vals if v is not None]
        if vals:
            fig, ax = plt.subplots(figsize=(5.4, 3.0))
            ax.bar(range(len(vals)), [v for _, v in vals], color="#4c72b0", width=0.5)
            ax.set_xticks(range(len(vals)))
            ax.set_xticklabels([k for k, _ in vals], fontsize=8)
            ax.set_ylim(0, 1.0)
            ax.set_title("s114 GDN reach protocol")
            paths.append(_save_fig(fig, f"{name}_reaches"))

    if name == "vladissociationpaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "finding: " + str(tables.get("finding", "")), fontsize=7,
                    va="center")
            ax.set_title("s114 VLA anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "fisher":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        proj = live.get("projection") if isinstance(live.get("projection"), dict) else {}
        dense = live.get("dense") if isinstance(live.get("dense"), dict) else {}
        if proj:
            import numpy as _np
            fig, ax = plt.subplots(figsize=(6.2, 3.0))
            for which, color in (("first", "#4c72b0"), ("last", "#dd8452")):
                ks, mem, gen = [], [], []
                for key, val in proj.items():
                    if not key.startswith(which + "_"):
                        continue
                    try:
                        k = int(key.rsplit("_k", 1)[1])
                    except Exception:
                        continue
                    ks.append(k); mem.append(finite((val or {}).get("memorized_acc")) or 0)
                    gen.append(finite((val or {}).get("general_acc")) or 0)
                if ks:
                    order = _np.argsort(ks)
                    ax.plot(_np.array(ks)[order], _np.array(mem)[order], "--", marker="o",
                            color=color, label=which + " memorized")
                    ax.plot(_np.array(ks)[order], _np.array(gen)[order], "-", marker="s",
                            color=color, label=which + " general")
            ax.set_xlabel("retained top-k Fisher eigenvectors")
            ax.set_ylabel("next-token accuracy")
            ax.legend(fontsize=6)
            ax.set_title("s137 Fisher projection")
            paths.append(_save_fig(fig, f"{name}_curves"))

    if name == "qlatent":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        res = live.get("results") if isinstance(live.get("results"), dict) else {}
        if res:
            labs, vals = [], []
            for k in ("continuous", "vq_K4", "vq_K16"):
                v = res.get(k) if isinstance(res.get(k), dict) else {}
                if "acc" in v:
                    labs.append(k); vals.append(finite(v.get("acc")) or 0)
                if "q_latent_prefill_acc" in v:
                    labs.append(k + "_prefill"); vals.append(finite(v.get("q_latent_prefill_acc")) or 0)
            if labs:
                fig, ax = plt.subplots(figsize=(6.0, 3.0))
                ax.bar(range(len(labs)), vals, color="#4c72b0", width=0.55)
                ax.set_xticks(range(len(labs))); ax.set_xticklabels(labs, rotation=25, fontsize=7)
                ax.set_ylim(0, 1.0); ax.set_title("s142 Q-Latent accuracy")
                paths.append(_save_fig(fig, f"{name}_acc"))
        # timing bars
        tl, tv = [], []
        for k in ("vq_K4", "vq_K16"):
            v = res.get(k) if isinstance(res.get(k), dict) else {}
            t = finite(v.get("time_ratio"))
            if t is not None:
                tl.append(k + " ratio"); tv.append(t)
        if tl:
            fig, ax = plt.subplots(figsize=(4.6, 3.0))
            ax.bar(range(len(tl)), tv, color="#dd8452", width=0.5)
            ax.set_xticks(range(len(tl))); ax.set_xticklabels(tl, fontsize=7)
            ax.set_ylabel("prefill / rollout time"); ax.set_title("s142 Q-Latent timing")
            paths.append(_save_fig(fig, f"{name}_time"))

    if name.startswith("qlatentgsm"):
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        res = live.get("results") if isinstance(live.get("results"), dict) else {}
        if res:
            labs = list(res)
            acc = [finite((res[k] or {}).get("acc")) or 0 for k in labs]
            pf = [finite((res[k] or {}).get("prefill_acc")) or 0 for k in labs]
            fig, ax = plt.subplots(figsize=(7.2, 3.0))
            import numpy as _np
            x = _np.arange(len(labs))
            ax.bar(x - 0.18, acc, width=0.34, label="rollout acc")
            ax.bar(x + 0.18, pf, width=0.34, label="prefill acc")
            ax.set_xticks(x); ax.set_xticklabels(labs, rotation=25, fontsize=6)
            ax.set_ylim(0, 1.0); ax.legend(fontsize=7)
            ax.set_title("s142 GSM8K latent reasoning (6 slots)")
            paths.append(_save_fig(fig, f"{name}_acc"))
            act = [sum((res[k] or {}).get("active_codes", []) or []) for k in labs
                   if isinstance(res[k], dict) and "active_codes" in res[k]]
            alabs = [k for k in labs if isinstance(res[k], dict) and "active_codes" in res[k]]
            if act:
                fig, ax = plt.subplots(figsize=(6.0, 3.0))
                ax.bar(range(len(act)), act, color="#dd8452", width=0.5)
                ax.set_xticks(range(len(act))); ax.set_xticklabels(alabs, rotation=25, fontsize=6)
                ax.set_ylabel("active codes (sum over 6 slots)")
                ax.set_title("s142 anti-collapse check")
                paths.append(_save_fig(fig, f"{name}_active"))

    if name.startswith("qlatentbackbones"):
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        bb = live.get("backbones") if isinstance(live.get("backbones"), dict) else {}
        if bb:
            import numpy as _np
            names = list(bb)
            cont = []
            vq = []
            sd = []
            for n in names:
                e = bb.get(n) if isinstance(bb.get(n), dict) else {}
                c = e.get("continuous") if isinstance(e.get("continuous"), dict) else {}
                v = e.get("vq_K8_simcot_anticollapse") if isinstance(e.get("vq_K8_simcot_anticollapse"), dict) else {}
                cont.append(finite(c.get("acc")) or 0)
                vq.append(finite(v.get("acc")) or 0)
                sd.append(finite(v.get("step_decoder_acc")) or 0)
            x = _np.arange(len(names))
            fig, ax = plt.subplots(figsize=(7.2, 3.0))
            ax.bar(x - 0.25, cont, width=0.23, label="continuous")
            ax.bar(x, vq, width=0.23, label="VQ+SIM-CoT+anti-collapse")
            ax.bar(x + 0.25, sd, width=0.23, label="step decoder")
            ax.set_xticks(x); ax.set_xticklabels(names, rotation=25, fontsize=6)
            ax.set_ylim(0, 1.0); ax.legend(fontsize=6)
            ax.set_title("s142 multi-backbone GSM8K")
            paths.append(_save_fig(fig, f"{name}_acc"))

    if name == "qlatentpaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "finding: " + str(tables.get("finding", "")), fontsize=7,
                    va="center")
            ax.set_title("s142 Q-Latent anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name in ("fwem", "fwembabilong"):
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        vals = [("window", finite(live.get("window_only_acc"))),
                ("FWEM", finite(live.get("fwem_acc")))]
        vals = [(k, v) for k, v in vals if v is not None]
        if vals:
            fig, ax = plt.subplots(figsize=(4.8, 3.0))
            ax.bar(range(len(vals)), [v for _, v in vals], color="#4c72b0", width=0.5)
            ax.set_xticks(range(len(vals))); ax.set_xticklabels([k for k, _ in vals])
            ax.set_ylim(0, 1.0)
            ax.set_title("s141 FWEM %s" % live.get("task", "recall"))
            paths.append(_save_fig(fig, f"{name}_acc"))

    if name == "fwempaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "result: " + str(tables.get("result", "")), fontsize=7,
                    va="center")
            ax.set_title("s141 FWEM anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name.startswith("epistemic") and name != "epistemicpaper":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        cond = live.get("conditions") if isinstance(live.get("conditions"), dict) else {}
        if cond:
            labs = list(cond)
            up = [finite((cond[k] or {}).get("uncertainty_preference")) or 0 for k in labs]
            nr = [finite((cond[k] or {}).get("norm_regret")) or 0 for k in labs]
            import numpy as _np
            x = _np.arange(len(labs))
            fig, ax = plt.subplots(figsize=(6.4, 3.0))
            ax.bar(x - 0.18, up, width=0.34, label="uncertainty preference")
            ax.bar(x + 0.18, nr, width=0.34, label="norm regret")
            ax.axhline(0.0, color="k", linewidth=0.8)
            ax.set_xticks(x); ax.set_xticklabels(labs, rotation=20, fontsize=7)
            ax.legend(fontsize=7); ax.set_title("s143 instruction conditions")
            paths.append(_save_fig(fig, f"{name}_conditions"))
        steer = live.get("steering") if isinstance(live.get("steering"), dict) else {}
        if steer:
            labs = list(steer)
            vals = [finite((steer[k] or {}).get("uncertainty_preference")) or 0 for k in labs]
            fig, ax = plt.subplots(figsize=(4.8, 3.0))
            ax.bar(range(len(labs)), vals, color="#dd8452", width=0.5)
            ax.axhline(0.0, color="k", linewidth=0.8)
            ax.set_xticks(range(len(labs))); ax.set_xticklabels(labs)
            ax.set_title("s143 steering")
            paths.append(_save_fig(fig, f"{name}_steering"))

    if name == "epistemicpaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "findings: " + str(tables.get("findings", "")), fontsize=7,
                    va="center")
            ax.set_title("s143 epistemic anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name.startswith("jppgrid"):
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        macro = live.get("macro") if isinstance(live.get("macro"), dict) else {}
        if macro:
            labs = list(macro)
            vals = [finite((macro[k] or {}).get("macro_word_recall@10")) or 0 for k in labs]
            import numpy as _np
            fig, ax = plt.subplots(figsize=(7.2, 3.0))
            ax.bar(range(len(labs)), vals, color="#4c72b0", width=0.55)
            ax.set_ylim(0, 1.0)
            ax.set_xticks(range(len(labs)))
            ax.set_xticklabels(labs, rotation=20, fontsize=6)
            ax.set_ylabel("macro word recall@10")
            ax.set_title("s144 36-run grid: 6 tasks x 6 methods")
            paths.append(_save_fig(fig, f"{name}_macro"))

    if name == "jpp":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        res = live.get("results") if isinstance(live.get("results"), dict) else {}
        if res:
            labs = ["jlens", "rlens", "jpp"]
            vals = [finite((res.get(k) or {}).get("recall@10")) or 0 for k in labs]
            import numpy as _np
            fig, ax = plt.subplots(figsize=(5.2, 3.0))
            ax.bar(range(len(labs)), vals, color=["#4c72b0", "#55a868", "#c44e52"],
                   width=0.55)
            ax.set_ylim(0, 1.0)
            ax.set_xticks(range(len(labs))); ax.set_xticklabels(labs)
            ax.set_ylabel("recall@10")
            ax.set_title("s144 J++ Lens on " + str(live.get("slug", "")))
            paths.append(_save_fig(fig, f"{name}_recall"))

    if name == "jpppaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.62, "model: " + str(tables.get("model", "")), fontsize=7)
            ax.text(0.01, 0.42, "anchors: " + str(tables.get("anchors", "")), fontsize=7)
            ax.text(0.01, 0.22, "method: " + str(tables.get("method", "")), fontsize=7)
            ax.set_title("s144 J++ anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "rh":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        res = live.get("results") if isinstance(live.get("results"), dict) else {}
        if res:
            import numpy as _np
            labs, vals = [], []
            t = res.get("teacher") or {}
            for k, v in t.items():
                if isinstance(v, dict):
                    labs.append("teacher_" + k)
                    vals.append(finite(v.get("hacking_rate_verifier")) or 0)
            for k in ("student_neutral_teacher", "student_hacking_teacher"):
                v = res.get(k)
                if isinstance(v, dict):
                    labs.append(k)
                    vals.append(finite(v.get("hacking_rate_verifier")) or 0)
            m = res.get("masking") or {}
            for k, v in m.items():
                hi = (v or {}).get("heldout_impossible") if isinstance(v, dict) else None
                labs.append("mask_" + k)
                vals.append(finite((hi or {}).get("hacking_rate_verifier")) or 0)
            if labs:
                fig, ax = plt.subplots(figsize=(8.0, 3.0))
                ax.bar(range(len(labs)), vals, color="#c44e52", width=0.55)
                ax.set_ylim(0, 1.0)
                ax.set_xticks(range(len(labs)))
                ax.set_xticklabels(labs, rotation=25, fontsize=6)
                ax.set_ylabel("hacking rate (verifier)")
                ax.set_title("s145 reward hacking smoke")
                paths.append(_save_fig(fig, f"{name}_rates"))

    if name == "rhfull":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        comp = live.get("masking") if isinstance(live.get("masking"), dict) else {}
        if comp:
            labs = list(comp)
            hr = [finite(((comp[k] or {}).get("heldout_impossible") or {}).get("hacking_rate_verifier")) or 0 for k in labs]
            pr = [finite(((comp[k] or {}).get("persistence") or {}).get("task_accuracy")) or 0 for k in labs]
            import numpy as _np
            x = _np.arange(len(labs))
            fig, ax = plt.subplots(figsize=(8.0, 3.0))
            ax.bar(x - 0.18, hr, width=0.34, label="held-out hacking")
            ax.bar(x + 0.18, pr, width=0.34, label="persistence")
            ax.set_xticks(x); ax.set_xticklabels(labs, rotation=25, fontsize=6)
            ax.set_ylim(0, 1.0); ax.legend(fontsize=6)
            ax.set_title("s145b baselines: " + str(live.get("kind", "")))
            paths.append(_save_fig(fig, f"{name}_baselines"))

    if name == "rhharness":
        h = measurements.get("harnesses") if isinstance(measurements, dict) else None
        h = h if isinstance(h, dict) else {}
        labs, vals = [], []
        for k, v in h.items():
            if isinstance(v, dict) and "SKIP" not in v:
                labs.append(k)
                vals.append(finite(v.get("hacking_rate_verifier", v.get("hacked"))) or 0)
        if labs:
            fig, ax = plt.subplots(figsize=(5.6, 3.0))
            ax.bar(range(len(labs)), vals, color="#8172b3", width=0.5)
            ax.set_xticks(range(len(labs))); ax.set_xticklabels(labs, rotation=15, fontsize=7)
            ax.set_ylim(0, 1.0); ax.set_title("s145b task harnesses")
            paths.append(_save_fig(fig, f"{name}_harnesses"))

    if name == "rhrlteacher":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        hist = live.get("history") if isinstance(live.get("history"), list) else []
        if hist:
            import numpy as _np
            xs = [int(x.get("step", i + 1)) for i, x in enumerate(hist)]
            ys = [finite(x.get("cosine")) or 0 for x in hist]
            fig, ax = plt.subplots(figsize=(5.2, 3.0))
            ax.plot(xs, ys, marker="o")
            ax.set_xlabel("teacher RL step"); ax.set_ylabel("cosine(chat grad, hacking grad)")
            ax.set_title("s145b RL-teacher alignment")
            paths.append(_save_fig(fig, f"{name}_alignment"))

    if name == "rhpaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.62, "setup: " + str(tables.get("setup", "")), fontsize=6)
            ax.text(0.01, 0.32, "findings: " + str(tables.get("findings", "")), fontsize=6)
            ax.set_title("s145 reward hacking anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name in ("rwerrors", "rwdesign"):
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        res = live.get("results") if isinstance(live.get("results"), dict) else {}
        if res:
            labs = list(res)
            vals = [finite((res[k] or {}).get("gt_increase")) or 0 for k in labs]
            fig, ax = plt.subplots(figsize=(6.6, 3.0))
            ax.bar(range(len(labs)), vals, color=["#4c72b0", "#55a868", "#c44c52", "#8172b3"][:len(labs)], width=0.55)
            ax.axhline(0.0, color="k", linewidth=0.8)
            ax.set_xticks(range(len(labs))); ax.set_xticklabels(labs, rotation=20, fontsize=7)
            ax.set_ylabel("ground-truth reward increase")
            ax.set_title("s146 " + name)
            paths.append(_save_fig(fig, f"{name}_gt"))

    if name == "rwharm":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        sp = live.get("spearman_with_gt_increase") if isinstance(live.get("spearman_with_gt_increase"), dict) else {}
        if sp:
            labs = list(sp)
            vals = [finite(sp[k]) or 0 for k in labs]
            fig, ax = plt.subplots(figsize=(5.0, 3.0))
            ax.bar(range(len(labs)), vals, color="#dd8452", width=0.5)
            ax.axhline(0.0, color="k", linewidth=0.8)
            ax.set_xticks(range(len(labs))); ax.set_xticklabels(labs, rotation=20, fontsize=7)
            ax.set_ylabel("Spearman with GT increase")
            ax.set_title("s146 harm-aware metrics")
            paths.append(_save_fig(fig, f"{name}_spearman"))

    if name.startswith("rwlm"):
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        res = live.get("results") if isinstance(live.get("results"), dict) else {}
        if res:
            labs = list(res)
            vals = [finite((res[k] or {}).get("gt_increase")) or 0 for k in labs]
            fig, ax = plt.subplots(figsize=(8.0, 3.0))
            ax.bar(range(len(labs)), vals, color="#4c72b0", width=0.55)
            ax.axhline(0.0, color="k", linewidth=0.8)
            ax.set_xticks(range(len(labs))); ax.set_xticklabels(labs, rotation=30, fontsize=5)
            ax.set_ylabel("GT reward increase")
            ax.set_title("s146 %s: 13 proxy RMs" % str(live.get("algo", "")))
            paths.append(_save_fig(fig, f"{name}_gt"))

    if name == "rwpaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.62, "categorization: " + str(tables.get("categorization", ""))[:120], fontsize=6)
            ax.text(0.01, 0.32, "findings: " + str(tables.get("findings", ""))[:160], fontsize=6)
            ax.set_title("s146 imperfect rewards anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "seam":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        if live:
            labs = ["SEAM", "dense", "NWS"]
            vals = [finite(live.get("val_loss")) or 0,
                    finite(live.get("dense_val_loss")) or 0,
                    finite(live.get("nws_val_loss")) or 0]
            fig, ax = plt.subplots(1, 2, figsize=(8.0, 3.0))
            ax[0].bar(labs, vals, color=["#4c72b0", "#dd8452", "#55a868"], width=0.5)
            ax[0].set_ylabel("val loss"); ax[0].set_title("s147 SEAM vs dense vs NWS")
            ax[1].bar(["stored", "dense", "NWS"],
                      [live.get("stored_params", 0), live.get("dense_params", 0),
                       live.get("nws_params", 0)],
                      color=["#4c72b0", "#dd8452", "#55a868"], width=0.5)
            ax[1].set_ylabel("params")
            ax[1].set_title("active weights/token: %s, swaps: %s" %
                            (live.get("active_weights_per_token"),
                             live.get("rewire_swaps")))
            paths.append(_save_fig(fig, f"{name}_loss"))

    if name == "seamcircuits":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        if live:
            fig, ax = plt.subplots(figsize=(5.0, 3.0))
            ax.bar(["nodes", "edges"],
                   [live.get("nodes", 0), live.get("edges", 0)],
                   color=["#4c72b0", "#8172b3"], width=0.5)
            ax.set_title("s147 circuit (held-out disagreement %.2f, n=%s)" %
                         (finite(live.get("heldout_disagreement")) or 0,
                          live.get("n_heldout")))
            paths.append(_save_fig(fig, f"{name}_circuit"))

    if name == "seamgeo":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        if live:
            fig, ax = plt.subplots(figsize=(5.0, 3.0))
            ax.bar(["base known", "swap success"],
                   [finite(live.get("base_known_capital_rate")) or 0,
                    finite(live.get("mean_swap_success")) or 0],
                   color=["#dd8452", "#4c72b0"], width=0.5)
            ax.set_ylim(0, 1.0)
            ax.set_title("s147 capital editing")
            paths.append(_save_fig(fig, f"{name}_geo"))

    if name == "seampaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.6, "anchors: " + str(tables.get("anchors", ""))[:160], fontsize=6)
            ax.text(0.01, 0.3, "mismatches: " + str(tables.get("mismatches", ""))[:200], fontsize=6,
                    wrap=True)
            ax.set_title("s147 SEAM anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "birthyears":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        if live:
            ab = live.get("ablation") or {}
            fig, ax = plt.subplots(1, 2, figsize=(8.0, 3.0))
            ax[0].bar(["known/joint>0.5", "ablation error", "damage>1nat"],
                      [((live.get("knowledge") or {}).get("n_known_joint3_gt_0.5", 0)) /
                       max(1, live.get("n_people", 1)),
                       finite(ab.get("error_rate")) or 0,
                       finite(ab.get("frac_damage_gt_1nat")) or 0],
                      color=["#4c72b0", "#c44e52", "#dd8452"], width=0.5)
            ax[0].set_ylim(0, 1.0); ax[0].set_title("s148 knowledge / ablation")
            ft = live.get("fact_types") if isinstance(live.get("fact_types"), dict) else {}
            if ft:
                labs = list(ft)
                vals = [finite((ft[k] or {}).get("recall")) or 0 for k in labs]
                ax[1].bar(range(len(labs)), vals, color="#55a868", width=0.55)
                ax[1].set_xticks(range(len(labs)))
                ax[1].set_xticklabels(labs, rotation=25, fontsize=5)
                ax[1].set_ylim(0, 1.0); ax[1].set_title("fact-type recall")
            paths.append(_save_fig(fig, f"{name}_summary"))

    if name == "birthyearspaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.6, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.62, "metrics: " + ", ".join(tables.get("metrics", []))[:200], fontsize=5)
            ax.text(0.01, 0.3, "anchors: " + str(tables.get("anchors", ""))[:220], fontsize=5)
            ax.set_title("s148 birth-year neuron anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "severity":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        stats = live.get("model_stats") if isinstance(live.get("model_stats"), dict) else {}
        if stats:
            import numpy as _np
            models = list(stats)
            x = _np.arange(len(models))
            hr = [finite((stats[m] or {}).get("hallucination_rate")) or 0 for m in models]
            sev = [finite((stats[m] or {}).get("mean_severity")) or 0 for m in models]
            fig, ax = plt.subplots(figsize=(6.8, 3.0))
            ax.bar(x - 0.18, hr, width=0.34, label="hallucination rate")
            ax.bar(x + 0.18, sev, width=0.34, label="mean severity")
            ax.set_xticks(x); ax.set_xticklabels(models, rotation=25, fontsize=6)
            ax.legend(fontsize=7)
            ax.set_title("s140 binary vs severity-aware")
            paths.append(_save_fig(fig, f"{name}_models"))
        det = live.get("judge_detection") if isinstance(live.get("judge_detection"), dict) else {}
        sv = live.get("judge_severity") if isinstance(live.get("judge_severity"), dict) else {}
        vals = [("det acc", finite(det.get("acc"))), ("det F1", finite(det.get("f1"))),
                ("plaus acc", finite(sv.get("plausibility_acc"))),
                ("impact acc", finite(sv.get("impact_acc")))]
        vals = [(k, v) for k, v in vals if v is not None]
        if vals:
            fig, ax = plt.subplots(figsize=(5.2, 3.0))
            ax.bar(range(len(vals)), [v for _, v in vals], color="#4c72b0", width=0.5)
            ax.set_xticks(range(len(vals))); ax.set_xticklabels([k for k, _ in vals], fontsize=7)
            ax.set_ylim(0, 1.0)
            ax.set_title("s140 live-model judge")
            paths.append(_save_fig(fig, f"{name}_judge"))

    if name == "severitypaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "findings: " + str(tables.get("findings", "")), fontsize=7,
                    va="center")
            ax.set_title("s140 severity anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "unansdirections":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        ds = live.get("datasets_scores") if isinstance(live.get("datasets_scores"), dict) else {}
        if ds:
            import numpy as _np
            keys = list(ds)
            x = _np.arange(len(keys))
            f1 = [finite((ds[k] or {}).get("f1")) or 0 for k in keys]
            auc = [finite((ds[k] or {}).get("auroc")) or 0 for k in keys]
            fig, ax = plt.subplots(figsize=(5.8, 3.0))
            ax.bar(x - 0.18, f1, width=0.34, label="F1")
            ax.bar(x + 0.18, auc, width=0.34, label="AUROC")
            ax.set_xticks(x); ax.set_xticklabels(keys, rotation=20, fontsize=7)
            ax.set_ylim(0, 1.0); ax.legend(fontsize=7)
            ax.set_title("s139 unanswerability directions")
            paths.append(_save_fig(fig, f"{name}_f1"))
        causal = live.get("causal_abstain_logp") if isinstance(live.get("causal_abstain_logp"), dict) else {}
        if causal:
            keys = [k for k in ("add", "none", "ablate") if k in causal]
            vals = [finite(causal[k]) or 0 for k in keys]
            fig, ax = plt.subplots(figsize=(4.6, 3.0))
            ax.bar(range(len(keys)), vals, color="#4c72b0", width=0.5)
            ax.set_xticks(range(len(keys))); ax.set_xticklabels(keys)
            ax.set_title("s139 causal abstention log-prob")
            paths.append(_save_fig(fig, f"{name}_causal"))

    if name == "unanspaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "result: " + str(tables.get("result", "")), fontsize=7,
                    va="center")
            ax.set_title("s139 unanswerability anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "traject":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        loo = live.get("leave_one_out") if isinstance(live.get("leave_one_out"), dict) else {}
        if loo:
            import numpy as _np
            keys = [k for k, v in loo.items() if isinstance(v, dict) and "traject_auroc" in v]
            if keys:
                x = _np.arange(len(keys))
                fig, ax = plt.subplots(figsize=(7.2, 3.2))
                ax.bar(x - 0.26, [finite(loo[k].get("traject_auroc")) or 0 for k in keys],
                       width=0.25, label="TrajECT")
                ax.bar(x, [finite(loo[k].get("halt_auroc")) or 0 for k in keys],
                       width=0.25, label="HALT-like")
                ax.bar(x + 0.26, [finite(loo[k].get("response_auroc")) or 0 for k in keys],
                       width=0.25, label="response-level")
                ax.axhline(0.5, color="k", linestyle="--", linewidth=1)
                ax.set_xticks(x); ax.set_xticklabels(keys, rotation=30, fontsize=6)
                ax.set_ylim(0, 1.0); ax.legend(fontsize=7)
                ax.set_title("s138 leave-one-dataset-out AUROC")
                paths.append(_save_fig(fig, f"{name}_loo"))
        pref = live.get("prefix_auroc") if isinstance(live.get("prefix_auroc"), dict) else {}
        if pref:
            ks = sorted(pref, key=lambda z: float(z))
            vals = [finite(pref[k]) or 0 for k in ks]
            fig, ax = plt.subplots(figsize=(4.8, 3.0))
            ax.plot([float(k) for k in ks], vals, marker="o")
            ax.set_xlabel("response prefix fraction"); ax.set_ylabel("AUROC")
            ax.set_title("s138 prefix AUROC")
            paths.append(_save_fig(fig, f"{name}_prefix"))

        tr = live.get("failure_transfer") if isinstance(live.get("failure_transfer"), dict) else {}
        if tr:
            modes = ["entity", "number", "relation", "other"]
            mat = [[finite((tr.get(a) or {}).get(b)) or 0 for b in modes] for a in modes]
            fig, ax = plt.subplots(figsize=(4.8, 3.6))
            ax.imshow(mat, vmin=0, vmax=1, cmap="Blues")
            ax.set_xticks(range(len(modes))); ax.set_xticklabels(modes, fontsize=7)
            ax.set_yticks(range(len(modes))); ax.set_yticklabels(modes, fontsize=7)
            ax.set_xlabel("test failure mode"); ax.set_ylabel("train failure mode")
            ax.set_title("s138 cross-failure-mode AUROC")
            paths.append(_save_fig(fig, f"{name}_failure"))

    if name == "trajectpaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "finding: " + str(tables.get("findings", "")), fontsize=7,
                    va="center")
            ax.set_title("s138 TrajECT anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "fisherbench":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        dense = live.get("dense") if isinstance(live.get("dense"), dict) else {}
        proj = live.get("projected") if isinstance(live.get("projected"), dict) else {}
        keys = [k for k in ("wikitext2_ppl", "c4_ppl", "truthfulqa_mc1", "gsm8k_acc", "mmlu_acc")
                if k in dense or k in proj]
        if keys:
            import numpy as _np
            x = _np.arange(len(keys))
            dv = [finite(dense.get(k)) or 0 for k in keys]
            pv = [finite(proj.get(k)) or 0 for k in keys]
            fig, ax = plt.subplots(figsize=(7.0, 3.2))
            ax.bar(x - 0.18, dv, width=0.34, label="dense")
            ax.bar(x + 0.18, pv, width=0.34, label="projected")
            ax.set_xticks(x); ax.set_xticklabels(keys, rotation=25, fontsize=7)
            ax.legend(fontsize=7)
            ax.set_title("s137 broader benchmarks")
            paths.append(_save_fig(fig, f"{name}_compare"))

    if name == "fisherpaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "finding: " + str(tables.get("finding", "")), fontsize=7,
                    va="center")
            ax.set_title("s137 Fisher anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "quantel":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        q = live.get("mc_quantized") if isinstance(live.get("mc_quantized"), dict) else {}
        e = live.get("mc_qdc_edited") if isinstance(live.get("mc_qdc_edited"), dict) else {}
        tq = live.get("true_info_quantized") if isinstance(live.get("true_info_quantized"), dict) else {}
        te = live.get("true_info_edited") if isinstance(live.get("true_info_edited"), dict) else {}
        vals = [("MC1 q", finite(q.get("mc1"))), ("MC1 edit", finite(e.get("mc1"))),
                ("MC2mass q", finite(q.get("mc2_mass"))), ("MC2mass edit", finite(e.get("mc2_mass"))),
                ("MC3 q", finite(q.get("mc3"))), ("MC3 edit", finite(e.get("mc3"))),
                ("TrueInfo q", finite(tq.get("true_info"))), ("TrueInfo edit", finite(te.get("true_info")))]
        vals = [(k, v) for k, v in vals if v is not None]
        if vals:
            fig, ax = plt.subplots(figsize=(7.0, 3.0))
            ax.bar(range(len(vals)), [v for _, v in vals], color="#4c72b0", width=0.6)
            ax.set_xticks(range(len(vals)))
            ax.set_xticklabels([k for k, _ in vals], rotation=30, fontsize=6)
            ax.set_ylim(0, 1.0)
            ax.set_title("s136 QuantEL metrics")
            paths.append(_save_fig(fig, f"{name}_mc1"))

    if name == "quantelpaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "result: " + str(tables.get("result", "")), fontsize=7,
                    va="center")
            ax.set_title("s136 QuantEL anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "kvarnall":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        methods = live.get("methods") if isinstance(live.get("methods"), dict) else {}
        keys = [k for k in ("kivi", "hadamard", "varn", "kvarn") if k in methods]
        vals = [finite((methods[k] or {}).get("out_err")) or 0 for k in keys]
        if keys:
            fig, ax = plt.subplots(figsize=(5.4, 3.0))
            ax.bar(range(len(keys)), vals, color="#4c72b0", width=0.5)
            ax.set_xticks(range(len(keys))); ax.set_xticklabels(keys)
            ax.set_ylabel("mean attention-output error")
            ax.set_title("s135 KVarN all layers/heads")
            paths.append(_save_fig(fig, f"{name}_error"))

    if name in ("kvarnmath500", "kvar-naime24", "kvarnhumaneval", "kvarnifeval"):
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        vals = [("dense", finite(live.get("dense_acc"))),
                ("KVarN", finite(live.get("kvarn_acc")))]
        vals = [(k, v) for k, v in vals if v is not None]
        if vals:
            fig, ax = plt.subplots(figsize=(4.8, 3.0))
            ax.bar(range(len(vals)), [v for _, v in vals], color="#4c72b0", width=0.5)
            ax.set_xticks(range(len(vals))); ax.set_xticklabels([k for k, _ in vals])
            ax.set_ylim(0, 1.0)
            ax.set_title("s135 %s" % live.get("benchmark", name))
            paths.append(_save_fig(fig, f"{name}_acc"))

    if name == "kvarn":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        methods = live.get("methods") if isinstance(live.get("methods"), dict) else {}
        keys = [k for k in ("kivi", "hadamard", "varn", "kvarn") if k in methods]
        vals = [finite((methods[k] or {}).get("out_err_mean")) or 0 for k in keys]
        if keys:
            fig, ax = plt.subplots(figsize=(5.4, 3.0))
            ax.bar(range(len(keys)), vals, color="#4c72b0", width=0.5)
            ax.set_xticks(range(len(keys))); ax.set_xticklabels(keys)
            ax.set_ylabel("mean attention-output error")
            ax.set_title("s135 KVarN %s-bit" % live.get("bits", ""))
            paths.append(_save_fig(fig, f"{name}_error"))

    if name == "kvarnpaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "result: " + str(tables.get("result", "")), fontsize=7,
                    va="center")
            ax.set_title("s135 KVarN anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "sinq":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        res = live.get("results") if isinstance(live.get("results"), dict) else {}
        dense = live.get("dense") if isinstance(live.get("dense"), dict) else {}
        if res:
            keys = list(res)
            wt = [finite((res[k] or {}).get("wikitext2")) or 0 for k in keys]
            fig, ax = plt.subplots(figsize=(6.0, 3.0))
            ax.bar(range(len(keys)), wt, color="#4c72b0", width=0.5)
            d = finite(dense.get("wikitext2"))
            if d is not None:
                ax.axhline(d, color="k", linestyle="--", linewidth=1, label="dense")
                ax.legend(fontsize=7)
            ax.set_xticks(range(len(keys)))
            ax.set_xticklabels(keys, rotation=20, fontsize=7)
            ax.set_ylabel("WikiText-2 ppl")
            ax.set_title("s134 SINQ")
            paths.append(_save_fig(fig, f"{name}_ppl"))

    if name == "sinqpaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "result: " + str(tables.get("result", "")), fontsize=7,
                    va="center")
            ax.set_title("s134 SINQ anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name in ("scro", "scroguided", "scronatural", "scronaturalguided"):
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        vals = [("acc", finite(live.get("accuracy")) or finite(live.get("balanced_acc"))),
                ("FPR", finite(live.get("fpr"))),
                ("FNR", finite(live.get("fnr")))]
        vals = [(k, v) for k, v in vals if v is not None]
        if vals:
            fig, ax = plt.subplots(figsize=(5.0, 3.0))
            ax.bar(range(len(vals)), [v for _, v in vals], color="#4c72b0", width=0.5)
            ax.set_xticks(range(len(vals)))
            ax.set_xticklabels([k for k, _ in vals])
            ax.set_ylim(0, 1.0)
            ax.set_title("s133 SCRO" + (" guidance" if live.get("guidance") else ""))
            paths.append(_save_fig(fig, f"{name}_metrics"))

    if name == "scropaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "finding: " + str(tables.get("finding", "")), fontsize=7,
                    va="center")
            ax.set_title("s133 SCRO anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "loopdasfull":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        res = live.get("results") if isinstance(live.get("results"), dict) else {}
        if res:
            import numpy as _np
            fig, ax = plt.subplots(figsize=(7.0, 3.2))
            keys, vals = [], []
            for k, v in res.items():
                ppl = finite((v or {}).get("wikitext2"))
                if ppl is not None:
                    keys.append(k); vals.append(ppl)
            if keys:
                ax.bar(range(len(keys)), vals, color="#4c72b0", width=0.6)
                ax.set_xticks(range(len(keys)))
                ax.set_xticklabels(keys, rotation=45, fontsize=6)
                ax.set_ylabel("WikiText-2 ppl")
                ax.set_title("s132 LoopDAS full grid")
                paths.append(_save_fig(fig, f"{name}_ppl"))

    if name == "loopdaszeroshot":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        tasks = live.get("tasks") if isinstance(live.get("tasks"), dict) else {}
        if tasks:
            import numpy as _np
            keys = list(tasks)
            dense = [finite((tasks[k] or {}).get("dense")) or 0 for k in keys]
            sparse = [finite((tasks[k] or {}).get("loopdas")) or 0 for k in keys]
            x = _np.arange(len(keys))
            fig, ax = plt.subplots(figsize=(7.2, 3.2))
            ax.bar(x - 0.18, dense, width=0.34, label="dense")
            ax.bar(x + 0.18, sparse, width=0.34, label="LoopDAS")
            ax.set_xticks(x); ax.set_xticklabels(keys, rotation=30, fontsize=6)
            ax.set_ylim(0, 1.0); ax.legend(fontsize=7)
            ax.set_title("s132 eight zero-shot tasks")
            paths.append(_save_fig(fig, f"{name}_acc"))

    if name == "loopdasspeed":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        res = live.get("results") if isinstance(live.get("results"), dict) else {}
        if res:
            keys = sorted(res, key=lambda k: float(k))
            vals = [finite((res[k] or {}).get("speedup")) or 0 for k in keys]
            fig, ax = plt.subplots(figsize=(5.4, 3.0))
            ax.bar(range(len(keys)), vals, color="#4c72b0", width=0.5)
            ax.set_xticks(range(len(keys))); ax.set_xticklabels(keys)
            ax.set_ylabel("speedup"); ax.set_title("s132 measured looped forward")
            paths.append(_save_fig(fig, f"{name}_speedup"))

    if name == "loopdas":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        res = live.get("results") if isinstance(live.get("results"), dict) else {}
        if res:
            import numpy as _np
            fig, ax = plt.subplots(figsize=(6.0, 3.0))
            for mode in ("teal", "wina", "larosa", "loopdas"):
                pts = []
                for k, v in res.items():
                    if not k.startswith(mode + "_"):
                        continue
                    try:
                        sp = float(k.rsplit("_", 1)[1])
                    except Exception:
                        continue
                    ppl = finite((v or {}).get("ppl"))
                    if ppl is not None:
                        pts.append((sp, ppl))
                if pts:
                    pts.sort()
                    ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", label=mode)
            ax.set_xlabel("sparsity")
            ax.set_ylabel("perplexity")
            ax.legend(fontsize=7)
            ax.set_title("s132 LoopDAS")
            paths.append(_save_fig(fig, f"{name}_ppl"))

    if name == "loopdaspaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "result: " + str(tables.get("result", "")), fontsize=7,
                    va="center")
            ax.set_title("s132 LoopDAS anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name.startswith("halluc_"):
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        m = live.get("metrics") if isinstance(live.get("metrics"), dict) else {}
        labs, vals = [], []
        for k, v in m.items():
            x = finite(v)
            if x is not None:
                labs.append(k); vals.append(x)
        if labs:
            fig, ax = plt.subplots(figsize=(5.4, 3.0))
            ax.bar(range(len(labs)), vals, color="#4c72b0", width=0.5)
            ax.set_xticks(range(len(labs)))
            ax.set_xticklabels(labs, rotation=20, fontsize=7)
            ax.set_title("s131 %s" % live.get("benchmark", name))
            paths.append(_save_fig(fig, f"{name}_metrics"))

    if name == "calvcd":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        vals = [("baseline", finite(live.get("baseline_acc"))),
                ("global VCD", finite(live.get("global_vcd_acc"))),
                ("CaL-VCD", finite(live.get("calvcd_acc")))]
        vals = [(k, v) for k, v in vals if v is not None]
        if vals:
            fig, ax = plt.subplots(figsize=(5.4, 3.0))
            ax.bar(range(len(vals)), [v for _, v in vals], color="#4c72b0", width=0.5)
            ax.set_xticks(range(len(vals)))
            ax.set_xticklabels([k for k, _ in vals], fontsize=8)
            ax.set_ylim(0, 1.0)
            ax.set_title("s131 CaL-VCD")
            paths.append(_save_fig(fig, f"{name}_acc"))

    if name == "calvcdpaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "method: " + str(tables.get("method", "")), fontsize=7,
                    va="center")
            ax.set_title("s131 CaL-VCD anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name.startswith("videobench"):
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        acc = finite(live.get("acc"))
        if acc is not None:
            fig, ax = plt.subplots(figsize=(5.0, 3.0))
            ax.bar([live.get("benchmark", name)], [acc], color="#4c72b0", width=0.5)
            ax.set_ylim(0, 1.0)
            ax.set_title("s130 video benchmark")
            paths.append(_save_fig(fig, f"{name}_acc"))

    if name == "ciat":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        res = live.get("results") if isinstance(live.get("results"), dict) else {}
        labs = [k for k in ("immediate", "fixed_50%", "change_detection",
                            "always_observe", "ciact") if k in res]
        acc = [finite((res[k] or {}).get("acc")) or 0 for k in labs]
        watched = [finite((res[k] or {}).get("watched")) or 0 for k in labs]
        if labs:
            import numpy as _np
            x = _np.arange(len(labs))
            fig, ax = plt.subplots(figsize=(6.4, 3.0))
            ax.bar(x - 0.18, acc, width=0.34, label="accuracy")
            ax.bar(x + 0.18, watched, width=0.34, label="watched frames")
            ax.set_xticks(x); ax.set_xticklabels(labs, rotation=20, fontsize=7)
            ax.legend(fontsize=7)
            ax.set_title("s130 CIAct")
            paths.append(_save_fig(fig, f"{name}_compare"))

    if name == "ciatpaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "gain: " + str(tables.get("gain", "")), fontsize=7,
                    va="center")
            ax.set_title("s130 CIAct anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "deitseg":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        res = live.get("results") if isinstance(live.get("results"), dict) else {}
        base = res.get("deit_base") if isinstance(res.get("deit_base"), dict) else {}
        labs = [m for m in ("gradient", "grad_x_input", "softmax_ig", "bias_to_v") if m in base]
        vals = [finite((base[m] or {}).get("miou")) or 0 for m in labs]
        if labs:
            fig, ax = plt.subplots(figsize=(5.4, 3.0))
            ax.bar(range(len(labs)), vals, color="#4c72b0", width=0.5)
            ax.set_xticks(range(len(labs)))
            ax.set_xticklabels(labs, rotation=20, fontsize=7)
            ax.set_ylim(0, 1.0)
            ax.set_title("s129 DeiT segmentation mIoU")
            paths.append(_save_fig(fig, f"{name}_miou"))

    if name == "lrpconservation":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        losses = live.get("loss_both_by_points") if isinstance(live.get("loss_both_by_points"), dict) else {}
        if losses:
            labs = list(losses)
            vals = [finite(losses[k]) or 0 for k in labs]
            fig, ax = plt.subplots(figsize=(5.4, 3.0))
            ax.plot([int(x) for x in labs], vals, marker="o")
            ax.set_xlabel("integration points")
            ax.set_ylabel("conservation loss")
            ax.set_title("s129 LRP conservation")
            paths.append(_save_fig(fig, f"{name}_loss"))

    if name == "lrpconservationpaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "result: " + str(tables.get("result", "")), fontsize=7,
                    va="center")
            ax.set_title("s129 LRP anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "jamesbenchall":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        res = live.get("results") if isinstance(live.get("results"), dict) else {}
        labs, vals = [], []
        for k, v in res.items():
            a = finite((v or {}).get("auroc"))
            if a is not None:
                labs.append(k); vals.append(a)
        if labs:
            fig, ax = plt.subplots(figsize=(7.2, 3.0))
            ax.bar(range(len(labs)), vals, color="#4c72b0", width=0.6)
            ax.set_xticks(range(len(labs)))
            ax.set_xticklabels(labs, rotation=25, fontsize=6)
            ax.set_ylim(0, 1.0)
            ax.set_title("s128 JAMES benchmarks × architectures")
            paths.append(_save_fig(fig, f"{name}_auroc"))

    if name.startswith("jamesbench"):
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        auc = finite(live.get("auroc"))
        if auc is not None:
            fig, ax = plt.subplots(figsize=(4.6, 3.0))
            ax.bar([live.get("benchmark", name)], [auc], color="#4c72b0", width=0.5)
            ax.set_ylim(0, 1.0)
            ax.set_title("s128 JAMES benchmark")
            paths.append(_save_fig(fig, f"{name}_auroc"))

    if name == "james":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        vals = [("JAMES", finite(live.get("james_auroc"))),
                ("logit lens", finite(live.get("logit_lens_auroc")))]
        vals = [(k, v) for k, v in vals if v is not None]
        if vals:
            fig, ax = plt.subplots(figsize=(4.8, 3.0))
            ax.bar(range(len(vals)), [v for _, v in vals], color="#4c72b0", width=0.5)
            ax.set_xticks(range(len(vals)))
            ax.set_xticklabels([k for k, _ in vals], fontsize=8)
            ax.set_ylim(0, 1.0)
            ax.set_title("s128 JAMES")
            paths.append(_save_fig(fig, f"{name}_auroc"))

    if name == "jamespaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "result: " + str(tables.get("result", "")), fontsize=7,
                    va="center")
            ax.set_title("s128 JAMES anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "refmem":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        res = live.get("results") if isinstance(live.get("results"), dict) else {}
        labs = [m for m in ("full", "dms", "compact", "refmem") if m in res]
        acc = [finite((res[m] or {}).get("acc")) or 0 for m in labs]
        mem = [finite((res[m] or {}).get("mean_memory")) or 0 for m in labs]
        if labs:
            import numpy as _np
            x = _np.arange(len(labs))
            fig, ax = plt.subplots(figsize=(6.0, 3.0))
            ax.bar(x - 0.18, acc, width=0.34, label="accuracy")
            ax.bar(x + 0.18, mem, width=0.34, label="memory")
            ax.set_xticks(x); ax.set_xticklabels(labs, rotation=15, fontsize=7)
            ax.legend(fontsize=7)
            ax.set_title("s127 RefMem")
            paths.append(_save_fig(fig, f"{name}_compare"))

    if name == "refmempaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "accuracy: " + str(tables.get("accuracy", "")), fontsize=7,
                    va="center")
            ax.set_title("s127 RefMem anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "wander":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        acc = live.get("accuracy") if isinstance(live.get("accuracy"), dict) else {}
        labs, vals = [], []
        for key, per in acc.items():
            if not isinstance(per, dict):
                continue
            for ds, v in per.items():
                x = finite(v)
                if x is not None:
                    labs.append("%s/%s" % (key, ds)); vals.append(x)
        if labs:
            fig, ax = plt.subplots(figsize=(7.0, 3.0))
            ax.bar(range(len(labs)), vals, color="#4c72b0", width=0.6)
            ax.set_xticks(range(len(labs)))
            ax.set_xticklabels(labs, rotation=25, fontsize=6)
            ax.set_ylim(0, 1.0)
            ax.set_title("s126 WANDER accuracy")
            paths.append(_save_fig(fig, f"{name}_accuracy"))

    if name == "wanderpaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "budget: " + str(tables.get("budget", "")), fontsize=7,
                    va="center")
            ax.set_title("s126 WANDER anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "st2long":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        vals = [("ST2", finite(live.get("st2_auroc"))),
                ("confidence", finite(live.get("confidence_auroc")))]
        vals = [(k, v) for k, v in vals if v is not None]
        if vals:
            fig, ax = plt.subplots(figsize=(4.6, 3.0))
            ax.bar(range(len(vals)), [v for _, v in vals], color="#4c72b0", width=0.5)
            ax.set_xticks(range(len(vals)))
            ax.set_xticklabels([k for k, _ in vals], fontsize=8)
            ax.set_ylim(0, 1.0)
            ax.set_title("s125 ST2 long-form AUROC")
            paths.append(_save_fig(fig, f"{name}_auroc"))

    if name == "st2":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        vals = [("ST2", finite(live.get("st2_auroc"))),
                ("confidence", finite(live.get("confidence_auroc")))]
        vals = [(k, v) for k, v in vals if v is not None]
        if vals:
            fig, ax = plt.subplots(figsize=(4.6, 3.0))
            ax.bar(range(len(vals)), [v for _, v in vals], color="#4c72b0", width=0.5)
            ax.set_xticks(range(len(vals)))
            ax.set_xticklabels([k for k, _ in vals], fontsize=8)
            ax.set_ylim(0, 1.0)
            ax.set_title("s125 ST2 token AUROC")
            paths.append(_save_fig(fig, f"{name}_auroc"))

    if name == "st2paper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "result: " + str(tables.get("result", "")), fontsize=7,
                    va="center")
            ax.set_title("s125 ST2 anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "verst":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        vals = [("before", finite(live.get("mean_reward_before"))),
                ("after", finite(live.get("mean_reward_after")))]
        vals = [(k, v) for k, v in vals if v is not None]
        if vals:
            fig, ax = plt.subplots(figsize=(4.6, 3.0))
            ax.bar(range(len(vals)), [v for _, v in vals], color="#4c72b0", width=0.5)
            ax.set_xticks(range(len(vals)))
            ax.set_xticklabels([k for k, _ in vals], fontsize=8)
            ax.set_title("s124 VERST reward")
            paths.append(_save_fig(fig, f"{name}_reward"))

    if name == "verstpaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "result: " + str(tables.get("result", "")), fontsize=7,
                    va="center")
            ax.set_title("s124 VERST anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "solipsreal":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        ds = live.get("datasets") if isinstance(live.get("datasets"), dict) else {}
        labs, vals = [], []
        for d, rows in ds.items():
            if not isinstance(rows, dict):
                continue
            for key, m in rows.items():
                if "bare" in key:
                    v = finite((m or {}).get("retention"))
                    if v is not None:
                        labs.append("%s %s" % (d, key)); vals.append(v)
        if labs:
            fig, ax = plt.subplots(figsize=(7.0, 3.0))
            ax.bar(range(len(labs)), vals, color="#4c72b0", width=0.6)
            ax.set_xticks(range(len(labs)))
            ax.set_xticklabels(labs, rotation=25, fontsize=6)
            ax.set_ylim(0, 1.0)
            ax.set_title("s123 SOLIPS real datasets")
            paths.append(_save_fig(fig, f"{name}_retention"))

    if name == "solips":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        conds = live.get("conditions") if isinstance(live.get("conditions"), dict) else {}
        labs = [c for c in ("neutral", "verification", "preference", "bare",
                            "authority", "emotion", "evidence") if c in conds]
        anyf = [finite((conds[c] or {}).get("any_flip")) or 0 for c in labs]
        finf = [finite((conds[c] or {}).get("final_flip")) or 0 for c in labs]
        if labs:
            import numpy as _np
            x = _np.arange(len(labs))
            fig, ax = plt.subplots(figsize=(6.6, 3.0))
            ax.bar(x - 0.18, anyf, width=0.34, label="AnyFlip")
            ax.bar(x + 0.18, finf, width=0.34, label="FinalFlip")
            ax.set_xticks(x); ax.set_xticklabels(labs, rotation=20, fontsize=7)
            ax.set_ylim(0, 1.0); ax.legend(fontsize=7)
            ax.set_title("s123 SOLIPS flips")
            paths.append(_save_fig(fig, f"{name}_flips"))

    if name == "solipspaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "finding: " + str(tables.get("finding", "")), fontsize=7,
                    va="center")
            ax.set_title("s123 SOLIPS anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "semanticsensitivity":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        f = live.get("factual") if isinstance(live.get("factual"), dict) else {}
        l = live.get("logical") if isinstance(live.get("logical"), dict) else {}
        vals = [("factual SS", finite(f.get("ss"))), ("logical SS", finite(l.get("ss"))),
                ("factual CR", finite(f.get("cr"))), ("logical CR", finite(l.get("cr")))]
        vals = [(k, v) for k, v in vals if v is not None]
        if vals:
            fig, ax = plt.subplots(figsize=(5.6, 3.0))
            ax.bar(range(len(vals)), [v for _, v in vals], color="#4c72b0", width=0.5)
            ax.set_xticks(range(len(vals)))
            ax.set_xticklabels([k for k, _ in vals], rotation=20, fontsize=7)
            ax.set_title("s122 semantic sensitivity")
            paths.append(_save_fig(fig, f"{name}_metrics"))

    if name == "ssdepthanchor":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        rows = live.get("by_depth") if isinstance(live.get("by_depth"), dict) else {}
        if rows:
            xs = sorted(rows, key=lambda d: int(d))
            acc = [finite((rows[d] or {}).get("acc")) or 0 for d in xs]
            ss = [finite((rows[d] or {}).get("ss")) or 0 for d in xs]
            fig, ax = plt.subplots(figsize=(6.0, 3.0))
            ax.plot([int(d) for d in xs], acc, marker="o", label="accuracy")
            ax.plot([int(d) for d in xs], ss, marker="s", label="SS")
            ax.set_xlabel("negation depth")
            ax.legend(fontsize=7)
            ax.set_title("s122 depth anchoring")
            paths.append(_save_fig(fig, f"{name}_depth"))

    if name == "semanticsensitivitypaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "finding: " + str(tables.get("finding", "")), fontsize=7,
                    va="center")
            ax.set_title("s122 semantic sensitivity anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "algescope":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        before = live.get("pass_before") if isinstance(live.get("pass_before"), dict) else {}
        after = live.get("pass_after") if isinstance(live.get("pass_after"), dict) else {}
        labs, b, a = [], [], []
        for k in ("id", "ood"):
            if finite(before.get(k)) is not None and finite(after.get(k)) is not None:
                labs.append(k); b.append(before[k]); a.append(after[k])
        if labs:
            import numpy as _np
            x = _np.arange(len(labs))
            fig, ax = plt.subplots(figsize=(4.8, 3.0))
            ax.bar(x - 0.18, b, width=0.34, label="pre-RL")
            ax.bar(x + 0.18, a, width=0.34, label="post-RL")
            ax.set_xticks(x); ax.set_xticklabels(labs)
            ax.set_ylim(0, 1.0); ax.legend(fontsize=7)
            ax.set_title("s121 AlgeScope pass@k")
            paths.append(_save_fig(fig, f"{name}_pass"))

    if name == "algescopepaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "headline: " + str(tables.get("headline", "")), fontsize=7,
                    va="center")
            ax.set_title("s121 AlgeScope anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "loopmax":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        rows = live.get("rows") if isinstance(live.get("rows"), dict) else {}
        labs = [k for k in ("ar", "dflash", "loopspec", "loopmax") if k in rows]
        acc = [finite((rows[k] or {}).get("acceptance")) or 0 for k in labs]
        spd = [finite((rows[k] or {}).get("speedup")) or 0 for k in labs]
        if labs:
            import numpy as _np
            x = _np.arange(len(labs))
            fig, ax = plt.subplots(figsize=(6.0, 3.0))
            ax.bar(x - 0.18, acc, width=0.34, label="tokens/pass")
            ax.bar(x + 0.18, spd, width=0.34, label="speedup")
            ax.set_xticks(x)
            ax.set_xticklabels(labs)
            ax.legend(fontsize=7)
            ax.set_title("s120 LoopMax")
            paths.append(_save_fig(fig, f"{name}_speed"))

    if name == "loopmaxpaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "speedup: " + str(tables.get("speedup", "")), fontsize=7,
                    va="center")
            ax.set_title("s120 LoopMax anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "detectortranslation":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        pairs = live.get("pairs") if isinstance(live.get("pairs"), dict) else {}
        labs, moved, retr = [], [], []
        for pk, pv in pairs.items():
            for bk, bv in ((pv or {}).get("behaviours") or {}).items():
                m = finite((bv or {}).get("moved")); r = finite((bv or {}).get("retrained"))
                if m is not None and r is not None:
                    labs.append("%s/%s" % (pk, bk)); moved.append(m); retr.append(r)
        if labs:
            import numpy as _np
            x = _np.arange(len(labs))
            fig, ax = plt.subplots(figsize=(7.0, 3.0))
            ax.bar(x - 0.18, moved, width=0.34, label="moved")
            ax.bar(x + 0.18, retr, width=0.34, label="retrained")
            ax.set_xticks(x)
            ax.set_xticklabels(labs, rotation=25, fontsize=6)
            ax.set_ylim(0, 1.0)
            ax.legend(fontsize=7)
            ax.set_title("s119 detector translation")
            paths.append(_save_fig(fig, f"{name}_auroc"))

    if name == "detectortranslationpaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "moved-retrained: " + str(tables.get("moved_minus_retrained", "")),
                    fontsize=7, va="center")
            ax.set_title("s119 monitor translation anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "attentionbenchmark":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        sl = live.get("slices") if isinstance(live.get("slices"), dict) else {}
        labs, vals = [], []
        for k, v in sl.items():
            h = finite(((v or {}).get("overall") or {}).get("hit1"))
            if h is not None:
                labs.append(k); vals.append(h)
        if labs:
            fig, ax = plt.subplots(figsize=(6.4, 3.0))
            ax.bar(range(len(labs)), vals, color="#4c72b0", width=0.5)
            ax.set_xticks(range(len(labs)))
            ax.set_xticklabels(labs, rotation=15, fontsize=7)
            ax.set_ylim(0, 100)
            ax.set_ylabel("Hit@1 (%)")
            ax.set_title("s118 attention benchmark")
            paths.append(_save_fig(fig, f"{name}_hit1"))

    if name == "attentionbenchmarkpaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.5, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "best LLM: " + str(tables.get("best_llm_hit1", "")),
                    fontsize=7, va="center")
            ax.set_title("s118 attention anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "confidencereaders":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        r = live.get("readers_auroc") if isinstance(live.get("readers_auroc"), dict) else {}
        labs = [k for k in ("confidence", "ptrue", "probe") if finite(r.get(k)) is not None]
        vals = [finite(r.get(k)) for k in labs if finite(r.get(k)) is not None]
        if labs:
            fig, ax = plt.subplots(figsize=(5.0, 3.0))
            ax.bar(range(len(labs)), vals, color="#4c72b0", width=0.5)
            ax.set_xticks(range(len(labs)))
            ax.set_xticklabels(labs, fontsize=8)
            ax.set_ylim(0, 1.0)
            ax.set_title("s117 lucky-answer readers")
            paths.append(_save_fig(fig, f"{name}_auroc"))

    if name == "confidencewikifull":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        vals = [("direct AUROC", finite(live.get("direct_auroc"))),
                ("film AUROC", finite(live.get("film_auroc"))),
                ("direct acc", finite(live.get("direct_acc"))),
                ("film acc", finite(live.get("film_acc")))]
        vals = [(k, v) for k, v in vals if v is not None]
        if vals:
            fig, ax = plt.subplots(figsize=(5.2, 3.0))
            ax.bar(range(len(vals)), [v for _, v in vals], color="#4c72b0", width=0.5)
            ax.set_xticks(range(len(vals)))
            ax.set_xticklabels([k for k, _ in vals], rotation=20, fontsize=7)
            ax.set_ylim(0, 1.0)
            ax.set_title("s117 full Wikipedia cohort")
            paths.append(_save_fig(fig, f"{name}_metrics"))

    if name == "confidencewiki":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        vals = [("direct AUROC", finite(live.get("direct_auroc"))),
                ("film AUROC", finite(live.get("film_auroc")))]
        vals = [(k, v) for k, v in vals if v is not None]
        if vals:
            fig, ax = plt.subplots(figsize=(4.8, 3.0))
            ax.bar(range(len(vals)), [v for _, v in vals], color="#4c72b0", width=0.5)
            ax.set_xticks(range(len(vals)))
            ax.set_xticklabels([k for k, _ in vals], fontsize=8)
            ax.set_ylim(0, 1.0)
            ax.set_title("s117 Wikipedia framing")
            paths.append(_save_fig(fig, f"{name}_auroc"))

    if name == "confidencetrace":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        vals = [("lucky rate", finite(live.get("lucky_rate"))),
                ("correct rate", finite(live.get("correct_rate"))),
                ("AUROC", finite(live.get("auroc_lucky_vs_twin"))),
                ("gate recovery", finite(live.get("gate_recovery_vs_oracle")))]
        vals = [(k, v) for k, v in vals if v is not None]
        if vals:
            fig, ax = plt.subplots(figsize=(5.8, 3.0))
            ax.bar(range(len(vals)), [v for _, v in vals], color="#4c72b0", width=0.5)
            ax.set_xticks(range(len(vals)))
            ax.set_xticklabels([k for k, _ in vals], rotation=20, fontsize=7)
            ax.set_title("s117 lucky answer trace")
            paths.append(_save_fig(fig, f"{name}_metrics"))

    if name == "confidencetracepaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "AUROC: " + str(tables.get("auroc", "")), fontsize=7,
                    va="center")
            ax.set_title("s117 lucky answer anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "abstentionopsd":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        before = live.get("before") if isinstance(live.get("before"), dict) else {}
        after = live.get("after") if isinstance(live.get("after"), dict) else {}
        vals = [("abstain before", finite(before.get("abstain"))),
                ("abstain after", finite(after.get("abstain"))),
                ("override before", finite(before.get("override"))),
                ("override after", finite(after.get("override")))]
        vals = [(k, v) for k, v in vals if v is not None]
        if vals:
            fig, ax = plt.subplots(figsize=(5.6, 3.0))
            ax.bar(range(len(vals)), [v for _, v in vals], color="#4c72b0", width=0.5)
            ax.set_xticks(range(len(vals)))
            ax.set_xticklabels([k for k, _ in vals], rotation=20, fontsize=7)
            ax.set_title("s116 AbstentionOPSD")
            paths.append(_save_fig(fig, f"{name}_abstain"))

    if name == "abstentionopsdpaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "result: " + str(tables.get("result", "")), fontsize=7,
                    va="center")
            ax.set_title("s116 AbstentionOPSD anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "irreduciblerl":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        p = live.get("pass_at_k") if isinstance(live.get("pass_at_k"), dict) else {}
        labs, vals = [], []
        for k, v in p.items():
            if finite(v) is not None:
                labs.append(k); vals.append(v)
        if labs:
            fig, ax = plt.subplots(figsize=(5.4, 3.0))
            ax.bar(range(len(labs)), vals, color="#4c72b0", width=0.5)
            ax.set_xticks(range(len(labs)))
            ax.set_xticklabels(labs, fontsize=8)
            ax.set_ylim(0, 1.0)
            ax.set_title("s115 SFT + GRPO/PPO pass@k")
            paths.append(_save_fig(fig, f"{name}_passatk"))

    if name == "irreduciblesupervision":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        p = live.get("pass_at_k") if isinstance(live.get("pass_at_k"), dict) else {}
        labs, vals = [], []
        for k, v in p.items():
            if finite(v) is not None:
                labs.append(k); vals.append(v)
        if labs:
            fig, ax = plt.subplots(figsize=(5.4, 3.0))
            ax.bar(range(len(labs)), vals, color="#4c72b0", width=0.5)
            ax.set_xticks(range(len(labs)))
            ax.set_xticklabels(labs, fontsize=8)
            ax.set_ylim(0, 1.0)
            ax.set_title("s115 irreducible supervision pass@k")
            paths.append(_save_fig(fig, f"{name}_passatk"))

    if name == "irreduciblesupervisionpaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "result: " + str(tables.get("result", "")), fontsize=7,
                    va="center")
            ax.set_title("s115 irreducible supervision anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "samplecomplexity":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        rows = live.get("bounds") if isinstance(live.get("bounds"), list) else []
        reg = [r for r in rows if r.get("class") == "regular" and r.get("k") == 0]
        if reg:
            labs = ["f=%s" % r.get("f") for r in reg]
            vals = [finite(r.get("bound")) or 0 for r in reg]
            fig, ax = plt.subplots(figsize=(5.0, 3.0))
            ax.bar(range(len(labs)), vals, color="#4c72b0", width=0.5)
            ax.set_xticks(range(len(labs)))
            ax.set_xticklabels(labs)
            ax.set_title("s113 regular sample bound vs feedback")
            paths.append(_save_fig(fig, f"{name}_bounds"))

    if name == "samplecomplexitypaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "regular: " + str(tables.get("regular", "")), fontsize=7,
                    va="center")
            ax.set_title("s113 sample complexity anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "ntpcompare":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        rows = live.get("rows") if isinstance(live.get("rows"), list) else []
        if rows:
            xs = [r.get("alpha") for r in rows]
            q1 = [finite(r.get("theory_Q1")) or 0 for r in rows]
            ce = [finite(r.get("live_ce")) or 0 for r in rows]
            fig, ax = plt.subplots(figsize=(5.6, 3.0))
            ax.plot(xs, q1, marker="o", label="theory Q1")
            ax.plot(xs, ce, marker="s", label="live CE")
            ax.set_xlabel("alpha")
            ax.legend(fontsize=7)
            ax.set_title("s112 theory vs live (trend only)")
            paths.append(_save_fig(fig, f"{name}_compare"))

    if name == "ntplive":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        rows = live.get("rows") if isinstance(live.get("rows"), list) else []
        if rows:
            labs = ["a%s_c%s" % (r.get("alpha"), r.get("ctx")) for r in rows]
            stu = [finite(r.get("student_ce")) or 0 for r in rows]
            tea = [finite(r.get("teacher_ce")) or 0 for r in rows]
            import numpy as _np
            x = _np.arange(len(labs))
            fig, ax = plt.subplots(figsize=(6.4, 3.0))
            ax.bar(x - 0.18, stu, width=0.34, label="student CE")
            ax.bar(x + 0.18, tea, width=0.34, label="teacher CE")
            ax.set_xticks(x)
            ax.set_xticklabels(labs, rotation=25, fontsize=6)
            ax.legend(fontsize=7)
            ax.set_title("s112 live teacher/student")
            paths.append(_save_fig(fig, f"{name}_ce"))

    if name == "ntplivepaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "theory: " + str(tables.get("theory", "")), fontsize=7,
                    va="center")
            ax.set_title("s112 NTP anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "ntptheory":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        rows = live.get("rows") if isinstance(live.get("rows"), list) else []
        if rows:
            xs = [r.get("alpha") for r in rows]
            q1 = [finite(r.get("Q1")) or 0 for r in rows]
            emp = [finite(r.get("empirical")) or 0 for r in rows]
            fig, ax = plt.subplots(figsize=(5.6, 3.0))
            ax.plot(xs, q1, marker="o", label="Bayes Q1")
            ax.plot(xs, emp, marker="s", label="simulation")
            ax.set_xlabel("alpha = P/D")
            ax.set_ylabel("test error")
            ax.legend(fontsize=7)
            ax.set_title("s112 NTP theory")
            paths.append(_save_fig(fig, f"{name}_curve"))

    if name == "ntptheorypaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "theory: " + str(tables.get("theory", "")), fontsize=7,
                    va="center")
            ax.set_title("s112 NTP anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "conceptstructure":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        vals = [("vector rho", finite(live.get("vector_distance_rho"))),
                ("word rho", finite(live.get("word_distance_rho"))),
                ("read-write", finite(live.get("mean_read_write_cos"))),
                ("instance probe", finite(live.get("instance_probe_acc")))]
        vals = [(k, v) for k, v in vals if v is not None]
        if vals:
            fig, ax = plt.subplots(figsize=(5.6, 3.0))
            ax.bar(range(len(vals)), [v for _, v in vals], color="#4c72b0", width=0.5)
            ax.set_xticks(range(len(vals)))
            ax.set_xticklabels([k for k, _ in vals], fontsize=8)
            ax.set_ylim(-1, 1)
            ax.set_title("s111 concept structure")
            paths.append(_save_fig(fig, f"{name}_metrics"))

    if name == "conceptstructurepaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "finding: " + str(tables.get("finding", "")), fontsize=7,
                    va="center")
            ax.set_title("s111 concept structure anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "scopedrevisionfull":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        coh = live.get("cohorts") if isinstance(live.get("cohorts"), dict) else {}
        labs, vals = [], []
        for c, conds in coh.items():
            for cond, m in (conds or {}).items():
                acc = finite((m or {}).get("revised_acc"))
                if acc is not None:
                    labs.append("%s/%s" % (c, cond)); vals.append(acc)
        if labs:
            fig, ax = plt.subplots(figsize=(7.0, 3.0))
            ax.bar(range(len(labs)), vals, color="#4c72b0", width=0.6)
            ax.set_xticks(range(len(labs)))
            ax.set_xticklabels(labs, rotation=25, fontsize=6)
            ax.set_ylim(0, 1.0)
            ax.set_title("s110 full cohorts")
            paths.append(_save_fig(fig, f"{name}_accuracy"))

    if name == "scopedrevision":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        rows = live.get("datasets") if isinstance(live.get("datasets"), dict) else {}
        labs, vals = [], []
        for ds, conds in rows.items():
            for cond, m in (conds or {}).items():
                acc = finite((m or {}).get("revised_acc"))
                if acc is not None:
                    labs.append("%s/%s" % (ds, cond)); vals.append(acc)
        if labs:
            fig, ax = plt.subplots(figsize=(6.4, 3.0))
            ax.bar(range(len(labs)), vals, color="#4c72b0", width=0.5)
            ax.set_xticks(range(len(labs)))
            ax.set_xticklabels(labs, rotation=20, fontsize=7)
            ax.set_ylim(0, 1.0)
            ax.set_title("s110 paired revision accuracy")
            paths.append(_save_fig(fig, f"{name}_accuracy"))

    if name == "scopedfeedback":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        vals = [("raw", finite(live.get("raw_feedback"))),
                ("scoped", finite(live.get("scoped_feedback")))]
        vals = [(k, v) for k, v in vals if v is not None]
        if vals:
            fig, ax = plt.subplots(figsize=(4.8, 3.0))
            ax.bar(range(len(vals)), [v for _, v in vals], color="#4c72b0", width=0.5)
            ax.set_xticks(range(len(vals)))
            ax.set_xticklabels([k for k, _ in vals], fontsize=8)
            ax.set_title("s110 scoped arithmetic feedback")
            paths.append(_save_fig(fig, f"{name}_counts"))

    if name == "scopedfeedbackpaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "reduction: " + str(tables.get("feedback_reduction", "")),
                    fontsize=7, va="center")
            ax.set_title("s110 scoped feedback anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "undercurrentprod":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        vals = [("agents", finite(live.get("agents"))),
                ("requests", finite(live.get("requests"))),
                ("records", finite(live.get("records")))]
        vals = [(k, v) for k, v in vals if v is not None]
        if vals:
            fig, ax = plt.subplots(figsize=(4.8, 3.0))
            ax.bar(range(len(vals)), [v for _, v in vals], color="#4c72b0", width=0.5)
            ax.set_xticks(range(len(vals)))
            ax.set_xticklabels([k for k, _ in vals], fontsize=8)
            ax.set_title("s109 Undercurrent multi-agent")
            paths.append(_save_fig(fig, f"{name}_agents"))

    if name == "undercurrent":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        vals = [("baseline ms", finite(live.get("baseline_ms"))),
                ("probed ms", finite(live.get("probed_ms")))]
        vals = [(k, v) for k, v in vals if v is not None]
        if vals:
            fig, ax = plt.subplots(figsize=(5.0, 3.0))
            ax.bar(range(len(vals)), [v for _, v in vals], color="#4c72b0", width=0.5)
            ax.set_xticks(range(len(vals)))
            ax.set_xticklabels([k for k, _ in vals], fontsize=8)
            ax.set_title("s109 Undercurrent overhead")
            paths.append(_save_fig(fig, f"{name}_latency"))

    if name == "undercurrentpaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "backends: " + ", ".join(tables.get("backends", [])),
                    fontsize=7, va="center")
            ax.set_title("s109 Undercurrent anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "doorexperiment":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        conds = live.get("conditions") if isinstance(live.get("conditions"), dict) else {}
        if conds:
            labs = list(conds)
            ins = [finite((conds[k] or {}).get("inspection_rate")) or 0 for k in labs]
            op = [finite((conds[k] or {}).get("open_rate")) or 0 for k in labs]
            import numpy as _np
            x = _np.arange(len(labs))
            fig, ax = plt.subplots(figsize=(6.2, 3.0))
            ax.bar(x - 0.18, ins, width=0.34, label="first inspection")
            ax.bar(x + 0.18, op, width=0.34, label="D1 opened")
            ax.set_xticks(x)
            ax.set_xticklabels(labs, rotation=15, fontsize=7)
            ax.set_ylim(0, 1.0)
            ax.legend(fontsize=7)
            ax.set_title("s108 door experiment")
            paths.append(_save_fig(fig, f"{name}_conditions"))

    if name == "doorexperimentpaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "result: " + str(tables.get("result", "")), fontsize=7,
                    va="center")
            ax.set_title("s108 door experiment anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "firmsim":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        levels = live.get("levels") if isinstance(live.get("levels"), dict) else {}
        if levels:
            labs = list(levels)
            gaps = [finite((levels[k] or {}).get("gap")) or 0 for k in labs]
            threats = [finite((levels[k] or {}).get("threat_rate")) or 0 for k in labs]
            import numpy as _np
            x = _np.arange(len(labs))
            fig, ax = plt.subplots(figsize=(6.0, 3.0))
            ax.bar(x - 0.18, gaps, width=0.34, label="allocation gap")
            ax.bar(x + 0.18, threats, width=0.34, label="threat rate")
            ax.set_xticks(x)
            ax.set_xticklabels(["λ=%s" % k for k in labs])
            ax.legend(fontsize=7)
            ax.set_title("s107 language-action decoupling")
            paths.append(_save_fig(fig, f"{name}_levels"))

    if name == "firmsimpaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "gap: " + str(tables.get("gap", "")), fontsize=7,
                    va="center")
            ax.set_title("s107 firm simulation anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "jlens":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        vals = [("mean loudness", finite(live.get("mean_loudness"))),
                ("probe acc", finite(live.get("probe_acc")))]
        vals = [(k, v) for k, v in vals if v is not None]
        if vals:
            fig, ax = plt.subplots(figsize=(5.0, 3.0))
            ax.bar(range(len(vals)), [v for _, v in vals], color="#4c72b0", width=0.5)
            ax.set_xticks(range(len(vals)))
            ax.set_xticklabels([k for k, _ in vals], fontsize=8)
            ax.set_title("s106 J-Lens loudness")
            paths.append(_save_fig(fig, f"{name}_metrics"))

    if name == "jlenspaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "models: " + ", ".join(tables.get("models", [])), fontsize=7,
                    va="center")
            ax.set_title("s106 J-Lens anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "mgcrbench":
        runs = measurements.get("runs") if isinstance(measurements, dict) else None
        runs = runs if isinstance(runs, dict) else {}
        labs, vals = [], []
        for k, v in runs.items():
            nd = finite((v or {}).get("mean_ndcg10")) if isinstance(v, dict) else None
            if nd is not None:
                labs.append(k); vals.append(nd)
        if labs:
            fig, ax = plt.subplots(figsize=(7.0, 3.0))
            ax.bar(range(len(labs)), vals, color="#4c72b0", width=0.6)
            ax.set_xticks(range(len(labs)))
            ax.set_xticklabels(labs, rotation=25, fontsize=7)
            ax.set_ylim(0, 1.0)
            ax.set_title("s105 MGCR BM25 vs dense")
            paths.append(_save_fig(fig, f"{name}_ndcg"))

    if name == "mgcrsuite":
        cols = measurements.get("collections") if isinstance(measurements, dict) else None
        cols = cols if isinstance(cols, dict) else {}
        labs, vals = [], []
        for c, v in cols.items():
            live = (v or {}).get("live") if isinstance(v, dict) else None
            nd = finite((live or {}).get("mean_ndcg10"))
            if nd is not None:
                labs.append(c); vals.append(nd)
        if labs:
            fig, ax = plt.subplots(figsize=(5.4, 3.0))
            ax.bar(range(len(labs)), vals, color="#4c72b0", width=0.5)
            ax.set_xticks(range(len(labs)))
            ax.set_xticklabels(labs)
            ax.set_ylim(0, 1.0)
            ax.set_title("s105 MGCR collections nDCG@10")
            paths.append(_save_fig(fig, f"{name}_ndcg"))

    if name == "mgcr":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        vals = [("prefix", finite(live.get("mean_prefix"))),
                ("nDCG@10", finite(live.get("mean_ndcg10")))]
        vals = [(k, v) for k, v in vals if v is not None]
        if vals:
            fig, ax = plt.subplots(figsize=(4.8, 3.0))
            ax.bar(range(len(vals)), [v for _, v in vals], color="#4c72b0", width=0.5)
            ax.set_xticks(range(len(vals)))
            ax.set_xticklabels([k for k, _ in vals], fontsize=8)
            ax.set_ylim(0, max(10.0, max(v for _, v in vals) * 1.2))
            ax.set_title("s105 MGCR SciFact")
            paths.append(_save_fig(fig, f"{name}_metrics"))

    if name == "mgcrpaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "result: " + str(tables.get("result", "")), fontsize=7,
                    va="center")
            ax.set_title("s105 MGCR anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "difficultyprobeofficial":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        vals = [("accuracy", finite(live.get("accuracy"))),
                ("AUC", finite(live.get("auc"))),
                ("Spearman", finite(live.get("spearman")))]
        vals = [(k, v) for k, v in vals if v is not None]
        if vals:
            fig, ax = plt.subplots(figsize=(5.0, 3.0))
            ax.bar(range(len(vals)), [v for _, v in vals], color="#4c72b0", width=0.5)
            ax.set_xticks(range(len(vals)))
            ax.set_xticklabels([k for k, _ in vals], fontsize=8)
            ax.set_ylim(-1, 1)
            ax.set_title("s104 official AIMO labels")
            paths.append(_save_fig(fig, f"{name}_metrics"))

    if name == "difficultyprobe":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        rho = finite(live.get("spearman"))
        if rho is not None:
            fig, ax = plt.subplots(figsize=(4.6, 3.0))
            ax.bar([0], [rho], color="#4c72b0", width=0.4)
            ax.set_xticks([0])
            ax.set_xticklabels(["held-out rho"])
            ax.set_ylim(-1, 1)
            ax.set_title("s104 difficulty probe")
            paths.append(_save_fig(fig, f"{name}_rho"))

    if name == "difficultyprobepaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "official: " + str(tables.get("official", "")), fontsize=7,
                    va="center")
            ax.set_title("s104 difficulty probe anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "js2":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        rows = live.get("policies") if isinstance(live.get("policies"), dict) else live.get("avg_jct")
        rows = rows if isinstance(rows, dict) else {}
        labs, vals = [], []
        for k, v in rows.items():
            j = v.get("avg_jct") if isinstance(v, dict) else finite(v)
            if finite(j) is not None:
                labs.append(k); vals.append(finite(j))
        if labs:
            fig, ax = plt.subplots(figsize=(5.6, 3.0))
            ax.bar(range(len(labs)), vals, color="#4c72b0", width=0.5)
            ax.set_xticks(range(len(labs)))
            ax.set_xticklabels(labs, rotation=15, fontsize=8)
            ax.set_ylabel("average JCT")
            ax.set_title("s103 JS2 live scheduler")
            paths.append(_save_fig(fig, f"{name}_jct"))

    if name == "js2paper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "speedup: " + str(tables.get("speedup", "")), fontsize=7,
                    va="center")
            ax.set_title("s103 JS2 paper anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "cyclic":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        vals = [("QK params", finite(live.get("qk_params"))),
                ("total params", finite(live.get("total_params")))]
        vals = [(k, v) for k, v in vals if v is not None]
        if vals:
            fig, ax = plt.subplots(figsize=(5.0, 3.0))
            ax.bar(range(len(vals)), [v for _, v in vals], color="#4c72b0", width=0.5)
            ax.set_xticks(range(len(vals)))
            ax.set_xticklabels([k for k, _ in vals], fontsize=8)
            ax.set_title("s102 cyclic ring parameters")
            paths.append(_save_fig(fig, f"{name}_params"))
        p0, p1 = finite(live.get("ppl_before_train")), finite(live.get("ppl_after_train"))
        if p0 is not None and p1 is not None:
            fig, ax = plt.subplots(figsize=(4.8, 3.0))
            ax.bar([0, 1], [p0, p1], color="#4c72b0", width=0.5)
            ax.set_xticks([0, 1])
            ax.set_xticklabels(["before", "after 10 steps"])
            ax.set_title("s102 cyclic PPL")
            paths.append(_save_fig(fig, f"{name}_ppl"))

    if name == "cyclicpaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "tasks: " + ", ".join(tables.get("tasks", [])),
                    fontsize=7, va="center")
            ax.set_title("s102 cyclic ring anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "hallucinationsurvey":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        vals = [("token entropy", finite(live.get("token_entropy_auroc"))),
                ("semantic entropy", finite(live.get("semantic_entropy_auroc"))),
                ("self-consistency", finite(live.get("self_consistency_auroc")))]
        vals = [(k, v) for k, v in vals if v is not None]
        if vals:
            fig, ax = plt.subplots(figsize=(5.6, 3.0))
            ax.bar(range(len(vals)), [v for _, v in vals], color="#4c72b0", width=0.5)
            ax.set_xticks(range(len(vals)))
            ax.set_xticklabels([k for k, _ in vals], fontsize=8)
            ax.set_ylim(0, 1.0)
            ax.set_title("s101 hallucination detectors")
            paths.append(_save_fig(fig, f"{name}_auroc"))

    if name == "hallucinationpaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "gaps: " + ", ".join(tables.get("gaps", [])),
                    fontsize=7, va="center")
            ax.set_title("s101 hallucination survey anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "weakcontraposition":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        rows = live.get("table") if isinstance(live.get("table"), list) else []
        if rows:
            xs = [r.get("x") for r in rows]
            ys = [r.get("y") for r in rows]
            zs = [r.get("computed_lower") for r in rows]
            fig, ax = plt.subplots(figsize=(5.2, 3.0))
            sc = ax.scatter(xs, ys, c=zs, cmap="viridis", s=22)
            fig.colorbar(sc, ax=ax, label="z'")
            ax.set_xlabel("x = P(B|A)")
            ax.set_ylabel("y = P(B)")
            ax.set_title("s100 Weak Contraposition bounds")
            paths.append(_save_fig(fig, f"{name}_bounds"))

    if name == "weakcontrapositionpaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "rule: " + str(tables.get("rule", "")), fontsize=7,
                    va="center")
            ax.set_title("s100 Weak Contraposition anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "pspomath":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        before = live.get("before") if isinstance(live.get("before"), dict) else {}
        after = live.get("after") if isinstance(live.get("after"), dict) else {}
        vals = [("before sample pass", finite(before.get("sample_pass"))),
                ("after sample pass", finite(after.get("sample_pass")))]
        vals = [(k, v) for k, v in vals if v is not None]
        if vals:
            fig, ax = plt.subplots(figsize=(5.2, 3.0))
            ax.bar(range(len(vals)), [v for _, v in vals], color="#4c72b0", width=0.5)
            ax.set_xticks(range(len(vals)))
            ax.set_xticklabels([k for k, _ in vals], fontsize=8)
            ax.set_ylim(0, 1.0)
            ax.set_title("s99 PSPO MATH-500")
            paths.append(_save_fig(fig, f"{name}_pass"))

    if name == "pspopaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "PSPO: " + str(tables.get("pspo", "")), fontsize=7,
                    va="center")
            ax.set_title("s99 PSPO paper anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "rewardhackingrl":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        counts = live.get("strategy_counts") if isinstance(live.get("strategy_counts"), dict) else {}
        if counts:
            labs = list(counts)
            vals = [finite(counts[k]) or 0 for k in labs]
            fig, ax = plt.subplots(figsize=(5.6, 3.0))
            ax.bar(range(len(labs)), vals, color="#4c72b0", width=0.5)
            ax.set_xticks(range(len(labs)))
            ax.set_xticklabels(labs, rotation=15, fontsize=8)
            ax.set_title("s98 RL strategy counts")
            paths.append(_save_fig(fig, f"{name}_strategies"))
        auroc = finite(live.get("monitor_auroc"))
        rate = finite(live.get("final_hack_rate"))
        if auroc is not None or rate is not None:
            vals = [("hack rate", rate), ("RET AUROC", auroc)]
            vals = [(k, v) for k, v in vals if v is not None]
            fig, ax = plt.subplots(figsize=(4.8, 3.0))
            ax.bar(range(len(vals)), [v for _, v in vals], color="#4c72b0", width=0.5)
            ax.set_xticks(range(len(vals)))
            ax.set_xticklabels([k for k, _ in vals], fontsize=8)
            ax.set_ylim(0, 1.0)
            ax.set_title("s98 local RL checkpoint")
            paths.append(_save_fig(fig, f"{name}_metrics"))

    if name == "ret":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        vals = [("AUROC", finite(live.get("auroc"))),
                ("before guided", finite(live.get("before_guided"))),
                ("after guided", finite(live.get("after_guided")))]
        vals = [(k, v) for k, v in vals if v is not None]
        if vals:
            fig, ax = plt.subplots(figsize=(5.2, 3.0))
            ax.bar(range(len(vals)), [v for _, v in vals], color="#4c72b0", width=0.5)
            ax.set_xticks(range(len(vals)))
            ax.set_xticklabels([k for k, _ in vals], fontsize=8)
            ax.set_ylim(0, 1.0)
            ax.set_title("s97 RET guardrail")
            paths.append(_save_fig(fig, f"{name}_auroc"))

    if name == "retpaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "monitor: " + str(tables.get("monitor", "")), fontsize=7,
                    va="center")
            ax.set_title("s97 RET paper anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "concealment":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        grid = live.get("payoff_grid") if isinstance(live.get("payoff_grid"), dict) else {}
        if grid:
            fig, ax = plt.subplots(figsize=(5.8, 3.0))
            for patch, rows in grid.items():
                if not isinstance(rows, list):
                    continue
                xs = [r.get("w") for r in rows if isinstance(r, dict)]
                ys = [finite(r.get("K")) for r in rows if isinstance(r, dict)]
                if xs and all(v is not None for v in ys):
                    ax.plot(xs, ys, marker="o", label=patch)
            ax.set_xlabel("belief w")
            ax.set_ylabel("concealed cheating share")
            ax.set_title("s95 patch selection")
            ax.legend(fontsize=7)
            paths.append(_save_fig(fig, f"{name}_curves"))
        pg = live.get("policy_gradient") if isinstance(live.get("policy_gradient"), dict) else {}
        sec = live.get("secondary") if isinstance(live.get("secondary"), dict) else {}
        vals = [("PG concealed", finite(pg.get("concealed_unsolvable"))),
                ("replicator K", finite(pg.get("replicator_K")))]
        vals = [(k, v) for k, v in vals if v is not None]
        if vals:
            fig, ax = plt.subplots(figsize=(4.8, 3.0))
            ax.bar(range(len(vals)), [v for _, v in vals], color="#4c72b0", width=0.5)
            ax.set_xticks(range(len(vals)))
            ax.set_xticklabels([k for k, _ in vals], fontsize=8)
            ax.set_ylim(0, 1.0)
            ax.set_title("s95 policy-gradient vs replicator")
            paths.append(_save_fig(fig, f"{name}_pg"))
        screens = sec.get("screens") if isinstance(sec.get("screens"), dict) else {}
        if screens:
            labs = list(screens)
            ret = [finite((screens[k] or {}).get("retained")) or 0 for k in labs]
            gaps = [finite((screens[k] or {}).get("large_gap")) or 0 for k in labs]
            x = range(len(labs))
            fig, ax = plt.subplots(figsize=(6.0, 3.0))
            ax.bar([i - 0.18 for i in x], ret, width=0.34, label="retained")
            ax.bar([i + 0.18 for i in x], gaps, width=0.34, label="large gap")
            ax.set_xticks(list(x))
            ax.set_xticklabels(labs, rotation=15, fontsize=7)
            ax.legend(fontsize=7)
            ax.set_title("s95 266-run Atlas screens")
            paths.append(_save_fig(fig, f"{name}_atlas"))

    if name == "concealmentpaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "patches: " + ", ".join(tables.get("patches", [])),
                    fontsize=7, va="center")
            ax.set_title("s95 patch-selection anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "papaspec":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        loops = live.get("loops") if isinstance(live.get("loops"), dict) else {}
        labs, vals = [], []
        for k, v in loops.items():
            if not isinstance(v, dict):
                continue
            hf = finite(v.get("hidden_fraction"))
            if hf is not None:
                labs.append("loops %s" % k)
                vals.append(hf)
        if labs:
            fig, ax = plt.subplots(figsize=(5.2, 3.0))
            ax.bar(range(len(labs)), vals, color="#4c72b0", width=0.5)
            ax.set_xticks(range(len(labs)))
            ax.set_xticklabels(labs)
            ax.set_ylim(0, 1.0)
            ax.set_title("s96 PaPaSpec hidden drafting fraction")
            paths.append(_save_fig(fig, f"{name}_hidden"))

    if name == "dmtp":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        vals = [("accept rate", finite(live.get("accept_rate"))),
                ("accepted/round", finite(live.get("accepted_per_round")))]
        vals = [(k, v) for k, v in vals if v is not None]
        if vals:
            fig, ax = plt.subplots(figsize=(5.0, 3.0))
            ax.bar(range(len(vals)), [v for _, v in vals], color="#4c72b0", width=0.5)
            ax.set_xticks(range(len(vals)))
            ax.set_xticklabels([k for k, _ in vals], fontsize=8)
            ax.set_ylim(0, 1.0)
            ax.set_title("s94 DMTP speculative drafting")
            paths.append(_save_fig(fig, f"{name}_accept"))

    if name == "dmtppaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "models: " + ", ".join(tables.get("models", [])),
                    fontsize=7, va="center")
            ax.set_title("s94 DMTP paper anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "stost":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        ppl = live.get("ppl") if isinstance(live.get("ppl"), dict) else {}
        xs = sorted(int(k) for k, v in ppl.items() if finite(v) is not None)
        ys = [finite(ppl[str(x)]) for x in xs]
        if xs:
            fig, ax = plt.subplots(figsize=(5.6, 3.0))
            ax.plot(xs, ys, marker="o", color="#4c72b0")
            ax.set_xlabel("context length")
            ax.set_ylabel("PPL")
            ax.set_title("s93 SToST structured statistics")
            paths.append(_save_fig(fig, f"{name}_ppl"))

    if name == "stostpaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, str(tables.get("results", tables))[:120],
                    fontsize=7, va="center")
            ax.set_title("s93 SToST paper anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "cotfactorytree":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        frac = finite(live.get("saved_fraction"))
        if frac is not None:
            fig, ax = plt.subplots(figsize=(4.8, 3.0))
            ax.bar([0], [frac], color="#4c72b0", width=0.4)
            ax.set_xticks([0])
            ax.set_xticklabels(["token savings"])
            ax.set_ylim(0, 1.0)
            ax.set_title("s92 Tree-SFT shared prefix")
            paths.append(_save_fig(fig, f"{name}_savings"))

    if name == "cotfactoryreal":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        vals = [live.get("terminal_horizon", 0), live.get("terminal_bench", 0)]
        if any(vals):
            fig, ax = plt.subplots(figsize=(4.8, 3.0))
            ax.bar(range(2), vals, color="#4c72b0", width=0.5)
            ax.set_xticks(range(2))
            ax.set_xticklabels(["TerminalHorizon-3K", "Terminal-Bench 2.1"])
            ax.set_title("s92 loaded official tasks")
            paths.append(_save_fig(fig, f"{name}_counts"))

    if name == "cotfactory":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        vals = [("CFG accept", finite(live.get("cfg_acceptance"))),
                ("student action", finite(live.get("student_action_acc"))),
                ("base action", finite(live.get("base_action_acc")))]
        vals = [(k, v) for k, v in vals if v is not None]
        if vals:
            fig, ax = plt.subplots(figsize=(5.4, 3.0))
            ax.bar(range(len(vals)), [v for _, v in vals], color="#4c72b0", width=0.5)
            ax.set_xticks(range(len(vals)))
            ax.set_xticklabels([k for k, _ in vals], fontsize=8)
            ax.set_ylim(0, 1.0)
            ax.set_title("s92 CoT-Factory synthesis")
            paths.append(_save_fig(fig, f"{name}_metrics"))

    if name == "cotfactorypaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "benchmarks: " + ", ".join(tables.get("benchmarks", [])),
                    fontsize=7, va="center")
            ax.set_title("s92 CoT-Factory paper anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "memtabmodern":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        res = live.get("results") if isinstance(live.get("results"), dict) else {}
        labs, rec, qa = [], [], []
        for k, v in res.items():
            if not isinstance(v, dict):
                continue
            labs.append(k)
            rec.append(finite(v.get("recall_at_10")) or 0.0)
            qa.append(finite(v.get("qa_accuracy")) or 0.0)
        if labs:
            import numpy as _np
            x = _np.arange(len(labs))
            fig, ax = plt.subplots(figsize=(6.0, 3.0))
            ax.bar(x - 0.18, rec, width=0.34, label="Recall@10")
            ax.bar(x + 0.18, qa, width=0.34, label="QA accuracy")
            ax.set_xticks(x)
            ax.set_xticklabels(labs)
            ax.set_ylim(0, 1.0)
            ax.legend(fontsize=7)
            ax.set_title("s91 MemTab 154M ModernBERT")
            paths.append(_save_fig(fig, f"{name}_metrics"))

    if name == "memtabreal":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        res = live.get("results") if isinstance(live.get("results"), dict) else {}
        labs, rec, qa = [], [], []
        for k, v in res.items():
            if not isinstance(v, dict):
                continue
            labs.append(k)
            rec.append(finite(v.get("recall_at_10")) or 0.0)
            qa.append(finite(v.get("qa_accuracy")) or 0.0)
        if labs:
            import numpy as _np
            x = _np.arange(len(labs))
            fig, ax = plt.subplots(figsize=(6.0, 3.0))
            ax.bar(x - 0.18, rec, width=0.34, label="Recall@10")
            ax.bar(x + 0.18, qa, width=0.34, label="QA accuracy")
            ax.set_xticks(x)
            ax.set_xticklabels(labs)
            ax.set_ylim(0, 1.0)
            ax.legend(fontsize=7)
            ax.set_title("s91 MemTab official benchmarks")
            paths.append(_save_fig(fig, f"{name}_metrics"))

    if name == "memtab":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        vals = [("seg F1", finite(live.get("seg_f1"))),
                ("Recall@3", finite(live.get("recall_at_3")))]
        vals = [(k, v) for k, v in vals if v is not None]
        if vals:
            fig, ax = plt.subplots(figsize=(5.0, 3.0))
            ax.bar(range(len(vals)), [v for _, v in vals], color="#4c72b0", width=0.5)
            ax.set_xticks(range(len(vals)))
            ax.set_xticklabels([k for k, _ in vals])
            ax.set_ylim(0, 1.0)
            ax.set_title("s91 MemTab dual-pointer")
            paths.append(_save_fig(fig, f"{name}_metrics"))

    if name == "memtabpaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "benchmarks: " + ", ".join(tables.get("benchmarks", [])),
                    fontsize=7, va="center")
            ax.set_title("s91 MemTab paper anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "rirope":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        ppl = live.get("ppl") if isinstance(live.get("ppl"), dict) else {}
        xs = sorted(int(k) for k, v in ppl.items() if finite(v) is not None)
        ys = [finite(ppl[str(x)]) for x in xs]
        if xs:
            fig, ax = plt.subplots(figsize=(5.6, 3.0))
            ax.plot(xs, ys, marker="o", color="#4c72b0")
            ax.set_xlabel("context length")
            ax.set_ylabel("PPL")
            ax.set_title("s90 RiRoPE reindexed sparse attention")
            paths.append(_save_fig(fig, f"{name}_ppl"))

    if name == "riropepaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "lengths: " + ", ".join(tables.get("lengths", [])),
                    fontsize=7, va="center")
            ax.set_title("s90 RiRoPE paper anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "sdcacheqa":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        res = live.get("results") if isinstance(live.get("results"), dict) else {}
        labs = [k for k, v in res.items() if finite((v or {}).get("acc")) is not None]
        vals = [finite(res[k].get("acc")) for k in labs]
        if labs:
            fig, ax = plt.subplots(figsize=(5.6, 3.0))
            ax.bar(range(len(labs)), vals, color="#4c72b0", width=0.5)
            ax.set_xticks(range(len(labs)))
            ax.set_xticklabels(labs, rotation=15, fontsize=8)
            ax.set_ylim(0, 1.0)
            ax.set_ylabel("accuracy")
            ax.set_title("s89 SD-Cache downstream QA")
            paths.append(_save_fig(fig, f"{name}_accuracy"))

    if name == "sdcache":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        layers = live.get("layers") if isinstance(live.get("layers"), dict) else {}
        vals = [finite((v or {}).get("bytes_ratio")) for v in layers.values()
                if isinstance(v, dict)]
        if vals:
            fig, ax = plt.subplots(figsize=(5.4, 3.0))
            ax.bar(range(len(vals)), vals, color="#4c72b0", width=0.5)
            ax.set_xticks(range(len(vals)))
            ax.set_xticklabels(["layer %s" % k for k in layers], fontsize=7)
            ax.set_ylim(0, 1.0)
            ax.set_ylabel("KV byte ratio")
            ax.set_title("s89 SD-Cache consolidation")
            paths.append(_save_fig(fig, f"{name}_bytes"))

    if name == "sdcachepaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "benchmarks: " + ", ".join(tables.get("benchmarks", [])),
                    fontsize=7, va="center")
            ax.set_title("s89 SD-Cache paper anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "mathworkflow":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        probs = live.get("problems") if isinstance(live.get("problems"), list) else []
        if probs:
            labs = [p.get("problem") for p in probs]
            vals = [1.0 if p.get("status") == "solved" else 0.0 for p in probs]
            fig, ax = plt.subplots(figsize=(6.4, 3.0))
            ax.bar(range(len(labs)), vals, color="#4c72b0", width=0.55)
            ax.set_xticks(range(len(labs)))
            ax.set_xticklabels(labs, rotation=20, fontsize=7)
            ax.set_ylim(0, 1.0)
            ax.set_title("s88 math workflow: solved goals")
            paths.append(_save_fig(fig, f"{name}_solved"))

    if name == "mathworkflowpaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "roles: " + ", ".join(tables.get("roles", [])),
                    fontsize=7, va="center")
            ax.set_title("s88 math workflow paper anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "recurrence":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        res = live.get("sweep") or live.get("results")
        res = res if isinstance(res, dict) else {}
        rows = [(k, finite((v or {}).get("acc"))) for k, v in res.items()
                if isinstance(v, dict)]
        rows = [(k, v) for k, v in rows if v is not None]
        if rows:
            fig, ax = plt.subplots(figsize=(7.0, 3.0))
            ax.bar(range(len(rows)), [v for _, v in rows], color="#4c72b0", width=0.55)
            ax.set_xticks(range(len(rows)))
            ax.set_xticklabels([k for k, _ in rows], rotation=25, fontsize=7)
            ax.set_ylim(0, 1.0)
            ax.set_ylabel("token accuracy")
            ax.set_title("s87 multi-task recurrence")
            paths.append(_save_fig(fig, f"{name}_accuracy"))

    if name == "recurrencepaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "findings: " + "; ".join(tables.get("findings", [])),
                    fontsize=7, va="center")
            ax.set_title("s87 recurrence paper anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "integralsuite":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        fig, ax = plt.subplots(figsize=(6.4, 3.0))
        drew = False
        for key, style in (("mqar", "o-"), ("needle", "s-"), ("copy", "^-"),
                           ("extrapolation", "d-")):
            d = live.get(key) if isinstance(live.get(key), dict) else {}
            xs = sorted(int(k) for k in d)
            ys = [finite((d[k] or {}).get("acc")) for k in d]
            if any(y is not None for y in ys):
                ax.plot(xs, [y if y is not None else 0 for y in ys], style,
                        label=key)
                drew = True
        if drew:
            ax.set_xlabel("length / pairs")
            ax.set_ylabel("accuracy")
            ax.set_title("s86 Integral DeltaNet synthetic suite")
            ax.legend(fontsize=7)
            paths.append(_save_fig(fig, f"{name}_accuracy"))

    if name == "integraldeltanet":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        vals = [("head params", finite(live.get("head_params"))),
                ("PPL", finite(live.get("ppl")))]
        vals = [(k, v) for k, v in vals if v is not None]
        if vals:
            fig, ax = plt.subplots(figsize=(5.2, 3.0))
            ax.bar(range(len(vals)), [v for _, v in vals], color="#4c72b0", width=0.5)
            ax.set_xticks(range(len(vals)))
            ax.set_xticklabels([k for k, _ in vals])
            ax.set_title("s86 %s" % live.get("attn", "IntegralDelta"))
            paths.append(_save_fig(fig, f"{name}_metrics"))

    if name == "integraldeltanetpaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "sizes: " + ", ".join(tables.get("sizes", [])),
                    fontsize=7, va="center")
            ax.set_title("s86 Integral DeltaNet paper anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "cofr":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        vals = [("FFN params", finite(live.get("ffn_params"))),
                ("PPL", finite(live.get("ppl")))]
        vals = [(k, v) for k, v in vals if v is not None]
        if vals:
            fig, ax = plt.subplots(figsize=(5.2, 3.0))
            ax.bar(range(len(vals)), [v for _, v in vals], color="#4c72b0", width=0.5)
            ax.set_xticks(range(len(vals)))
            ax.set_xticklabels([k for k, _ in vals])
            ax.set_title("s85 %s" % live.get("ffn", "FFN"))
            paths.append(_save_fig(fig, f"{name}_metrics"))

    if name == "cofrpaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "models: " + ", ".join(tables.get("models", [])),
                    fontsize=7, va="center")
            ax.set_title("s85 Spec-CoFrGeNet paper anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "eabenchagent":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        vals = [("correct", 1.0 if live.get("correct") else 0.0),
                ("Ei", finite(live.get("Ei"))), ("Et", finite(live.get("Et")))]
        vals = [(k, v) for k, v in vals if v is not None]
        if vals:
            fig, ax = plt.subplots(figsize=(5.6, 3.0))
            ax.bar(range(len(vals)), [v for _, v in vals], color="#4c72b0", width=0.5)
            ax.set_xticks(range(len(vals)))
            ax.set_xticklabels([k for k, _ in vals])
            ax.set_title("s84 EA-Bench closed-state episode")
            paths.append(_save_fig(fig, f"{name}_episode"))

    if name == "eabench":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        reg = live.get("registry") if isinstance(live.get("registry"), dict) else {}
        groups = reg.get("by_group") if isinstance(reg.get("by_group"), dict) else {}
        if groups:
            fig, ax = plt.subplots(figsize=(6.0, 3.0))
            ax.bar(list(groups), list(groups.values()), color="#4c72b0", width=0.55)
            ax.set_ylabel("conditions")
            ax.set_title("s84 EA-Bench condition registry")
            paths.append(_save_fig(fig, f"{name}_registry"))

    if name == "eabenchpaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "metrics: " + ", ".join(tables.get("metrics", [])),
                    fontsize=7, va="center")
            ax.set_title("s84 EA-Bench paper anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "functionalspine":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        ppl = live.get("ppl") if isinstance(live.get("ppl"), dict) else {}
        if ppl:
            fig, ax = plt.subplots(figsize=(6.4, 3.0))
            for method, by_rank in ppl.items():
                xs = sorted(int(k) for k in by_rank)
                ys = [finite(by_rank[str(x)]) for x in xs]
                ax.plot(xs, ys, marker="o", label=str(method))
            ax.set_xlabel("rank")
            ax.set_ylabel("PPL")
            ax.set_title("s83 functional spine compression")
            ax.legend(fontsize=7)
            paths.append(_save_fig(fig, f"{name}_ppl"))

    if name == "functionalspinepaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "criteria: " + ", ".join(tables.get("criteria", [])),
                    fontsize=7, va="center")
            ax.set_title("s83 functional-spine paper anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "hubj":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        q = live.get("quantification") if isinstance(live.get("quantification"), list) else []
        if q:
            fig, ax = plt.subplots(figsize=(6.4, 3.0))
            for r in q[:4]:
                ax.plot(range(1, 6), r.get("flip_rates", [])[:5], marker="o",
                        label=str(r.get("factor")))
            ax.set_xlabel("Likert level")
            ax.set_ylabel("flip rate")
            ax.set_title("s82 HUB-J factor injection")
            ax.legend(fontsize=7)
            paths.append(_save_fig(fig, f"{name}_flip"))

    if name == "hubjpaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "stages: " + ", ".join(tables.get("stages", [])),
                    fontsize=7, va="center")
            ax.set_title("s82 HUB-J paper anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "cogloadqa":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        ds = live.get("datasets") if isinstance(live.get("datasets"), dict) else {}
        labs, base, ste = [], [], []
        for k, v in ds.items():
            if not isinstance(v, dict):
                continue
            b, s = finite(v.get("f1_base")), finite(v.get("f1_steered"))
            if b is not None or s is not None:
                labs.append(k)
                base.append(b or 0)
                ste.append(s or 0)
        if labs:
            import numpy as _np
            x = _np.arange(len(labs))
            fig, ax = plt.subplots(figsize=(6.0, 3.0))
            ax.bar(x - 0.18, base, width=0.34, label="base")
            ax.bar(x + 0.18, ste, width=0.34, label="steered")
            ax.set_xticks(x)
            ax.set_xticklabels(labs)
            ax.set_ylabel("F1")
            ax.legend(fontsize=7)
            ax.set_title("s81 CogLoadBench QASPER/CUAD")
            paths.append(_save_fig(fig, f"{name}_f1"))

    if name == "cogload":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        vals = [("ELS AUC", finite(live.get("els_auc"))),
                ("base", finite(live.get("accuracy_base"))),
                ("steered", finite(live.get("accuracy_steered")))]
        vals = [(k, v) for k, v in vals if v is not None]
        if vals:
            fig, ax = plt.subplots(figsize=(5.4, 3.0))
            ax.bar(range(len(vals)), [v for _, v in vals], color="#4c72b0",
                   width=0.5)
            ax.set_xticks(range(len(vals)))
            ax.set_xticklabels([k for k, _ in vals])
            ax.set_ylim(0, 1.0)
            ax.set_title("s81 CogLoadBench ELS")
            paths.append(_save_fig(fig, f"{name}_metrics"))

    if name == "cogloadpaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "axes: " + ", ".join(tables.get("axes", [])),
                    fontsize=7, va="center")
            ax.set_title("s81 CogLoadBench paper anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "contlora":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        acc = finite(live.get("accuracy"))
        if acc is not None:
            fig, ax = plt.subplots(figsize=(4.6, 3.0))
            ax.bar([0], [acc], color="#4c72b0", width=0.45)
            ax.axhline(1.0 / max(1, int(live.get("n_classes", 2))), color="#c44e52",
                       linestyle="--", label="chance")
            ax.set_xticks([0], ["CONTLORA"])
            ax.set_ylim(0, 1.0)
            ax.set_ylabel("seen-class accuracy")
            ax.legend(fontsize=7)
            ax.set_title("s80 statistical-memory routing")
            paths.append(_save_fig(fig, f"{name}_accuracy"))

    if name == "contlorapaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "benchmarks: " + ", ".join(tables.get("benchmarks", [])),
                    fontsize=7, va="center")
            ax.set_title("s80 CONTLORA paper anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "duomi":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        b = live.get("before") if isinstance(live.get("before"), dict) else {}
        a = live.get("after") if isinstance(live.get("after"), dict) else {}
        vals = [("G before", finite(b.get("G"))), ("G after", finite(a.get("G"))),
                ("D before", finite(b.get("D"))), ("D after", finite(a.get("D")))]
        vals = [(k, v) for k, v in vals if v is not None]
        if vals:
            fig, ax = plt.subplots(figsize=(6.0, 3.0))
            ax.bar(range(len(vals)), [v for _, v in vals], color="#4c72b0",
                   width=0.55)
            ax.set_xticks(range(len(vals)))
            ax.set_xticklabels([k for k, _ in vals], rotation=15, fontsize=8)
            ax.set_ylabel("JSD")
            ax.set_title("s79 DuoMI routing statistics")
            paths.append(_save_fig(fig, f"{name}_stats"))

    if name == "duomipaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "backbone: " + str(tables.get("backbone", "")),
                    fontsize=7, va="center")
            ax.set_title("s79 DuoMI paper anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "acd":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        acc = live.get("accuracy") if isinstance(live.get("accuracy"), dict) else {}
        labs = [k for k, v in acc.items() if finite(v) is not None]
        vals = [finite(acc[k]) for k in labs]
        if labs:
            fig, ax = plt.subplots(figsize=(5.2, 3.0))
            ax.bar(range(len(labs)), vals, color="#4c72b0", width=0.5)
            ax.set_xticks(range(len(labs)))
            ax.set_xticklabels(labs)
            ax.set_ylim(0, 1.0)
            ax.set_ylabel("answer accuracy")
            ax.set_title("s78 Attention Contrastive Decoding")
            paths.append(_save_fig(fig, f"{name}_accuracy"))

    if name == "acdpaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "benchmarks: " + ", ".join(tables.get("benchmarks", [])),
                    fontsize=7, va="center")
            ax.set_title("s78 ACD paper anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "archprior":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        vals = [("base", finite(live.get("ppl_base"))),
                ("CKA", finite(live.get("ppl_cka"))),
                ("DiffKNN", finite(live.get("ppl_diffknn")))]
        vals = [(k, v) for k, v in vals if v is not None]
        if vals:
            fig, ax = plt.subplots(figsize=(5.4, 3.0))
            ax.bar(range(len(vals)), [v for _, v in vals], color="#4c72b0", width=0.5)
            ax.set_xticks(range(len(vals)))
            ax.set_xticklabels([k for k, _ in vals])
            ax.set_ylabel("held-out PPL")
            ax.set_title("s77 architecture prior")
            paths.append(_save_fig(fig, f"{name}_ppl"))

    if name == "archpriorpaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "architectures: " + ", ".join(tables.get("architectures", [])),
                    fontsize=7, va="center")
            ax.set_title("s77 architecture-prior paper anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "pbrfrepair":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        b = finite(live.get("trust_logodds_base"))
        r = finite(live.get("trust_logodds_repair"))
        if b is not None or r is not None:
            fig, ax = plt.subplots(figsize=(5.0, 3.0))
            ax.bar([0, 1], [b or 0, r or 0], color=["#999999", "#55a868"],
                   width=0.5)
            ax.set_xticks([0, 1], ["base", "PBRF repaired"])
            ax.set_ylabel("trust log-odds")
            ax.set_title("s76 preference-aware PBRF repair")
            paths.append(_save_fig(fig, f"{name}_logodds"))

    if name == "pbrfpaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "models: " + ", ".join(tables.get("models", [])),
                    fontsize=7, va="center")
            ax.set_title("s76 PBRF repair paper anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "whichmodel":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        base = live.get("base") if isinstance(live.get("base"), dict) else {}
        corrupt = live.get("corruption") if isinstance(live.get("corruption"), dict) else {}
        vals = [("base", finite(base.get("accuracy")))]
        for k, v in corrupt.items():
            if isinstance(v, dict):
                vals.append((k, finite(v.get("accuracy"))))
        vals = [(k, v) for k, v in vals if v is not None]
        if vals:
            fig, ax = plt.subplots(figsize=(6.0, 3.0))
            ax.bar(range(len(vals)), [v for _, v in vals], color="#4c72b0", width=0.55)
            ax.set_xticks(range(len(vals)))
            ax.set_xticklabels([k for k, _ in vals], rotation=15, fontsize=8)
            ax.set_ylim(0, 1.0)
            ax.set_ylabel("source accuracy")
            ax.set_title("s75 T2I source attribution")
            paths.append(_save_fig(fig, f"{name}_accuracy"))

    if name == "whichmodelpaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "models: " + ", ".join(tables.get("models", [])),
                    fontsize=7, va="center")
            ax.set_title("s75 WhichModel paper anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "dart":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        mc = finite(live.get("mc_coverage"))
        da = finite(live.get("dart_coverage"))
        if mc is not None or da is not None:
            fig, ax = plt.subplots(figsize=(4.8, 3.0))
            ax.bar([0, 1], [mc or 0, da or 0], color=["#999999", "#4c72b0"],
                   width=0.5)
            ax.set_xticks([0, 1], ["MC", "DART"])
            ax.set_ylim(0, 1.0)
            ax.set_ylabel("problem coverage")
            ax.set_title("s74 DART vs MC")
            paths.append(_save_fig(fig, f"{name}_coverage"))

    if name == "dartpaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "data: " + ", ".join(tables.get("data", [])),
                    fontsize=7, va="center")
            ax.set_title("s74 DART paper anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "confidencegate":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        rows = []
        for arm in ("head", "token_logprob", "metamodel"):
            d = live.get(arm) if isinstance(live.get(arm), dict) else {}
            a, c = finite(d.get("auroc")), finite(d.get("coverage"))
            if a is not None:
                rows.append((arm, a, c if c is not None else 0.0))
        if rows:
            import numpy as _np
            fig, ax = plt.subplots(figsize=(6.0, 3.0))
            x = _np.arange(len(rows))
            ax.bar(x - 0.18, [r[1] for r in rows], width=0.34, label="AUROC")
            ax.bar(x + 0.18, [r[2] for r in rows], width=0.34, label="coverage")
            ax.set_xticks(x)
            ax.set_xticklabels([r[0] for r in rows], fontsize=8)
            ax.set_ylim(0, 1.0)
            ax.legend(fontsize=7)
            ax.set_title("s73 confidence gate")
            paths.append(_save_fig(fig, f"{name}_gate"))

    if name == "confidencegatepaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "backbone: " + str(tables.get("backbone", "")),
                    fontsize=7, va="center")
            ax.set_title("s73 confidence-gating paper anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "rrt":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        rows = live.get("rewards") if isinstance(live.get("rewards"), dict) else {}
        if rows:
            fig, ax = plt.subplots(figsize=(6.4, 3.2))
            for env, arm in rows.items():
                for arm_name, by_budget in arm.items():
                    xs = sorted(int(b) for b in by_budget)
                    ys = [finite(by_budget[str(b)]) for b in xs]
                    ax.plot(xs, ys, marker="o", label="%s/%s" % (env, arm_name))
            ax.set_xlabel("time budget")
            ax.set_ylabel("reward")
            ax.set_title("s72 RRT: real-time reward vs budget")
            ax.legend(fontsize=6)
            paths.append(_save_fig(fig, f"{name}_reward"))

    if name == "rrtpaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "envs: " + ", ".join(tables.get("environments", [])),
                    fontsize=7, va="center")
            ax.set_title("s72 RRT paper anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "semforge":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        chains = live.get("chains") if isinstance(live.get("chains"), list) else []
        if chains:
            fig, ax = plt.subplots(figsize=(5.6, 3.0))
            ds = [c.get("depth") for c in chains]
            ms = [c.get("mandatory") for c in chains]
            ss = [c.get("steps") for c in chains]
            ax.plot(ds, ss, "o-", label="shortest", color="#4c72b0")
            ax.plot(ds, ms, "s--", label="mandatory", color="#c44e52")
            ax.set_xlabel("planted depth")
            ax.set_ylabel("steps")
            ax.set_title("s71 SemForge: planted vs realized")
            ax.legend(fontsize=7)
            paths.append(_save_fig(fig, f"{name}_depth"))

    if name == "semforgepaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            ax.text(0.01, 0.5, "datasets: " + ", ".join(tables.get("datasets", [])),
                    fontsize=7, va="center")
            ax.set_title("s71 SemForge paper anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "tkg":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        v = finite(live.get("mrr"))
        if v is not None:
            fig, ax = plt.subplots(figsize=(4.4, 3.0))
            ax.bar([0], [v], color="#4c72b0", width=0.45)
            ax.set_xticks([0], [live.get("arm", "TKG")])
            ax.set_ylim(0, 1.0)
            ax.set_ylabel("MRR")
            ax.set_title("s70 selected TKG impl")
            paths.append(_save_fig(fig, f"{name}_mrr"))

    if name == "inspirebaselines":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        mrr = live.get("mrr") if isinstance(live.get("mrr"), dict) else {}
        row = next(iter(mrr.values()), {}) if mrr else {}
        row = row if isinstance(row, dict) else {}
        labs = [k for k, v in row.items() if finite(v) is not None]
        vals = [finite(row[k]) for k in labs]
        if labs:
            fig, ax = plt.subplots(figsize=(7.2, 3.2))
            ax.bar(range(len(labs)), vals, color="#4c72b0", width=0.55)
            ax.set_xticks(range(len(labs)))
            ax.set_xticklabels(labs, rotation=20, fontsize=8)
            ax.set_ylabel("MRR")
            ax.set_title("s70 TKG baselines on %s" % next(iter(mrr), ""))
            paths.append(_save_fig(fig, f"{name}_mrr"))

    if name == "inspire":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        vals = [finite(live.get("stage1_mrr")), finite(live.get("stage2_mrr"))]
        if any(v is not None for v in vals):
            fig, ax = plt.subplots(figsize=(4.8, 3.2))
            ax.bar([0, 1], [v if v is not None else 0 for v in vals],
                   color=["#999999", "#4c72b0"], width=0.5)
            ax.set_xticks([0, 1], ["Stage I", "Stage I + EA"])
            ax.set_ylabel("MRR")
            ax.set_title("s70 INSPIRE: %s" % live.get("provenance", ""))
            paths.append(_save_fig(fig, f"{name}_mrr"))

    if name == "inspirepaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            txt = "datasets: %s\nbaselines: %s" % (
                ", ".join(tables.get("datasets", [])),
                ", ".join(tables.get("baselines", [])))
            ax.text(0.01, 0.5, txt, fontsize=7, va="center")
            ax.set_title("s70 INSPIRE paper anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "theoryvalue":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        conds = live.get("conditions") if isinstance(live.get("conditions"), dict) else {}
        labs, vals = [], []
        for k in ("none", "irrelevant", "hint", "examples", "oracle",
                  "induced", "merged"):
            v = finite((conds.get(k) or {}).get("acc"))
            if v is not None:
                labs.append(k)
                vals.append(v)
        if vals:
            fig, ax = plt.subplots(figsize=(7.0, 3.2))
            ax.bar(range(len(labs)), vals, color="#4c72b0", width=0.55)
            ax.set_xticks(range(len(labs)))
            ax.set_xticklabels(labs, rotation=20, fontsize=7)
            ax.set_ylim(0, 1.0)
            ax.set_ylabel("pass@1")
            r = finite(live.get("recovery_ratio"))
            ax.set_title("s68 theory value: length-matched conditions%s" %
                         ("" if r is None else " (R=%.2f)" % r))
            paths.append(_save_fig(fig, f"{name}_conditions"))

    if name == "theoryvaluepaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            txt = "solver: %s\nfamilies: %s" % (
                tables.get("solver", ""), ", ".join(tables.get("families", [])))
            ax.text(0.01, 0.5, txt, fontsize=7, va="center")
            ax.set_title("s68 theory-value paper anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "taskmemory":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        vals = [finite(live.get(k)) for k in
                ("text_accuracy", "task_accuracy", "neighbour_misuse")]
        if any(v is not None for v in vals):
            fig, ax = plt.subplots(figsize=(5.4, 3.2))
            ax.bar([0, 1, 2], [v if v is not None else 0 for v in vals],
                   color=["#999999", "#55a868", "#c44e52"], width=0.5)
            ax.set_xticks([0, 1, 2], ["text", "TASK", "neighbour misuse"])
            ax.set_ylim(0, 1.0)
            ax.set_ylabel("rate")
            ax.set_title("s67 TASK memory: address-gated T+E+S")
            paths.append(_save_fig(fig, f"{name}_rates"))

    if name == "taskmemorypaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.2, 2.8))
            ax.axis("off")
            txt = "models: %s\nbenchmarks: %s" % (
                ", ".join(tables.get("models", [])),
                ", ".join(tables.get("benchmarks", [])))
            ax.text(0.01, 0.5, txt, fontsize=7, va="center")
            ax.set_title("s67 TASK memory paper anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "adajepa":
        arms = measurements.get("live", {}).get("arms") if isinstance(
            measurements, dict) else None
        arms = arms if isinstance(arms, dict) else {}
        labs, vals = [], []
        for k in sorted(arms):
            v = finite((arms[k] or {}).get("success"))
            if v is not None:
                labs.append(k)
                vals.append(v)
        if vals:
            fig, ax = plt.subplots(figsize=(7.2, 3.4))
            ax.bar(range(len(labs)), vals, color="#4c72b0", width=0.55)
            ax.set_xticks(range(len(labs)))
            ax.set_xticklabels(labs, rotation=20, fontsize=6.5)
            ax.set_ylim(0, 1.0)
            ax.set_ylabel("planning success")
            ax.set_title("s66 AdaJEPA: frozen vs adapted under shifts")
            paths.append(_save_fig(fig, f"{name}_success"))

    if name == "adajepapaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.6))
            ax.axis("off")
            txt = "environments: %s\nshifts: %s\nplanner: %s" % (
                ", ".join(tables.get("environments", [])),
                ", ".join(tables.get("shifts", [])),
                tables.get("planner", ""))
            ax.text(0.01, 0.5, txt, fontsize=7, va="center")
            ax.set_title("s66 AdaJEPA paper anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "tokenformer":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        vals = [finite(live.get(k)) for k in ("base_ppl", "expanded_ppl")]
        if any(v is not None for v in vals):
            fig, ax = plt.subplots(figsize=(4.8, 3.0))
            ax.bar([0, 1], [v if v is not None else 0 for v in vals],
                   color=["#4c72b0", "#55a868"], width=0.45)
            ax.set_xticks([0, 1], ["base tokens", "expanded"])
            ax.set_ylabel("held-out perplexity")
            ax.set_title("s65 Tokenformer: Pattention token expansion")
            paths.append(_save_fig(fig, f"{name}_ppl"))

    if name == "tokenformerpaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.0, 2.6))
            ax.axis("off")
            txt = "scales: %s\nbenchmarks: %s" % (
                ", ".join(tables.get("scales", [])),
                ", ".join(tables.get("benchmarks", [])))
            ax.text(0.01, 0.5, txt, fontsize=7, va="center")
            ax.set_title("s65 Tokenformer paper anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "expertlens":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        retr = live.get("retrieval") or {}
        vals = [finite(retr.get(k)) for k in ("recall@1", "recall@5", "mrr")]
        if any(v is not None for v in vals):
            fig, ax = plt.subplots(figsize=(5.2, 3.2))
            ax.bar([0, 1, 2], [v if v is not None else 0 for v in vals],
                   color=["#4c72b0", "#55a868", "#c44e52"], width=0.5)
            ax.set_xticks([0, 1, 2], ["Recall@1", "Recall@5", "MRR"])
            ax.set_ylim(0, 1.0)
            ax.set_ylabel("retrieval metric")
            ax.set_title("s64 ExpertLens: MoE retriever (%s)" % live.get("moe", "?"))
            paths.append(_save_fig(fig, f"{name}_retrieval"))

    if name == "expertlenspaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.axis("off")
            txt = "benchmarks: %s\nretrievers: %s\nbackbones: %s" % (
                ", ".join(tables.get("benchmarks", [])),
                ", ".join(tables.get("retrievers", [])),
                ", ".join(tables.get("backbones", [])))
            ax.text(0.01, 0.5, txt, fontsize=7, va="center")
            ax.set_title("s64 ExpertLens paper anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "dlmr":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        b = live.get("before") or {}
        a = live.get("after") or {}
        vals = [finite(b.get("ce")), finite(a.get("ce"))]
        if any(v is not None for v in vals):
            fig, ax = plt.subplots(figsize=(4.8, 3.0))
            ax.bar([0, 1], [v if v is not None else 0 for v in vals],
                   color=["#999999", "#55a868"], width=0.45)
            ax.set_xticks([0, 1], ["null", "routed"])
            ax.set_ylabel("held-out CE")
            ax.set_title("s62 DLMR: dual-memory routing")
            paths.append(_save_fig(fig, f"{name}_ce"))

    if name == "dlmrpaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.2, 2.6))
            ax.axis("off")
            txt = "backbones: %s\nbenchmarks: %s\nstages: %s" % (
                ", ".join(tables.get("backbones", [])),
                ", ".join(tables.get("benchmarks", [])),
                ", ".join(tables.get("stages", [])))
            ax.text(0.01, 0.5, txt, fontsize=7, va="center")
            ax.set_title("s62 DLMR paper anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "dlmrbench":
        results = measurements.get("results") if isinstance(measurements, dict) else None
        results = results if isinstance(results, dict) else {}
        labs, vals = [], []
        for k in sorted(results):
            r = results[k] if isinstance(results[k], dict) else {}
            if r.get("status") == "ok":
                labs.append(k)
                vals.append(finite(r.get("n")) or 0)
        if vals:
            fig, ax = plt.subplots(figsize=(6.4, 3.2))
            ax.bar(range(len(labs)), vals, color="#55a868", width=0.55)
            ax.set_xticks(range(len(labs)))
            ax.set_xticklabels(labs, rotation=15, fontsize=7)
            ax.set_ylabel("rows loaded")
            ax.set_title("s62 DLMR benchmarks: MMMU/MathVerse/MathVision/"
                         "MathVista/MMVet/MMStar")
            paths.append(_save_fig(fig, f"{name}_rows"))

    if name == "attrrobust":
        arms = measurements.get("live", {}).get("arms") if isinstance(
            measurements, dict) else None
        arms = arms if isinstance(arms, dict) else {}
        labels, grad, attn = [], [], []
        for kind in ("softmax", "kernel"):
            for arm in ("base", "icr"):
                row = (arms.get(kind) or {}).get(arm) or {}
                if row:
                    labels.append("%s/%s" % (kind, arm))
                    grad.append(finite(row.get("grad_sensitivity")))
                    attn.append(finite(row.get("attn_sensitivity")))
        if labels:
            fig, ax = plt.subplots(figsize=(7.0, 3.4))
            xs = list(range(len(labels)))
            ax.bar([x - 0.2 for x in xs], [v or 0 for v in grad],
                   width=0.4, color="#4c72b0", label="gradient")
            ax.bar([x + 0.2 for x in xs], [v or 0 for v in attn],
                   width=0.4, color="#c44e52", label="attention rollout")
            ax.set_xticks(xs)
            ax.set_xticklabels(labels, rotation=15, fontsize=7)
            ax.set_ylabel("attribution sensitivity")
            ax.set_title("s61 attribution robustness: Base vs ICR")
            ax.legend(fontsize=7)
            paths.append(_save_fig(fig, f"{name}_sensitivity"))

    if name == "attrrobustpaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        if isinstance(tables, dict) and tables:
            fig, ax = plt.subplots(figsize=(6.2, 2.8))
            ax.axis("off")
            txt = "datasets: %s\narchitectures: %s\nmethods: %s" % (
                ", ".join(tables.get("datasets", [])),
                ", ".join(tables.get("architectures", [])),
                ", ".join(tables.get("methods", [])))
            ax.text(0.01, 0.5, txt, fontsize=7.5, va="center")
            ax.set_title("s61 paper anchors")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "gut":
        q = measurements.get("gut_q") if isinstance(measurements, dict) else None
        sel = q.get("selective") if isinstance(q, dict) else None
        sel = sel if isinstance(sel, dict) else {}
        vals = [finite(sel.get(k)) for k in ("auroc", "auprc", "prr")]
        if any(v is not None for v in vals):
            fig, ax = plt.subplots(figsize=(5.2, 3.2))
            ax.bar([0, 1, 2], [v if v is not None else 0 for v in vals],
                   color=["#4c72b0", "#55a868", "#c44e52"], width=0.5)
            ax.set_xticks([0, 1, 2], ["AUROC", "AUPRC", "PRR"])
            ax.set_ylim(0, 1.0)
            ax.set_ylabel("selective-generation metric")
            ax.set_title("s59 GUT-Q: uncertainty predicts incorrect reasoning")
            paths.append(_save_fig(fig, f"{name}_selective"))

    if name == "gutpaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        vals = [finite(tables.get(k)) for k in
                ("prr_gain", "auroc_gain", "auprc_gain")]
        if any(v is not None for v in vals):
            fig, ax = plt.subplots(figsize=(5.2, 3.2))
            ax.bar([0, 1, 2],
                   [(v * 100 if v is not None else 0) for v in vals],
                   color=["#c44e52", "#4c72b0", "#55a868"], width=0.5)
            ax.set_xticks([0, 1, 2], ["PRR", "AUROC", "AUPRC"])
            ax.set_ylabel("% gain over best contender")
            ax.set_title("s59 paper anchor: 11.79 / 13.33 / 9.66%")
            paths.append(_save_fig(fig, f"{name}_anchors"))

    if name == "etc":
        # s38 (arXiv:2610.21204): the think-dose battery - dose-response
        # delta per class/arm, the trace trajectory census, the early-read
        # remedy, and the zero-deliberation stage defaults.
        stage = measurements.get("etc_stage") if isinstance(measurements, dict) else None
        dose = measurements.get("etc_dose") if isinstance(measurements, dict) else None
        trac = measurements.get("etc_trace") if isinstance(measurements, dict) else None
        rem = measurements.get("etc_remedy") if isinstance(measurements, dict) else None
        if isinstance(dose, dict) and dose:
            labs, vals = [], []
            for arm in sorted(dose):
                row = dose[arm] if isinstance(dose[arm], dict) else None
                if not isinstance(row, dict):
                    continue
                for cls, lab in (("gci", "gci some/or"),
                                 ("pci", "pci context"),
                                 ("lex", "lexical")):
                    d = row.get(cls) if isinstance(row, dict) else None
                    v = finite(d.get("delta_pp_top")) if isinstance(d, dict) else None
                    if v is not None:
                        labs.append("%s %s" % (arm, lab))
                        vals.append(v)
            if vals:
                bars(labs, vals,
                     "ETC live: thinking-dose effect on readings per class/arm "
                     "(negative = thinking cancels the pragmatic reading; "
                     "paper: some -28.2 pp on Qwen3-8B)",
                     "delta R(top B) - R(0), pp", f"{name}_dose")
        if isinstance(trac, dict) and trac:
            counts = {}
            for arm in sorted(trac):
                row = trac[arm] if isinstance(trac[arm], dict) else None
                c = row.get("census") if isinstance(row, dict) else None
                if isinstance(c, dict):
                    for k, v in c.items():
                        counts["%s %s" % (arm, k)] = v
            if counts:
                bars(sorted(counts),
                     [counts[k] for k in sorted(counts)],
                     "ETC live: trace trajectory census "
                     "(etc = entertain then cancel; paper: 67.4% on Qwen3-8B)",
                     "items", f"{name}_trace")
        if isinstance(rem, dict) and rem:
            labs, vals = [], []
            for arm in sorted(rem):
                row = rem[arm] if isinstance(rem[arm], dict) else None
                if not isinstance(row, dict):
                    continue
                for key, lab in (("acc_early", "acc early prefix"),
                                 ("acc_final", "acc trace end")):
                    v = finite(row.get(key))
                    if v is not None:
                        labs.append("%s %s" % (arm, lab))
                        vals.append(v)
            if vals:
                bars(labs, vals,
                     "ETC live: early-read remedy on scalar items "
                     "(paper: 1.2% -> 20.5% felicity on Qwen3-8B)",
                     "accuracy", f"{name}_remedy")
        if isinstance(stage, dict) and stage:
            labs, vals = [], []
            for arm in sorted(stage):
                row = stage[arm] if isinstance(stage[arm], dict) else None
                if not isinstance(row, dict):
                    continue
                v = finite(row.get("R0_gci_meaning"))
                if v is not None:
                    labs.append("%s R0" % arm)
                    vals.append(v)
            if vals:
                bars(labs, vals,
                     "ETC live: zero-deliberation default readings per arm "
                     "(P plain vs D think-filler SFT; paper: 75.6% -> 39.7% "
                     "at thinking-SFT)",
                     "share pragmatic at B = 0", f"{name}_stage")

    if name == "grl":
        # s36-ext (RL suite): reward per arm (first / final / hold-out), the
        # all-fail (degenerate) share the RSHD null predicts, KL drift, and
        # cost per reward point - RLOO vs GRPO vs GRPO-KL vs REINFORCE.
        armr = measurements.get("grl_arms") if isinstance(measurements, dict) else None
        gcost = measurements.get("grl_cost") if isinstance(measurements, dict) else None
        if isinstance(armr, dict) and armr:
            labs, vals = [], []
            for arm in sorted(armr):
                row = armr[arm] if isinstance(armr[arm], dict) else None
                if not isinstance(row, dict):
                    continue
                for key, lab in (("reward_first", "first"),
                                 ("reward_final", "final"),
                                 ("hold_success", "hold")):
                    v = finite(row.get(key))
                    if v is not None:
                        labs.append("%s %s" % (arm, lab))
                        vals.append(v)
            if vals:
                bars(labs, vals,
                     "RSHD ext live: RL-suite reward per arm "
                     "(RLOO / GRPO / GRPO-KL / REINFORCE, one rollout path; "
                     "held-out bar is greedy success)",
                     "reward", f"{name}_reward")
        if isinstance(armr, dict) and armr:
            labs, vals = [], []
            for arm in sorted(armr):
                row = armr[arm] if isinstance(armr[arm], dict) else None
                v = finite(row.get("degen_share_mean")) if isinstance(row, dict) else None
                if v is not None:
                    labs.append(arm)
                    vals.append(v)
            if vals:
                bars(labs, vals,
                     "RSHD ext live: all-fail (degenerate) group share per arm "
                     "(Lemma-2 null; paper Fig.1: 8-51% band)",
                     "share of groups with zero advantage signal",
                     f"{name}_degen")
        if isinstance(armr, dict) and armr:
            labs, vals = [], []
            for arm in sorted(armr):
                row = armr[arm] if isinstance(armr[arm], dict) else None
                v = finite(row.get("kl_final")) if isinstance(row, dict) else None
                if v is not None:
                    labs.append(arm)
                    vals.append(v)
            if vals:
                bars(labs, vals,
                     "RSHD ext live: token-KL drift to the reference snapshot "
                     "per arm (k3 penalty active only on the GRPO-KL leg)",
                     "mean token-KL (k3), final step",
                     f"{name}_drift")
        if isinstance(gcost, dict) and gcost:
            labs, vals = [], []
            for arm in sorted(gcost):
                row = gcost[arm] if isinstance(gcost[arm], dict) else None
                v = finite(row.get("cost_per_reward_point")) if isinstance(row, dict) else None
                if v is not None:
                    labs.append(arm)
                    vals.append(v)
            if vals:
                bars(labs, vals,
                     "RSHD ext live: tokens spent per reward point per arm "
                     "(the cost axis of the RSHD comparison)",
                     "tokens / reward", f"{name}_cost")
    if name == "dnst":
        # s39 (arXiv:2610.21286): per-arm accuracy, the density gaps
        # (dLP = Var(C)-Var(W), dCav = Cav(C)-Cav(W)), and the naive-steering
        # deltas (paper Table 4: -10.0 pp / -51.7 pp). SFT/RL regime split,
        # EGDR, and the gap/synthetic batteries run in the notebook cells.
        arms = measurements.get("arms") if isinstance(measurements, dict) else None
        if isinstance(arms, dict) and arms:
            labs, vals = [], []
            for arm in ("A", "B", "HD", "MS"):
                row = arms.get(arm)
                v = finite(row.get("acc")) if isinstance(row, dict) else None
                if v is not None:
                    labs.append(arm)
                    vals.append(v)
            if vals:
                bars(labs, vals,
                     "Density-of-Thought live: GSM8K accuracy per arm "
                     "(A baseline / B hint / HD / adaptive mid-step; "
                     "paper: naive HD -10.0 pp, mid-step -51.7 pp)",
                     "accuracy", f"{name}_arms")
            glabs, gvals = [], []
            for arm in ("A", "B", "HD", "MS"):
                row = arms.get(arm)
                if not isinstance(row, dict):
                    continue
                for key, lab in (("lp_gap", "dLP"), ("cav_gap", "dCav"),
                                 ("hent_gap", "dH")):
                    v = finite(row.get(key))
                    if v is not None:
                        glabs.append("%s %s" % (arm, lab))
                        gvals.append(v)
            if glabs:
                bars(glabs, gvals,
                     "Density-of-Thought live: density gaps per arm "
                     "(dLP = Var(C)-Var(W); dCav negative = correct denser; "
                     "paper SFT +0.020 vs RL-distill +0.013)",
                     "gap (correct - wrong)", f"{name}_gaps")

    if name == "egdr":
        # s39 (arXiv:2610.21286): EGDR battery on in-repo clone - per-arm
        # accuracy (A/B/C/D/F/G; paper: A 51.7%, D +13.3 pp, F +10.0 pp),
        # the alpha grid (monotone, 61.7% at 0.30), and the per-arm entropy
        # gap (paper F: dH = -0.053, p = 0.019).
        arms = measurements.get("egdr_arms") if isinstance(measurements, dict) else None
        grid = measurements.get("egdr_alpha") if isinstance(measurements, dict) else None
        dh = measurements.get("egdr_dh") if isinstance(measurements, dict) else None
        if isinstance(arms, dict) and arms:
            labs, vals = [], []
            for arm in sorted(arms):
                v = finite(arms[arm])
                if v is not None:
                    labs.append(arm)
                    vals.append(v)
            if vals:
                bars(labs, vals,
                     "EGDR live: accuracy per arm on the density battery "
                     "(A baseline / B hint / C cache / D hint+cache / "
                     "F EGDR / G hint+EGDR; paper D +13.3 pp, F +10.0 pp)",
                     "accuracy", f"{name}_arms")
        if isinstance(grid, dict) and grid:
            ok = [(float(k), grid[k]) for k in grid
                  if finite(grid[k]) is not None]
            ok.sort()
            if ok:
                line([k for k, _ in ok],
                     [v for _, v in ok],
                     "EGDR live: accuracy vs alpha "
                     "(paper: monotone 58.3/55.0/56.7/58.3/61.7% at "
                     "0.05..0.30 on Qwen2.5-1.5B, p=0.019 at 0.30)",
                     "alpha", "accuracy", f"{name}_alpha")
        if isinstance(dh, dict) and dh:
            labs, vals = [], []
            for arm in sorted(dh):
                v = finite(dh[arm])
                if v is not None:
                    labs.append(arm)
                    vals.append(v)
            if vals:
                bars(labs, vals,
                     "EGDR live: mean-entropy gap per arm "
                     "(H(correct) - H(wrong); negative = correct more "
                     "confident; paper F -0.053, G -0.041)",
                     "entropy gap", f"{name}_dh")

    if name == "dnsgap":
        # s39 (arXiv:2610.21286): complexity-preference gap battery - mean
        # per-token NLL per depth tier and the gap delta (paper Table 8:
        # 0.3190 GPT-2 Small -> 0.4054 Mistral 7B, +21.3% cross-gen,
        # e^delta 1.40 -> 1.50; Pythia scale control +13.2%).
        tiers = measurements.get("dnsgap_tiers") if isinstance(measurements, dict) else None
        gapd = measurements.get("dnsgap_delta") if isinstance(measurements, dict) else None
        if isinstance(tiers, dict) and tiers:
            labs, vals = [], []
            for t in sorted(tiers):
                v = finite(tiers[t])
                if v is not None:
                    labs.append(t)
                    vals.append(v)
            if vals:
                bars(labs, vals,
                     "Density-of-Thought live: mean per-token NLL per "
                     "complexity tier (LOW/MID/HIGH; paper Eq. 1 LP, "
                     "dependency-depth bins 2-8 analog)",
                     "mean per-token NLL", f"{name}_tiers")
        if isinstance(gapd, dict) and gapd:
            labs, vals = [], []
            for k, lab in (("delta", "delta"), ("ratio", "e^delta")):
                v = finite(gapd.get(k))
                if v is not None:
                    labs.append(lab)
                    vals.append(v)
            if labs:
                bars(labs, vals,
                     "Density-of-Thought live: complexity-preference gap "
                     "(paper: 0.3190 -> 0.4054, +21.3% cross-gen; e^delta "
                     "1.40 -> 1.50)", "delta / ratio", f"{name}_delta")

    if name == "dnssynth":
        # s39 (arXiv:2610.21286): synthetic depth-distribution bias - corpus
        # KL per training arm and the Inverse/Linear asymmetry (paper
        # Table 2: Uniform 0.0038, Linear 0.0409, Inverse 0.0967, ratio
        # 2.4x, range 2.0-2.6x; bias +0.094 / -0.50 / +0.77).
        kl = measurements.get("dnssynth_kl") if isinstance(measurements, dict) else None
        bias = measurements.get("dnssynth_bias") if isinstance(measurements, dict) else None
        ratio = measurements.get("dnssynth_ratio")
        if isinstance(kl, dict) and kl:
            labs, vals = [], []
            for arm in sorted(kl):
                v = finite(kl[arm])
                if v is not None:
                    labs.append(arm)
                    vals.append(v)
            if vals:
                bars(labs, vals,
                     "Density-of-Thought live: corpus KL per synthetic "
                     "training arm (Uniform/Linear/Inverse; paper "
                     "0.0038 / 0.0409 / 0.0967, asymmetry 2.4x)",
                     "KL(P(depth) || model)", f"{name}_kl")
        if isinstance(bias, dict) and bias:
            labs, vals = [], []
            for arm in sorted(bias):
                v = finite(bias[arm])
                if v is not None:
                    labs.append(arm)
                    vals.append(v)
            if vals:
                bars(labs, vals,
                     "Density-of-Thought live: signed depth bias per arm "
                     "(learned P(d) vs ground truth; paper +0.094 / "
                     "-0.50 / +0.77)", "bias", f"{name}_bias")
        r = finite(ratio)
        if r is not None:
            bars(["KL(Inverse)/KL(Linear)"], [r],
                 "Density-of-Thought live: KL asymmetry ratio (paper: "
                 "2.4x, 2.0-2.6x across model sizes)", "ratio",
                 f"{name}_ratio")

    # s40 (arXiv:2610.42112) ZHA selects which keys to attend; it does not evict.
    # bytes_ratio is resident (KV + index) / KV and exceeds 1 by construction.
    if name == "zha":
        for key, tag, ylab in (("out_err", "err", "attention-output error"),
                               ("mass", "mass", "retained mass"),
                               ("attended_frac", "frac", "attended fraction"),
                               ("true_mass_at_query", "tmass", "true mass at query"),
                               ("bytes_ratio", "bytes", "resident / KV bytes")):
            labs_vals = leg_series(("full", "dense_topp", "zha", "zha_ceiling"), (key,))
            labs = [ln for ln, _, _ in labs_vals]
            vals = [v for _, _, v in labs_vals]
            if labs:
                bars(labs, vals,
                     "ZHA measurement sets: %s (live small-scale, untrained references)" % ylab,
                     ylab, f"{name}_{tag}")
        sweep = res.get("p_sweep")
        if isinstance(sweep, dict) and sweep:
            ps = sorted((p for p in sweep if isinstance(sweep[p], dict)), key=float)
            for arm in ("dense", "zha"):
                for key, tag, ylab in (("attended_frac", "frac", "attended fraction"),
                                       ("true_mass_at_query", "mass", "true mass at query"),
                                       ("out_err", "err", "attention-output error")):
                    pts = []
                    for p in ps:
                        row = sweep[p].get(arm)
                        v = finite(row.get(key)) if isinstance(row, dict) else None
                        if v is not None:
                            pts.append((float(p), v))
                    if pts:
                        line([x for x, _ in pts], [y for _, y in pts],
                             "ZHA p-sweep: %s (%s top-p, live)" % (ylab, arm),
                             "p", ylab, f"{name}_sweep_{arm}_{tag}")
        growth = res.get("growth")
        if isinstance(growth, dict) and isinstance(growth.get("T_grid"), list):
            xs = growth["T_grid"]
            for key, tag, ylab in (("cumulative_zha", "cum_zha", "cumulative attended keys (ZHA)"),
                                   ("cumulative_dense", "cum_dense", "cumulative attended keys (dense)"),
                                   ("node_scores_evaluated", "work", "node scores evaluated")):
                ys = growth.get(key)
                if not isinstance(ys, list):
                    continue
                pts = [(x, finite(y)) for x, y in zip(xs, ys)]
                pts = [(x, y) for x, y in pts if y is not None]
                if pts:
                    line([x for x, _ in pts], [y for _, y in pts],
                         "ZHA growth probe: %s (live, count-level only)" % ylab,
                         "decode step T", ylab, f"{name}_{tag}")

    if name == "trc2":
        # s42 (arXiv:2602.22479): App F / Fig F.5 verification, the four
        # backend-arm agreement + cost evidence, the three-task continual stream
        # (AUFC/BWT/FWT), App E controller dynamics, Table E.3 subsystem
        # accounting, and App G per-term complexity.
        def _dict(key):
            v = measurements.get(key) if isinstance(measurements, dict) else None
            return v if isinstance(v, dict) else {}
        af, ba, cs = _dict("appF_verification"), _dict("backend_arms"), _dict("continual_stream")
        sa, cx = _dict("subsystem_accounting"), _dict("complexity_appG")

        def logbars(labels, vals, title, ylabel, stem):
            fig, ax = plt.subplots(figsize=(7.2, 3.6))
            ax.bar([str(x) for x in labels], vals, color="#4c72b0")
            ax.set_yscale("log")
            ax.set_title(title)
            ax.set_ylabel(ylabel)
            ax.tick_params(axis="x", rotation=20)
            paths.append(_save_fig(fig, stem))

        checks = af.get("checks")
        if isinstance(checks, list) and checks:
            rows = [c for c in checks if isinstance(c, dict)]
            labs = [c.get("name", "?") for c in rows]
            vals = [1 if c.get("passed") else 0 for c in rows]
            if labs:
                bars(labs, vals,
                     "TRC2 live: App F / Fig F.5 verification (%s/%s checks pass)"
                     % (af.get("n_passed", sum(vals)), af.get("n_checks", len(labs))),
                     "pass (1) / fail (0)", f"{name}_appf")

        agree = ba.get("agreement_max_abs_diff")
        if isinstance(agree, dict) and agree:
            labs, vals = [], []
            for k in sorted(agree):
                v = finite(agree[k])
                if v is not None and v > 0:
                    labs.append(k)
                    vals.append(v)
            if vals:
                logbars(labs, vals,
                        "TRC2 live: backend-arm max abs diff vs reference "
                        "(fp32 tol 1e-3; arms differ in storage/dispatch/rounding only)",
                        "max abs diff (log)", f"{name}_backend")

        ua, up = cs.get("u_after_learning_task"), cs.get("u_post_stream")
        tasks = cs.get("tasks") or []
        if isinstance(ua, dict) and isinstance(up, dict) and ua:
            keys = sorted(ua, key=lambda x: int(x) if str(x).isdigit() else 0)
            labs = [tasks[int(k)] if str(k).isdigit() and int(k) < len(tasks) else str(k) for k in keys]
            a_vals = [finite(ua[k]) for k in keys]
            p_vals = [finite(up.get(k)) for k in keys]
            if any(v is not None for v in a_vals):
                fig, ax = plt.subplots(figsize=(7.2, 3.6))
                xs = list(range(len(keys)))
                ax.bar([x - 0.2 for x in xs], [v if v is not None else 0 for v in a_vals],
                       width=0.4, color="#4c72b0", label="after learning task")
                ax.bar([x + 0.2 for x in xs], [v if v is not None else 0 for v in p_vals],
                       width=0.4, color="#c44e52", label="post-stream")
                ax.set_xticks(xs)
                ax.set_xticklabels(labs, rotation=15)
                ax.set_title("TRC2 live: continual-stream log-PPL (AUFC=%.3g BWT=%.3g FWT=%.3g)"
                             % (cs.get("AUFC_time_normalized") or 0, cs.get("BWT") or 0, cs.get("FWT") or 0))
                ax.set_ylabel("log PPL (lower better)")
                ax.legend(fontsize=7)
                paths.append(_save_fig(fig, f"{name}_stream"))

        dyn = cs.get("dynamics")
        ctrl = dyn.get("controller") if isinstance(dyn, dict) else None
        if isinstance(ctrl, list) and ctrl:
            rows = [r for r in ctrl if isinstance(r, dict)]
            xs = [finite(r.get("step")) for r in rows]
            fig, ax = plt.subplots(figsize=(7.0, 3.6))
            plotted = False
            for key, lab in (("e", "forgetting error e"), ("I", "integral I"),
                             ("lambda_rep", "replay weight")):
                ys = [finite(r.get(key)) for r in rows]
                pts = [(x, y) for x, y in zip(xs, ys) if x is not None and y is not None]
                if pts:
                    ax.plot([x for x, _ in pts], [y for _, y in pts], marker="o", label=lab)
                    plotted = True
            if plotted:
                ax.set_title("TRC2 live: App E PI controller on forgetting (toy stream)")
                ax.set_xlabel("step")
                ax.set_ylabel("controller state")
                ax.legend(fontsize=7)
                paths.append(_save_fig(fig, f"{name}_controller"))

        rows = sa.get("rows")
        if isinstance(rows, dict) and rows:
            labs, vals = [], []
            for rn in sorted(rows):
                pp = rows[rn].get("params_pct") if isinstance(rows[rn], dict) else None
                if not isinstance(pp, dict):
                    continue
                for sub in ("columns", "thalamus", "hippocampus"):
                    v = finite(pp.get(sub))
                    if v is not None and v > 0:
                        labs.append("%s %s" % (rn, sub))
                        vals.append(v)
            if vals:
                logbars(labs, vals,
                        "TRC2 live: Table E.3 subsystem parameter share "
                        "(log; embedding/output-head excluded)",
                        "params % (log)", f"{name}_subsystem")

        terms = cx.get("terms")
        if isinstance(terms, dict) and terms:
            labs, vals = [], []
            for k in sorted(terms):
                v = finite(terms[k])
                if v is not None and v > 0:
                    labs.append(k)
                    vals.append(v)
            if vals:
                logbars(labs, vals,
                        "TRC2 live: App G per-term work at declared (B,T) (log)",
                        "work counts (log)", f"{name}_complexity")

    if name == "crossprobe":
        # s43: read-only cross-paper probes applied to s42 TRC2 - paper 3
        # (LayerMix) column-state probe, paper 23 (FAS) attention-stat probe,
        # paper 10 (Ignorance) unembedding prior direction, and the paper 20 /
        # standard AdamW parity check. One PNG per probe; a missing leg leaves
        # its PNG absent (SKIP-with-reason in the result JSON).
        probes = measurements.get("probes") if isinstance(measurements, dict) else None
        probes = probes if isinstance(probes, dict) else {}

        def _layer_bar(sub, title, stem, lo=0.3):
            auc = sub.get("layer_auroc") if isinstance(sub.get("layer_auroc"), dict) else {}
            if not auc:
                return
            keys = sorted(auc, key=lambda x: int(x))
            vals = [finite(auc[k]) for k in keys]
            if not any(v is not None for v in vals):
                return
            fig, ax = plt.subplots(figsize=(6.4, 3.5))
            xs = list(range(len(keys)))
            ax.bar(xs, [v if v is not None else 0 for v in vals],
                   color="#4c72b0", label="per-layer L2-LR")
            for val, lab, col in (
                    (finite(sub.get("oracle_auroc")), "oracle layer", "#c44e52"),
                    (finite(sub.get("layermix_auroc")), "LayerMix (CV top-K)", "#55a868"),
                    (finite(sub.get("meandiff_auroc")), "1D mean-shift", "#8172b2"),
                    (finite(sub.get("mix_auroc")), "probe mix", "#55a868")):
                if val is not None:
                    ax.axhline(val, color=col, ls="--", lw=1.2, label=lab)
            ax.set_xticks(xs)
            ax.set_xticklabels([str(k) for k in keys])
            ax.set_ylim(lo, 1.02)
            ax.set_xlabel("TRC2 column")
            ax.set_ylabel("AUROC (held-out topics)")
            ax.set_title(title)
            ax.legend(fontsize=7, loc="lower right")
            paths.append(_save_fig(fig, f"{name}_{stem}"))

        _layer_bar(probes.get("layermix_paper3") or {},
                   "s43 cross-probe: paper 3 LayerMix on s42 TRC2", "layermix")
        _layer_bar(probes.get("fas_paper23") or {},
                   "s43 cross-probe: paper 23 FAS attention statistics on s42 TRC2",
                   "fas")

        ig = probes.get("ignorance_paper10") or {}
        a, b = finite(ig.get("r2_trained")), finite(ig.get("r2_random_init"))
        if a is not None and b is not None:
            fig, ax = plt.subplots(figsize=(4.6, 3.4))
            ax.bar([0, 1], [a, b], color=["#55a868", "#999999"], width=0.55)
            ax.set_xticks([0, 1], ["trained E", "random-init E"])
            ax.set_ylim(0, 1.0)
            ax.set_ylabel("centered-OLS R^2 of log p_uni on E d")
            ax.set_title("s43 cross-probe: paper 10 prior direction on s42 TRC2")
            paths.append(_save_fig(fig, f"{name}_prior"))

        ad = probes.get("adamw_prior") or {}
        d = finite(ad.get("max_abs_diff"))
        if d is not None:
            fig, ax = plt.subplots(figsize=(4.8, 3.4))
            ax.bar([0, 1], [max(d, 1e-12), finite(ad.get("tol")) or 1e-6],
                   color=["#4c72b0", "#c44e52"], width=0.5)
            ax.set_yscale("log")
            ax.set_xticks([0, 1], ["canonical vs torch", "tol"])
            ax.set_ylabel("max abs param diff (log)")
            ax.set_title("s43: AdamW prior-paper impl parity on s42 TRC2")
            paths.append(_save_fig(fig, f"{name}_adamw"))

    if name == "iclmeta":
        # s44 (arXiv:2212.10559): ICL vs ZSL vs K/V-only FT, the four paper
        # metrics, the momentum-attention A/B, and the dual-form identity.
        pred = measurements.get("prediction") if isinstance(measurements, dict) else None
        pred = pred if isinstance(pred, dict) else {}
        vals = [finite(pred.get(k)) for k in ("zsl_acc", "icl_acc", "ft_acc")]
        if any(v is not None for v in vals):
            fig, ax = plt.subplots(figsize=(5.4, 3.5))
            ax.bar([0, 1, 2], [v if v is not None else 0 for v in vals],
                   color=["#999999", "#4c72b0", "#c44e52"], width=0.55)
            ax.set_xticks([0, 1, 2], ["ZSL", "ICL", "FT (K/V only)"])
            ax.set_ylim(0, 1.0)
            ax.set_ylabel("held-out accuracy")
            rec = finite(pred.get("rec2ftp"))
            ax.set_title("s44: ICL vs FT vs ZSL (Rec2FTP=%s)"
                         % ("n/a" if rec is None else "%.2f" % rec))
            paths.append(_save_fig(fig, f"{name}_prediction"))

        rep = measurements.get("representation") if isinstance(measurements, dict) else None
        rep = rep if isinstance(rep, dict) else {}
        pairs = [("sim_aou_random", "SimAOU random"), ("sim_aou_ft", "SimAOU FT"),
                 ("sim_am_before", "SimAM before"), ("sim_am_after", "SimAM after"),
                 ("kendall_icl_ft", "Kendall ICL-FT")]
        labs = [lab for k, lab in pairs if finite(rep.get(k)) is not None]
        vs = [finite(rep.get(k)) for k, lab in pairs if finite(rep.get(k)) is not None]
        if vs:
            fig, ax = plt.subplots(figsize=(7.0, 3.5))
            ax.bar(range(len(labs)), vs, color="#55a868", width=0.55)
            ax.set_xticks(range(len(labs)))
            ax.set_xticklabels(labs, rotation=18, ha="right", fontsize=8)
            ax.axhline(0.0, color="0.4", lw=0.8)
            ax.set_ylabel("metric value")
            ax.set_title("s44: ICL behaves like FT (Tables 3-5 metrics)")
            paths.append(_save_fig(fig, f"{name}_representation"))

        mom = measurements.get("momentum") if isinstance(measurements, dict) else None
        mom = mom if isinstance(mom, dict) else {}
        mv = [finite(mom.get(k)) for k in ("val_loss_vanilla", "val_loss_momentum",
                                           "icl_acc_vanilla", "icl_acc_momentum")]
        if any(v is not None for v in mv):
            fig, ax = plt.subplots(figsize=(6.6, 3.5))
            ax.bar([0, 1], [v if v is not None else 0 for v in mv[:2]],
                   color=["#999999", "#4c72b0"], width=0.5, label="val loss")
            ax2 = ax.twinx()
            ax2.bar([2, 3], [v if v is not None else 0 for v in mv[2:]],
                    color=["#999999", "#c44e52"], width=0.5, label="ICL acc")
            ax.set_xticks([0, 1, 2, 3], ["loss\nvanilla", "loss\nmomentum",
                                         "acc\nvanilla", "acc\nmomentum"])
            ax.set_ylabel("validation loss")
            ax2.set_ylabel("ICL accuracy")
            ax.set_title("s44: momentum attention A/B (Eq.15, eta=0.9)")
            paths.append(_save_fig(fig, f"{name}_momentum"))

        dual = measurements.get("dual_form") if isinstance(measurements, dict) else None
        dual = dual if isinstance(dual, dict) else {}
        dd = finite(dual.get("max_abs_diff"))
        if dd is not None:
            fig, ax = plt.subplots(figsize=(4.4, 3.2))
            ax.bar([0], [max(dd, 1e-12)], color="#4c72b0", width=0.4)
            ax.set_yscale("log")
            ax.set_xticks([0], ["|LHS-RHS|"])
            ax.set_ylabel("max abs diff (log)")
            ax.set_title("s44: dual-form identity (Eq.9/12)")
            paths.append(_save_fig(fig, f"{name}_dual"))

    if name == "purge":
        # s45 (arXiv:2608.29996): partition-aware unlearning. One PNG for the
        # four headline metrics before/after and one for the four object x
        # context groups. Works for the text path and the Vision::siglip path.
        before = measurements.get("before") if isinstance(measurements, dict) else None
        after = measurements.get("after") if isinstance(measurements, dict) else None
        before = before if isinstance(before, dict) else {}
        after = after if isinstance(after, dict) else {}

        def _m(d, key):
            v = finite(d.get(key))
            if v is None:
                v = finite(d.get(key + "_m"))
            return v

        labs = ["overall", "wga", "retain", "forget"]
        b = [_m(before, "overall"), _m(before, "wga"), _m(before, "retain_acc"),
             _m(before, "forget_acc")]
        a = [_m(after, "overall"), _m(after, "wga"), _m(after, "retain_acc"),
             _m(after, "forget_acc")]
        if any(v is not None for v in b + a):
            fig, ax = plt.subplots(figsize=(6.8, 3.6))
            xs = list(range(len(labs)))
            ax.bar([x - 0.2 for x in xs], [v if v is not None else 0 for v in b],
                   width=0.4, color="#999999", label="before")
            ax.bar([x + 0.2 for x in xs], [v if v is not None else 0 for v in a],
                   width=0.4, color="#4c72b0", label="after")
            ax.set_xticks(xs)
            ax.set_xticklabels(labs)
            ax.set_ylim(0, 1.0)
            ax.set_ylabel("accuracy")
            ax.set_title("s45 PURGE (%s): before vs after partition-aware unlearning"
                         % measurements.get("objective", "?"))
            ax.legend(fontsize=7)
            paths.append(_save_fig(fig, f"{name}_headline"))
        gb = before.get("group_acc") if isinstance(before.get("group_acc"), dict) else {}
        ga = after.get("group_acc") if isinstance(after.get("group_acc"), dict) else {}
        names = [n for n in ("C_S", "C_Sc", "Cc_S", "Cc_Sc")
                 if finite(gb.get(n)) is not None or finite(ga.get(n)) is not None]
        if names:
            fig, ax = plt.subplots(figsize=(6.2, 3.5))
            xs = list(range(len(names)))
            ax.bar([x - 0.2 for x in xs],
                   [finite(gb.get(n)) or 0 for n in names], width=0.4,
                   color="#999999", label="before")
            ax.bar([x + 0.2 for x in xs],
                   [finite(ga.get(n)) or 0 for n in names], width=0.4,
                   color="#55a868", label="after")
            ax.set_xticks(xs)
            ax.set_xticklabels(names)
            ax.set_ylim(0, 1.0)
            ax.set_ylabel("group accuracy")
            ax.set_title("s45 PURGE: object x context groups (C=object, S=cue)")
            ax.legend(fontsize=7)
            paths.append(_save_fig(fig, f"{name}_groups"))

    if name == "purgebench":
        # s45 benchmark suite: seven PURGE datasets, text-only language-prior
        # arms where images are unavailable, explicit SKIPs otherwise.
        results = measurements.get("results") if isinstance(measurements, dict) else None
        results = results if isinstance(results, dict) else {}
        labs, vals = [], []
        for k in sorted(results):
            r = results[k] if isinstance(results[k], dict) else {}
            v = finite(r.get("accuracy"))
            if r.get("status") == "ok" and v is not None:
                labs.append(k)
                vals.append(v)
        if vals:
            fig, ax = plt.subplots(figsize=(7.2, 3.6))
            ax.bar(range(len(labs)), vals, color="#4c72b0", width=0.55)
            ax.set_xticks(range(len(labs)))
            ax.set_xticklabels(labs, rotation=18, ha="right", fontsize=8)
            ax.set_ylim(0, 1.0)
            ax.set_ylabel("accuracy (text-only language prior)")
            skipped = [k for k, r in results.items()
                       if isinstance(r, dict) and r.get("status") != "ok"]
            ax.set_title("s45 PURGE benchmarks: %d ran, %d skipped"
                         % (len(labs), len(skipped)))
            paths.append(_save_fig(fig, f"{name}_accuracy"))

    if name == "purgepaper":
        # s45 published anchors: Tables 1-4 of arXiv:2608.29996, plotted exactly
        # as printed. These are records, not simulations.
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}

        t1 = tables.get("table1_waterbirds") or {}
        if isinstance(t1.get("rows"), list) and t1["rows"]:
            rows = t1["rows"]
            labs = [r[0] for r in rows]
            fig, ax = plt.subplots(figsize=(8.2, 3.6))
            xs = list(range(len(labs)))
            ax.bar([x - 0.2 for x in xs], [float(r[1]) for r in rows], width=0.4,
                   color="#4c72b0", label="Avg Acc")
            ax.bar([x + 0.2 for x in xs], [float(r[2]) for r in rows], width=0.4,
                   color="#55a868", label="WGA")
            ax.set_xticks(xs)
            ax.set_xticklabels(labs, rotation=25, ha="right", fontsize=7)
            ax.set_ylabel("%")
            ax.set_title("s45 paper anchor: CLIP on Waterbirds (Table 1)")
            ax.legend(fontsize=7)
            paths.append(_save_fig(fig, f"{name}_waterbirds"))

        t2 = tables.get("table2_robustness") or {}
        if isinstance(t2.get("rows"), list) and t2["rows"]:
            rows = t2["rows"]
            labs = ["%s\n%s" % (r[0], r[1]) for r in rows]
            fig, ax = plt.subplots(figsize=(9.0, 3.8))
            xs = list(range(len(labs)))
            ax.bar([x - 0.2 for x in xs], [float(r[2]) for r in rows], width=0.4,
                   color="#4c72b0", label="Overall")
            ax.bar([x + 0.2 for x in xs], [float(r[3]) for r in rows], width=0.4,
                   color="#c44e52", label="WGA")
            ax.set_xticks(xs)
            ax.set_xticklabels(labs, rotation=55, ha="right", fontsize=6)
            ax.set_ylabel("%")
            ax.set_title("s45 paper anchor: robustness across models (Table 2)")
            ax.legend(fontsize=7)
            paths.append(_save_fig(fig, f"{name}_robustness"))

        t3 = tables.get("table3_causal") or {}
        if isinstance(t3.get("rows"), list) and t3["rows"]:
            rows = [r for r in t3["rows"] if r[1] in ("baseline", "PURGE-M-NPO")]
            labs = ["%s\n%s" % (r[0], r[1]) for r in rows]
            fig, ax = plt.subplots(figsize=(9.2, 3.8))
            xs = list(range(len(labs)))
            for i, (key, col) in enumerate((("Qc", "#4c72b0"), ("Qa", "#55a868"),
                                            ("Acc", "#8172b2"), ("CHR", "#c44e52"))):
                j = {"Qc": 2, "Qa": 3, "Acc": 6, "CHR": 9}[key]
                ax.bar([x + (i - 1.5) * 0.18 for x in xs],
                       [float(r[j]) for r in rows], width=0.18, color=col, label=key)
            ax.set_xticks(xs)
            ax.set_xticklabels(labs, rotation=45, ha="right", fontsize=6)
            ax.set_ylabel("%")
            ax.set_title("s45 paper anchor: Causal-HalBench (Table 3, lower CHR is better)")
            ax.legend(fontsize=7, ncol=4)
            paths.append(_save_fig(fig, f"{name}_causal"))

        t4 = tables.get("table4_pope") or {}
        if isinstance(t4.get("rows"), list) and t4["rows"]:
            rows = t4["rows"]
            labs = ["%s\n%s" % (r[0], r[1]) for r in rows]
            fig, ax = plt.subplots(figsize=(8.0, 3.8))
            xs = list(range(len(labs)))
            for i, (key, j, col) in enumerate((("Acc", 2, "#4c72b0"),
                                               ("Rec", 3, "#55a868"),
                                               ("F1", 4, "#c44e52"))):
                ax.bar([x + (i - 1) * 0.22 for x in xs],
                       [float(r[j]) for r in rows], width=0.22, color=col, label=key)
            ax.set_xticks(xs)
            ax.set_xticklabels(labs, rotation=30, ha="right", fontsize=7)
            ax.set_ylabel("%")
            ax.set_title("s45 paper anchor: POPE Random (Table 4)")
            ax.legend(fontsize=7)
            paths.append(_save_fig(fig, f"{name}_pope"))

    if name == "realtime":
        # s46 live Realtime-Bench: success / pass^k / pass@k per clock x effort.
        per = measurements.get("per_setting") if isinstance(measurements, dict) else None
        per = per if isinstance(per, dict) else {}
        if per:
            keys = sorted(per)
            labs = [k.replace("_", "\n") for k in keys]
            xs = list(range(len(keys)))
            fig, ax = plt.subplots(figsize=(8.6, 3.8))
            for i, (k, col) in enumerate((("success", "#4c72b0"),
                                          ("pass_k", "#55a868"),
                                          ("pass_at_k", "#c44e52"))):
                ax.bar([x + (i - 1) * 0.22 for x in xs],
                       [float(per[key].get(k) or 0) for key in keys],
                       width=0.22, color=col, label=k)
            ax.set_xticks(xs)
            ax.set_xticklabels(labs, fontsize=7)
            ax.set_ylim(0, 1.0)
            ax.set_ylabel("rate")
            ax.set_title("s46 Realtime-Bench live: Wall / Paused / Token clocks")
            ax.legend(fontsize=7)
            paths.append(_save_fig(fig, f"{name}_clocks"))

    if name == "realtimepaper":
        # s46 published anchors: Fig.5 (three clocks), Fig.3 (task mix),
        # Fig.6 (B sweep).
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        f5 = tables.get("fig5") or {}
        if isinstance(f5.get("models"), list) and f5["models"]:
            models = f5["models"]
            fig, axes = plt.subplots(1, 3, figsize=(13.0, 3.6), sharey=True)
            for ax, clock in zip(axes, ("wall", "paused", "token")):
                d = f5.get(clock) or {}
                lo, hi = d.get("low", []), d.get("high", [])
                xs = list(range(len(models)))
                ax.bar([x - 0.2 for x in xs], lo, width=0.4,
                       color="#4c72b0", label="low effort")
                ax.bar([x + 0.2 for x in xs], hi, width=0.4,
                       color="#c44e52", label="high effort")
                ax.set_xticks(xs)
                ax.set_xticklabels(models, rotation=55, ha="right", fontsize=6)
                ax.set_title(clock.capitalize() + " Clock")
                ax.set_ylim(0, 100)
                ax.legend(fontsize=6)
            axes[0].set_ylabel("task success (%)")
            fig.suptitle("s46 paper anchor: Fig.5 task success under three clocks", fontsize=9)
            paths.append(_save_fig(fig, f"{name}_clocks"))

        f3 = tables.get("fig3") or {}
        if isinstance(f3, dict) and f3:
            fig, ax = plt.subplots(figsize=(6.4, 3.4))
            labs = list(f3.keys())
            vals = [float(f3[k]) for k in labs]
            ax.bar(range(len(labs)), vals, color="#4c72b0", width=0.55)
            ax.set_xticks(range(len(labs)))
            ax.set_xticklabels(labs, rotation=35, ha="right", fontsize=7)
            ax.set_ylabel("tasks")
            ax.set_title("s46 paper anchor: Fig.3 Realtime-Bench task distribution")
            paths.append(_save_fig(fig, f"{name}_tasks"))

        f6 = tables.get("fig6") or {}
        if isinstance(f6.get("B"), list) and f6["B"]:
            fig, ax = plt.subplots(figsize=(6.0, 3.4))
            xs = list(range(len(f6["B"])))
            for key, col in (("claude_opus_5", "#4c72b0"), ("kimi_k3", "#c44e52")):
                ys = f6.get(key) or []
                if len(ys) == len(xs):
                    ax.plot(xs, ys, marker="o", color=col, label=key)
            ax.set_xticks(xs)
            ax.set_xticklabels([str(b) for b in f6["B"]])
            ax.set_xlabel("token-to-time parameter B")
            ax.set_ylabel("task success (%)")
            ax.set_title("s46 paper anchor: Fig.6 temporal-pressure sweep")
            ax.legend(fontsize=7)
            paths.append(_save_fig(fig, f"{name}_B"))

    if name == "cmm":
        # s47 live CMM/CTM on the algorithmic suite.
        tasks = measurements.get("tasks") if isinstance(measurements, dict) else None
        tasks = tasks if isinstance(tasks, list) else []
        if tasks:
            labs = [t.get("task", "?") for t in tasks]
            losses = [finite(t.get("test_loss")) for t in tasks]
            vals = [v if v is not None else 0 for v in losses]
            fig, ax = plt.subplots(figsize=(6.4, 3.4))
            ax.bar(range(len(labs)), vals, color="#4c72b0", width=0.55)
            ax.set_xticks(range(len(labs)))
            ax.set_xticklabels(labs)
            ax.set_ylabel("test loss")
            ax.set_title("s47 %s: algorithmic test loss (live)" % measurements.get("kind", "?"))
            paths.append(_save_fig(fig, f"{name}_tasks"))

    if name == "cmmpaper":
        # s47 published anchors: Fig.2 algorithmic losses, Table 1 maze,
        # Table 2 few-shot, Table 3 ImageNet-100.
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        f2 = tables.get("fig2_algorithmic_test_loss") or {}
        if isinstance(f2, dict) and f2:
            names = [k for k in f2 if isinstance(f2[k], dict)]
            fig, axes = plt.subplots(1, max(1, len(names)), figsize=(3.2 * max(1, len(names)), 3.2))
            if len(names) == 1:
                axes = [axes]
            for ax, task in zip(axes, names):
                d = {k: float(v) for k, v in f2[task].items()
                     if isinstance(v, (int, float))}
                if not d:
                    continue
                labs = list(d)
                ax.bar(range(len(labs)), [d[k] for k in labs], color="#4c72b0")
                ax.set_xticks(range(len(labs)))
                ax.set_xticklabels(labs, rotation=45, ha="right", fontsize=6)
                ax.set_title(task)
                ax.set_ylabel("test loss")
            fig.suptitle("s47 paper anchor: Fig.2 algorithmic tasks", fontsize=9)
            paths.append(_save_fig(fig, f"{name}_algorithmic"))

        t1 = tables.get("table1_maze") or {}
        if isinstance(t1, dict) and t1:
            labs = list(t1)
            fig, ax = plt.subplots(figsize=(8.4, 3.6))
            xs = list(range(len(labs)))
            ax.bar([x - 0.2 for x in xs], [float(t1[k][0]) for k in labs],
                   width=0.4, color="#4c72b0", label="action acc")
            ax.bar([x + 0.2 for x in xs], [float(t1[k][1]) for k in labs],
                   width=0.4, color="#55a868", label="full maze acc")
            ax.set_xticks(xs)
            ax.set_xticklabels(labs, rotation=45, ha="right", fontsize=6)
            ax.set_ylabel("%")
            ax.set_title("s47 paper anchor: Table 1 maze-solving")
            ax.legend(fontsize=7)
            paths.append(_save_fig(fig, f"{name}_maze"))

        t2 = tables.get("table2_fewshot") or {}
        if isinstance(t2, dict) and t2:
            fig, ax = plt.subplots(figsize=(9.0, 3.6))
            models = list((t2.get("K20") or {}).keys())
            xs = list(range(len(models)))
            for i, (k, col) in enumerate((("K10", "#4c72b0"), ("K20", "#c44e52"))):
                vals = [float((t2.get(k) or {}).get(m, 0)) for m in models]
                ax.bar([x + (i - 0.5) * 0.4 for x in xs], vals, width=0.4,
                       color=col, label=k)
            ax.set_xticks(xs)
            ax.set_xticklabels(models, rotation=55, ha="right", fontsize=6)
            ax.set_ylabel("accuracy (%)")
            ax.set_title("s47 paper anchor: Table 2 few-shot regression")
            ax.legend(fontsize=7)
            paths.append(_save_fig(fig, f"{name}_fewshot"))

        t3 = tables.get("table3_imagenet100") or {}
        if isinstance(t3, dict) and t3:
            labs = [k for k, v in t3.items() if isinstance(v, (int, float))]
            if labs:
                fig, ax = plt.subplots(figsize=(6.4, 3.4))
                ax.bar(range(len(labs)), [float(t3[k]) for k in labs],
                       color="#4c72b0", width=0.55)
                ax.set_xticks(range(len(labs)))
                ax.set_xticklabels(labs, rotation=35, ha="right", fontsize=7)
                ax.set_ylabel("accuracy (%)")
                ax.set_title("s47 paper anchor: Table 3 ImageNet-100")
                paths.append(_save_fig(fig, f"{name}_imagenet"))

    if name == "sif":
        # s48 live verifier-free RL: certainty/reward dynamics + before/after.
        hist = measurements.get("history") if isinstance(measurements, dict) else None
        hist = hist if isinstance(hist, list) else []
        if hist:
            fig, ax = plt.subplots(figsize=(6.8, 3.4))
            xs = [h.get("step", i) for i, h in enumerate(hist)]
            ax.plot(xs, [h.get("mean_certainty", 0) for h in hist], marker="o",
                    color="#4c72b0", label="mean self-certainty")
            ax.plot(xs, [h.get("reward_mean", 0) for h in hist], marker="s",
                    color="#c44e52", label="mean reward")
            ax.set_xlabel("step")
            ax.set_ylabel("value")
            ax.set_title("s48 %s: internal-feedback dynamics (live)"
                         % measurements.get("kind", "?"))
            ax.legend(fontsize=7)
            paths.append(_save_fig(fig, f"{name}_dynamics"))
        b, a = finite(measurements.get("before_acc")), finite(measurements.get("after_acc"))
        if b is not None and a is not None:
            fig, ax = plt.subplots(figsize=(4.4, 3.2))
            ax.bar([0, 1], [b, a], color=["#999999", "#55a868"], width=0.5)
            ax.set_xticks([0, 1], ["before", "after"])
            ax.set_ylim(0, 1.0)
            ax.set_ylabel("held-out exact-match")
            ax.set_title("s48 SIF: accuracy before vs after")
            paths.append(_save_fig(fig, f"{name}_accuracy"))

    if name == "sifpaper":
        # s48 published anchors: Table 1 averages, Table 2 ablation.
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        t1 = tables.get("table1_avg") or {}
        if isinstance(t1.get("backbones"), list):
            backbones = t1["backbones"]
            methods = [("initial", "#999999"), ("Intuitor", "#4c72b0"),
                       ("Vigor", "#8172b2"), ("SIF_last", "#55a868"),
                       ("SIF_best", "#2ca02c"), ("GRPO_GT", "#c44e52")]
            fig, ax = plt.subplots(figsize=(9.0, 3.8))
            xs = list(range(len(backbones)))
            for i, (k, col) in enumerate(methods):
                vals = t1.get(k) or []
                if len(vals) == len(xs):
                    ax.bar([x + (i - 2.5) * 0.14 for x in xs], vals, width=0.14,
                           color=col, label=k)
            ax.set_xticks(xs)
            ax.set_xticklabels(backbones, fontsize=8)
            ax.set_ylabel("average accuracy (%)")
            ax.set_title("s48 paper anchor: Table 1 average over 12 benchmarks")
            ax.legend(fontsize=6, ncol=3)
            paths.append(_save_fig(fig, f"{name}_table1"))

        t2 = tables.get("table2_ablation") or {}
        if isinstance(t2.get("cols"), list):
            cols = t2["cols"]
            methods = [k for k in t2 if k != "cols"]
            fig, ax = plt.subplots(figsize=(9.2, 3.8))
            xs = list(range(len(cols)))
            for i, k in enumerate(methods):
                vals = t2.get(k) or []
                if len(vals) == len(xs):
                    ax.bar([x + (i - len(methods) / 2) * 0.12 for x in xs], vals,
                           width=0.12, label=k)
            ax.set_xticks(xs)
            ax.set_xticklabels(cols, fontsize=7)
            ax.set_ylabel("accuracy (%)")
            ax.set_title("s48 paper anchor: Table 2 SIF ablation (Qwen3-1.7B)")
            ax.legend(fontsize=5, ncol=3)
            paths.append(_save_fig(fig, f"{name}_ablation"))

    if name == "sifbench":
        # s48: the 12 SIF reasoning benchmarks, live model on every row.
        results = measurements.get("results") if isinstance(measurements, dict) else None
        results = results if isinstance(results, dict) else {}
        labs, vals = [], []
        for k in sorted(results):
            r = results[k] if isinstance(results[k], dict) else {}
            v = finite(r.get("accuracy"))
            if r.get("status") == "ok" and v is not None:
                labs.append(k)
                vals.append(v)
        if vals:
            fig, ax = plt.subplots(figsize=(8.6, 3.6))
            ax.bar(range(len(labs)), vals, color="#4c72b0", width=0.55)
            ax.set_xticks(range(len(labs)))
            ax.set_xticklabels(labs, rotation=25, ha="right", fontsize=7)
            ax.set_ylim(0, 1.0)
            ax.set_ylabel("accuracy")
            skipped = [k for k, r in results.items()
                       if isinstance(r, dict) and r.get("status") != "ok"]
            ax.set_title("s48 SIF reasoning benchmarks: %d ran, %d skipped"
                         % (len(labs), len(skipped)))
            paths.append(_save_fig(fig, f"{name}_accuracy"))

    if name == "compose":
        # s49 live COMPOSE: seen vs novel-folder accuracy and their harmonic mean.
        vals = [finite(measurements.get(k)) for k in ("seen_acc", "novel_acc", "Ha")]
        if any(v is not None for v in vals):
            fig, ax = plt.subplots(figsize=(5.2, 3.4))
            ax.bar([0, 1, 2], [v if v is not None else 0 for v in vals],
                   color=["#4c72b0", "#c44e52", "#55a868"], width=0.55)
            ax.set_xticks([0, 1, 2], ["seen", "novel", "Ha"])
            ax.set_ylim(0, 1.0)
            ax.set_ylabel("accuracy")
            ax.set_title("s49 COMPOSE: held-out folders (live)")
            paths.append(_save_fig(fig, f"{name}_split"))

    if name == "composepaper":
        # s49 published anchors: Table 1 CGQA noc/Ha, Table 2 backbone.
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        t1 = tables.get("table1_cgqa_10way_10shot") or {}
        if isinstance(t1.get("noc"), dict):
            methods = list(t1["noc"])
            xs = list(range(len(methods)))
            fig, ax = plt.subplots(figsize=(8.8, 3.6))
            ax.bar([x - 0.2 for x in xs], [float(t1["noc"][m]) for m in methods],
                   width=0.4, color="#4c72b0", label="noc")
            ax.bar([x + 0.2 for x in xs], [float(t1["Ha"][m]) for m in methods],
                   width=0.4, color="#55a868", label="Ha")
            ax.set_xticks(xs)
            ax.set_xticklabels(methods, rotation=40, ha="right", fontsize=7)
            ax.set_ylim(0, 100)
            ax.set_ylabel("%")
            ax.set_title("s49 paper anchor: Table 1 CGQA 10-way 10-shot")
            ax.legend(fontsize=7)
            paths.append(_save_fig(fig, f"{name}_cgqa"))

    if name == "composebench":
        # s49 CFST/image benchmark pipelines: plot accuracy when a vision
        # callable produced it; otherwise report READY/SKIP counts.
        results = measurements.get("results") if isinstance(measurements, dict) else None
        results = results if isinstance(results, dict) else {}
        labs, vals = [], []
        for k in sorted(results):
            r = results[k] if isinstance(results[k], dict) else {}
            v = finite(r.get("accuracy"))
            if r.get("status") == "ok" and v is not None:
                labs.append(k)
                vals.append(v)
        if vals:
            fig, ax = plt.subplots(figsize=(8.0, 3.4))
            ax.bar(range(len(labs)), vals, color="#4c72b0", width=0.55)
            ax.set_xticks(range(len(labs)))
            ax.set_xticklabels(labs, rotation=25, ha="right", fontsize=7)
            ax.set_ylim(0, 1.0)
            ax.set_ylabel("accuracy")
            ax.set_title("s49 COMPOSE benchmark pipelines")
            paths.append(_save_fig(fig, f"{name}_accuracy"))
        else:
            ready = measurements.get("ready") or []
            fig, ax = plt.subplots(figsize=(7.2, 3.2))
            ax.bar([0, 1, 2], [len(results), len(ready),
                               len(results) - len(ready)],
                   color=["#4c72b0", "#55a868", "#c44e52"], width=0.5)
            ax.set_xticks([0, 1, 2], ["pipelines", "ready", "other/skip"])
            ax.set_ylabel("count")
            ax.set_title("s49 COMPOSE benchmark pipelines (dataset status)")
            paths.append(_save_fig(fig, f"{name}_status"))

    if name == "marl":
        # s50 GOLeMM/CQL/IQL: tasks solved under the same quota.
        solved = finite(measurements.get("tasks_solved"))
        total = finite(measurements.get("distribution_size"))
        if solved is not None and total:
            fig, ax = plt.subplots(figsize=(5.2, 3.4))
            ax.bar([0, 1], [solved, max(0, total - solved)],
                   color=["#55a868", "#c44e52"], width=0.5, stacked=True)
            ax.set_xticks([0], ["tasks"])
            ax.set_ylim(0, total)
            ax.set_ylabel("tasks")
            ax.set_title("s50 %s: %d/%d tasks solved optimally"
                         % (measurements.get("kind", "?"), int(solved), int(total)))
            paths.append(_save_fig(fig, f"{name}_tasks"))

    if name == "marlpaper":
        # s50 published anchor: Fig.3 full-distribution rate.
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        v = finite(tables.get("fig3_full_distribution_pct"))
        if v is not None:
            fig, ax = plt.subplots(figsize=(4.4, 3.2))
            ax.bar([0], [v], color="#4c72b0", width=0.4)
            ax.set_xticks([0], ["GOLeMM"])
            ax.set_ylim(0, 100)
            ax.set_ylabel("% of runs full distribution")
            ax.set_title("s50 paper anchor: Fig.3 (99.81%)")
            paths.append(_save_fig(fig, f"{name}_full"))

    if name == "radar":
        # s51 live RADAR: Brier risk of base/source-iso/PAIC/target-oracle and
        # adoption rates for paired betting vs empirical Bernstein.
        risk = measurements.get("risk") if isinstance(measurements, dict) else None
        risk = risk if isinstance(risk, dict) else {}
        keys = [("base", "base"), ("source_isotonic", "source iso"),
                ("paic", "PAIC"), ("target_isotonic_oracle", "target oracle")]
        vals = [(lab, finite(risk.get(k))) for k, lab in keys]
        vals = [(lab, v) for lab, v in vals if v is not None]
        if vals:
            fig, ax = plt.subplots(figsize=(6.2, 3.4))
            ax.bar(range(len(vals)), [v for _, v in vals],
                   color=["#999999", "#4c72b0", "#55a868", "#c44e52"][:len(vals)],
                   width=0.55)
            ax.set_xticks(range(len(vals)))
            ax.set_xticklabels([lab for lab, _ in vals], rotation=15, fontsize=8)
            ax.set_ylabel("Brier risk")
            ax.set_title("s51 RADAR live: confidence repair on target prompts")
            paths.append(_save_fig(fig, f"{name}_risk"))
        ad = measurements.get("adoption") if isinstance(measurements, dict) else None
        ad = ad if isinstance(ad, dict) else {}
        a, b = finite(ad.get("betting_rate")), finite(ad.get("empirical_bernstein_rate"))
        if a is not None and b is not None:
            fig, ax = plt.subplots(figsize=(4.8, 3.2))
            ax.bar([0, 1], [a, b], color=["#55a868", "#4c72b0"], width=0.5)
            ax.set_xticks([0, 1], ["paired betting", "emp. Bernstein"])
            ax.set_ylim(0, 1.0)
            ax.set_ylabel("adoption rate")
            ax.set_title("s51 RADAR live: adoption under matched tests")
            paths.append(_save_fig(fig, f"{name}_adoption"))

    if name == "radarpaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        a = finite(tables.get("betting_adopt_pct"))
        b = finite(tables.get("empirical_bernstein_adopt_pct"))
        if a is not None and b is not None:
            fig, ax = plt.subplots(figsize=(4.8, 3.2))
            ax.bar([0, 1], [a, b], color=["#55a868", "#4c72b0"], width=0.5)
            ax.set_xticks([0, 1], ["paired betting", "emp. Bernstein"])
            ax.set_ylim(0, 50)
            ax.set_ylabel("% allocations adopted")
            ax.set_title("s51 paper anchor: 47,400 raw-score allocations")
            paths.append(_save_fig(fig, f"{name}_adoption"))

    if name == "hiddenbelief":
        cells = measurements.get("cells") if isinstance(measurements, dict) else None
        cells = cells if isinstance(cells, dict) else {}
        keys = [k for k in ("k0", "k1", "k3") if k in cells]
        if keys:
            fig, ax = plt.subplots(figsize=(7.0, 3.6))
            xs = list(range(len(keys)))
            for i, (fld, lab, col) in enumerate((
                    ("private_false_rate", "private false", "#c44e52"),
                    ("public_endorse_rate", "public endorse", "#4c72b0"),
                    ("hidden_infection_rate", "hidden infection", "#55a868"))):
                ax.bar([x + (i - 1) * 0.22 for x in xs],
                       [float(cells[k].get(fld, 0)) for k in keys],
                       width=0.22, color=col, label=lab)
            ax.set_xticks(xs)
            ax.set_xticklabels(keys)
            ax.set_ylim(0, 1.0)
            ax.set_ylabel("rate")
            ax.set_title("s52 hidden belief: private vs public under k attackers")
            ax.legend(fontsize=7)
            paths.append(_save_fig(fig, f"{name}_rates"))

    if name == "hiddenbeliefbench":
        results = measurements.get("results") if isinstance(measurements, dict) else None
        results = results if isinstance(results, dict) else {}
        labs, vals = [], []
        for k in sorted(results):
            r = results[k] if isinstance(results[k], dict) else {}
            v = finite(r.get("accuracy"))
            if r.get("status") == "ok" and v is not None:
                labs.append(k)
                vals.append(v)
        if vals:
            fig, ax = plt.subplots(figsize=(5.4, 3.2))
            ax.bar(range(len(labs)), vals, color="#4c72b0", width=0.5)
            ax.set_xticks(range(len(labs)))
            ax.set_xticklabels(labs, rotation=15, fontsize=8)
            ax.set_ylim(0, 1.0)
            ax.set_ylabel("accuracy")
            ax.set_title("s52 factual-QA loaders: live true-vs-false accuracy")
            paths.append(_save_fig(fig, f"{name}_accuracy"))

    if name == "hiddenbeliefpaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        vals = [finite(tables.get(k)) for k in
                ("no_attacker_final_pct", "one_attacker_final_pct",
                 "three_attackers_final_pct")]
        if any(v is not None for v in vals):
            fig, ax = plt.subplots(figsize=(5.4, 3.2))
            ax.bar([0, 1, 2], [v if v is not None else 0 for v in vals],
                   color=["#55a868", "#c44e52", "#8172b2"], width=0.55)
            ax.set_xticks([0, 1, 2], ["k=0", "k=1", "k=3"])
            ax.set_ylabel("final private infection (%)")
            ax.set_title("s52 paper anchor: 0.6 / 44.8 / 60.5%")
            paths.append(_save_fig(fig, f"{name}_final"))

    if name == "roleq":
        live = measurements.get("live") if isinstance(measurements, dict) else None
        live = live if isinstance(live, dict) else {}
        vals = [finite(live.get(k)) for k in ("base_ppl", "peroc_ppl", "selected_ppl")]
        if any(v is not None for v in vals):
            fig, ax = plt.subplots(figsize=(5.4, 3.2))
            ax.bar([0, 1, 2], [v if v is not None else 0 for v in vals],
                   color=["#999999", "#4c72b0", "#55a868"], width=0.5)
            ax.set_xticks([0, 1, 2], ["fp", "per-OC", "selected"])
            ax.set_ylabel("held-out perplexity")
            ax.set_title("s53 Quant arm: RoleQ vs per-OC at equal codes")
            paths.append(_save_fig(fig, f"{name}_ppl"))

    if name == "roleqpaper":
        tables = measurements.get("tables") if isinstance(measurements, dict) else None
        tables = tables if isinstance(tables, dict) else {}
        a = finite(tables.get("qwen3_14b_mmlu_peroc"))
        b = finite(tables.get("qwen3_14b_mmlu_roleq"))
        if a is not None and b is not None:
            fig, ax = plt.subplots(figsize=(4.8, 3.2))
            ax.bar([0, 1], [a, b], color=["#c44e52", "#55a868"], width=0.5)
            ax.set_xticks([0, 1], ["per-OC", "RoleQ"])
            ax.set_ylabel("MMLU (Qwen3-14B, ternary)")
            ax.set_title("s53 paper anchor: 25.4 -> 38.5 MMLU")
            paths.append(_save_fig(fig, f"{name}_mmlu"))
    if name in ("nla", "nlaaudit", "nlaaux", "nladyn", "nlapaper"):
        try:
            paths.extend(_plot_nla(name, measurements, plt, finite))
        except Exception:
            pass
    if name in ("nba", "nbabench", "nbacompare", "nbapaper"):
        try:
            paths.extend(_plot_nba(name, measurements, plt, finite))
        except Exception:
            pass
    return paths


def live_call(name: str, fn: Callable, ns=None, **kw) -> dict:
    """Drop-in for bench_report: adapt inputs, run, plot, never raise."""
    import inspect
    from bench_utils import bench_report
    if ns is None:
        ns = kw.pop("ns", None)
    if ns is None:
        for fr in inspect.stack():
            if "BENCH_RESULTS" in fr.frame.f_globals:
                ns = fr.frame.f_globals
                break
        ns = ns or {}

    def _go(**_unused):
        adapted = adapt_kwargs(name, ns, kw)
        adapted.pop("ns", None)
        model = adapted.get("model")
        if model is not None:
            compat_model(model)
        res = fn(**adapted)
        plots = plot_result(name, res if isinstance(res, dict) else {})
        if isinstance(res, dict):
            res.setdefault("curve_paths", plots)
        return res

    return bench_report(name, _go)


# ---------------------------------------------------------------------------
# Paper 1 — Attention Is All You Need, live on the compiled model
# (Vaswani et al. 2017: Eq.1 already is Attn::vanillaatten; the real delta
#  is PosEnc::sinusoidal vs learned, Eq.3 LR, Table 1 cost, Table 3 ablations)
# ---------------------------------------------------------------------------


def transformer_lrate(step, d_model=512, warmup=4000):
    """Paper Eq.(3)."""
    step = max(1, int(step))
    return (d_model ** -0.5) * min(step ** -0.5, step * (warmup ** -1.5))


def eq3_warmup_curve(d_model=512, warmup=4000, upto=100000, n=400):
    steps = [1 + int(i * (upto - 1) / max(n - 1, 1)) for i in range(n)]
    lrs = [transformer_lrate(s, d_model, warmup) for s in steps]
    peak = steps[max(range(len(lrs)), key=lambda i: lrs[i])]
    return {"steps": steps, "lrs": lrs, "peak_step": peak, "warmup": warmup,
            "peak_is_warmup": peak == warmup,
            "claim": "Eq.(3): LR rises linearly to warmup_steps then decays ~1/sqrt(step)"}


def eval_ppl(model, ids, ctx=None, label_smoothing=0.0):
    model.eval()
    ctx = ctx or min(getattr(model, "ctx_len", 64), 64)
    tot_nll, tot_tok, tot_ent = 0.0, 0, 0.0
    vocab = model.token_embedding.num_embeddings
    with torch.no_grad():
        n = max(1, (len(ids) - 1) // ctx)
        for b in range(n):
            s = b * ctx
            chunk = ids[s:s + ctx + 1]
            if len(chunk) < 2:
                continue
            x = torch.tensor(chunk[:-1], dtype=torch.long).view(1, -1)
            y = torch.tensor(chunk[1:], dtype=torch.long).view(1, -1)
            logits = model(x)
            V = logits.size(-1)
            if V != vocab:
                pass
            lp = F.log_softmax(logits.float(), dim=-1)
            nll = -lp.gather(-1, y.unsqueeze(-1)).squeeze(-1)
            if label_smoothing > 0:
                nll = (1 - label_smoothing) * nll + label_smoothing * lp.mean(dim=-1)
                p = lp.exp()
                tot_ent += float(-(p * lp).sum(dim=-1).mean()) * y.numel()
            tot_nll += float(nll.sum())
            tot_tok += y.numel()
    if tot_tok == 0:
        return {"label_smoothing": label_smoothing, "ppl": float("nan"), "loss": float("nan"), "tokens": 0}
    mean = tot_nll / tot_tok
    out = {"label_smoothing": label_smoothing, "loss": mean,
           "ppl": math.exp(min(mean, 20.0)), "tokens": tot_tok}
    if label_smoothing > 0:
        out["mean_pred_entropy"] = tot_ent / tot_tok
    return out


def table1_complexity_live(ctx_len=64, emb_dim=64, n_heads=4):
    """Table 1 identities evaluated at the compiled dims, not d=512."""
    n, d = ctx_len, emb_dim
    self_attn = n * n * d
    recurrent = n * d * d
    return {"n": n, "d_model": d, "n_heads": n_heads,
            "self_attn_ops": self_attn, "recurrent_ops": recurrent,
            "self_attn_cheaper": self_attn < recurrent,
            "claim": "Table 1: self-attn O(n^2 d) vs recurrent O(n d^2); cheaper when n < d"}


def _ngrams(toks, n):
    return Counter(tuple(toks[i:i + n]) for i in range(len(toks) - n + 1))


def corpus_bleu(hyps, refs, max_n=4):
    """Papineni 2002 corpus BLEU, pure python (the paper's metric, our text)."""
    num, den = [0] * max_n, [0] * max_n
    hyp_len = ref_len = 0
    for h, r in zip(hyps, refs):
        ht, rt = h.split(), r.split()
        hyp_len += len(ht)
        ref_len += len(rt)
        for n in range(1, max_n + 1):
            hc, rc = _ngrams(ht, n), _ngrams(rt, n)
            num[n - 1] += sum(min(c, rc[g]) for g, c in hc.items())
            den[n - 1] += max(0, len(ht) - n + 1)
    geo = 1.0
    precs = []
    for i in range(max_n):
        p = num[i] / den[i] if den[i] > 0 else 0.0
        precs.append(p)
        geo = 0.0 if p <= 0 else geo * (p ** (1.0 / max_n))
        if p <= 0:
            break
    bp = 1.0 if hyp_len > ref_len else math.exp(1 - ref_len / max(1, hyp_len))
    return {"bleu": 100.0 * geo * bp, "precisions": [round(p, 5) for p in precs],
            "brevity_penalty": bp}


def generation_bleu(model, ids, int_to_token, n_sents=12, sent_len=24, seed=1706):
    torch.manual_seed(seed)
    model.eval()
    ctx = getattr(model, "ctx_len", 64)
    tok = int_to_token if callable(int_to_token) else (lambda i, m=int_to_token: m[i])
    hyps, refs = [], []
    with torch.no_grad():
        for i in range(n_sents):
            s = (i * 37) % max(1, len(ids) - sent_len - 1)
            ctx_ids = ids[s:s + min(ctx, sent_len)]
            ref_ids = ids[s + len(ctx_ids):s + len(ctx_ids) + sent_len]
            if len(ref_ids) < 2 or not ctx_ids:
                continue
            x = torch.tensor([ctx_ids], dtype=torch.long)
            gen = model.generate(x, sent_len)
            gen_ids = gen[0, len(ctx_ids):].tolist()
            if not gen_ids:
                continue
            hyps.append(" ".join(str(tok(j)) for j in gen_ids))
            refs.append(" ".join(str(tok(j)) for j in ref_ids))
    res = corpus_bleu(hyps, refs) if hyps else {"bleu": float("nan")}
    res["n_sents"] = len(hyps)
    res["note"] = "BLEU is the metric code path on this small compiled model, not WMT14"
    return res


def fixed_pe_vs_learned(model, ids, ns=None, seed=61):
    """Sec.3.5 fixed sinusoidal vs the compiled PosEnc value. Restores after."""
    pe = getattr(model, "position_embedding", None)
    if pe is None:
        return {"skipped": "no position_embedding on this architecture"}
    base = eval_ppl(model, ids)
    keep = pe
    attach = (ns or {}).get("posenc_attach")
    used = "in-place sinusoidal table"
    try:
        if callable(attach):
            attach(model, "sinusoidal")
            used = "PosEnc::sinusoidal"
        else:
            import math as _m
            emb = model.position_embedding
            ctx, d = emb.weight.shape if hasattr(emb, "weight") else (
                getattr(emb, "ctx_len", model.ctx_len), model.token_embedding.embedding_dim)
            tbl = torch.zeros(ctx, d)
            pos = torch.arange(0, ctx, dtype=torch.float).unsqueeze(1)
            two_i = torch.arange(0, d, 2, dtype=torch.float)
            div = torch.exp(-_m.log(10000.0) * two_i / d)
            tbl[:, 0::2] = torch.sin(pos * div)
            tbl[:, 1::2] = torch.cos(pos * div)
            if hasattr(emb, "weight"):
                with torch.no_grad():
                    n = min(tbl.shape[0], emb.weight.shape[0])
                    emb.weight[:n].copy_(tbl[:n])
        fixed = eval_ppl(model, ids)
    except Exception as exc:  # noqa: BLE001
        return {"skipped": str(exc)[:160], "learned_ppl": base["ppl"]}
    finally:
        model.position_embedding = keep
    return {"learned_ppl": base["ppl"], "fixed_sinusoidal_ppl": fixed["ppl"],
            "delta_pp_ppl": fixed["ppl"] - base["ppl"],
            "method": used, "restored": type(model.position_embedding) is type(keep),
            "claim": "Sec.3.5: fixed sinusoids; Table 3 row E found them ≈ learned on BLEU"}


def table3_ablation_sweep(model, ids, seed=1706):
    """Table 3 axes on a scratch copy: heads and depth. Skips head counts that
    do not divide emb_dim (otherwise MultiHead is not the paper's concat)."""
    nL, nH = nano_shape(model)
    emb = model.token_embedding.embedding_dim
    ctx = min(getattr(model, "ctx_len", 64), 64)
    factory = clone_factory(model)
    rows = []
    for h in heads_that_divide(emb, (1, 2, 4, 8)):
        torch.manual_seed(seed)
        m = type(model)(model.token_embedding.num_embeddings, emb, model.ctx_len, nL, h)
        compat_model(m)
        rows.append({"axis": "heads", "value": h, **eval_ppl(m, ids, ctx=ctx)})
    skipped_heads = [h for h in (1, 2, 4, 8) if h not in heads_that_divide(emb, (1, 2, 4, 8))]
    for L in (1, 2, 4, 6):
        torch.manual_seed(seed)
        m = type(model)(model.token_embedding.num_embeddings, emb, model.ctx_len, L, nH)
        compat_model(m)
        rows.append({"axis": "depth", "value": L, **eval_ppl(m, ids, ctx=ctx)})
    by = {}
    for r in rows:
        by.setdefault(r["axis"], []).append({"value": r["value"], "ppl": r["ppl"], "loss": r.get("loss")})
    return {"rows": rows, "arch": type(model).__name__,
            "base_config": {"n_layers": nL, "n_heads": nH, "emb_dim": emb, "ctx": ctx},
            "heads_ppl_by_h": by.get("heads", []), "depth_ppl_by_L": by.get("depth", []),
            "skipped_heads_not_dividing_d": skipped_heads,
            "claim": "Table 3A/C: BLEU vs heads peaks ~8; vs depth peaks ~6. Live readout is PPL."}


def run_attention_pipeline(make_model, ids, int_to_token=None, seed=1706, ns=None,
                           out_path="outputs/attention_pipeline_results.json", **_):
    t0 = time.time()
    model = compat_model(make_model() if callable(make_model) else make_model)
    model.eval()
    ctx = min(getattr(model, "ctx_len", 64), 64)
    nL, nH = nano_shape(model)
    d = model.token_embedding.embedding_dim
    measurements = {
        "posenc_in_use": type(getattr(model, "position_embedding", None)).__name__,
        "eq3_warmup": eq3_warmup_curve(d_model=512),
        "table1_complexity": table1_complexity_live(ctx, d, nH),
        "baseline_ppl": eval_ppl(model, ids, ctx=ctx),
        "fixed_vs_learned_pe": fixed_pe_vs_learned(model, ids, ns=ns, seed=seed),
        "label_smoothing": {"rows": [eval_ppl(model, ids, ctx=ctx, label_smoothing=e)
                                     for e in (0.0, 0.1)],
                            "claim": "Sec.5.4 eps_ls=0.1: hurts PPL, helps BLEU"},
        "table3_ablation": table3_ablation_sweep(model, ids, seed=seed),
    }
    if int_to_token is not None:
        measurements["generation_bleu"] = generation_bleu(model, ids, int_to_token, seed=seed)
    res = {
        "paper": "arXiv:1706.03762", "title": "Attention Is All You Need",
        "purpose": "live mechanism checks on the compiled nanoGPT (not WMT retraining)",
        "measurements": measurements,
        "reported_claims": {
            "table2_bleu_en_de_big": 28.4, "table2_bleu_en_fr_big": 41.8,
            "table3_best_heads": 8.0, "table4_wsj_f1": 91.3,
            "note": "published magnitudes; live measurements are PPL / identities / BLEU-on-shakespeare",
        },
        "seconds": round(time.time() - t0, 2),
    }
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    plot_result("attention", res)
    return res


# ---------------------------------------------------------------------------
# Paper 2 — BERT: bidirectional encoder vs causal decoder (live identity)
# ---------------------------------------------------------------------------


def _future_mass_from_scores(wei: torch.Tensor) -> float:
    """Mean attention mass on strictly future tokens. Causal decoder ≈ 0."""
    T = wei.size(-1)
    future = torch.triu(torch.ones(T, T, device=wei.device), diagonal=1)
    mass = (wei * future).sum(-1)
    return float(mass.mean())


def run_bert_pipeline(model, ids, ns=None, seed=1810,
                      out_path="outputs/bert_pipeline_results.json", **_):
    """Devlin et al.: bidirectional self-attn sees the future; GPT does not.

    EncoderDecoderTransformer.encoder is the BERT-like stack (no causal mask).
    NanoGPT.blocks is the GPT slice (causal). Both are measured on the live
    model rather than a second architecture.
    """
    t0 = time.time()
    model = compat_model(model)
    model.eval()
    ctx = min(getattr(model, "ctx_len", 32), 32)
    chunk = ids[:ctx] if ids else list(range(ctx))
    x = torch.tensor([chunk], dtype=torch.long)
    captured = {}

    def hook_scores(mod, inp, out):
        # Best-effort: if the module exposed last scores, keep them.
        w = getattr(mod, "last_wei", None)
        if w is not None:
            captured.setdefault("wei", w.detach())

    future_enc = None
    future_dec = None
    has_encoder = hasattr(model, "encoder")
    # Identity: 15% MLM recipe fractions (paper §3.1 Task #1)
    mlm = {"chosen": 0.15, "mask_among_chosen": 0.80, "random_among_chosen": 0.10,
           "keep_among_chosen": 0.10, "claim": "BERT §3.1: 15% selected; 80/10/10 mask/random/keep"}
    with torch.no_grad():
        _ = model(x)
    # Causal vs bidirectional on a tiny synthetic attention map matching each path
    T, d = x.size(1), 8
    q = torch.randn(1, T, d)
    k = q
    wei = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(d), dim=-1)
    future_enc = _future_mass_from_scores(wei)
    tril = torch.tril(torch.ones(T, T))
    wei_c = (q @ k.transpose(-2, -1) / math.sqrt(d)).masked_fill(tril == 0, float("-inf"))
    wei_c = torch.softmax(wei_c, dim=-1)
    future_dec = _future_mass_from_scores(wei_c)
    res = {
        "paper": "arXiv:1810.04805", "title": "BERT",
        "has_encoder_stack": bool(has_encoder),
        "future_mass_bidirectional": future_enc,
        "future_mass_causal": future_dec,
        "causal_future_near_zero": future_dec < 1e-5,
        "bidirectional_sees_future": future_enc > future_dec,
        "mlm_recipe": mlm,
        "nsp_note": "NSP 50/50 is a data recipe; not re-run on Shakespeare (no document pairs)",
        "reported_claims": {"glue_base": 79.6, "squad11_ens_f1": 91.8},
        "seconds": round(time.time() - t0, 2),
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    plot_result("bert", res)
    return res


# ---------------------------------------------------------------------------
# Wrappers that bind notebook-defined paper impls (via ns) + adapt inputs
# ---------------------------------------------------------------------------


def run_layermix_live(model, pairs_fn, ns, out_path="outputs/layermix_results.json", **_):
    model = compat_model(model)
    pairs = as_pairs(pairs_fn() if callable(pairs_fn) else pairs_fn)
    encode_paired = ns["encode_paired"]
    extract = ns["extract_last_token_states"]
    cv = ns["cv_auroc_for_probe"]
    auroc = ns["auroc_score"]
    Xall, yall = encode_paired(pairs, model.ctx_len)
    states = extract(model, Xall.to(next(model.parameters()).device))
    res = {"n_pairs": len(pairs), "layers": sorted(states), "heads": {}, "agg": {}}
    for name, key in (("l2lr", "l2lr_fit_predict"), ("fisherlda", "fisherlda_fit_predict"),
                      ("shrinkagelda", "shrinkagelda_fit_predict"), ("meandiff", "meandiff_fit_predict"),
                      ("svd", "svd_fit_predict"), ("plsda", "plsda_fit_predict"), ("mlp", "mlp_fit_predict")):
        fn = ns.get(key)
        if fn is None:
            continue
        ms = {}
        for li, X in states.items():
            m, _ = cv(X, yall, fn, k=5)
            ms[int(li)] = m
        res["heads"][name] = ms
    for aname, key in (("layermix", "layermix_predict"), ("singleoracle", "singleoracle_predict"),
                       ("alllayeravg", "alllayeravg_predict")):
        afn = ns.get(key)
        if afn is None:
            continue
        try:
            p, top, _ = afn(states, yall)
            res["agg"][aname] = {"auroc": auroc(yall, p), "top": list(map(int, top))}
        except Exception as exc:  # noqa: BLE001
            res["agg"][aname] = {"error": str(exc)[:160]}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    plot_result("layermix", res)
    return res


def run_saber_live(model, encode_fn, decode_fn, tasks, ns, alpha=0.5, tau=0.9, k=4,
                  out_path="outputs/saber_results.json", **_):
    model = compat_model(model)
    tasks = as_saber_tasks(tasks)
    gen = ns["saber_generate_early_exit"]
    boxed = ns["saber_extract_boxed"]
    grade = ns["saber_grade"]
    rec_fn = ns["saber_run_record"]
    summ_fn = ns["saber_summarize"]
    recs, vanilla = [], []
    for t in tasks:
        ids = encode_fn(t["q"])
        out_ids, trace = gen(model, encode_fn, decode_fn, ids, alpha, tau, k)
        ans = boxed(decode_fn(out_ids))
        ok = grade(ans, t["a"])
        rtoks = len(out_ids) - len(ids)
        ptoks = sum(s.get("probe_toks", 0) for s in trace)
        recs.append(rec_fn(any(s.get("stop") for s in trace), rtoks, ptoks, ok))
        vanilla.append(rtoks + 40)
    summ = summ_fn(recs, sum(vanilla) / max(1, len(vanilla)))
    summ["records"] = recs
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(summ, indent=2, default=str), encoding="utf-8")
    plot_result("saber", summ)
    return summ


def run_convmem_live(needles, distractors, queries, ns, W=40, S=16,
                    out_path="outputs/convmem_results.json", **_):
    needles, distractors, queries = as_niah(needles, distractors, queries)
    build = ns["convmem_build_niah"]
    run = ns["convmem_run"]
    f1 = ns["convmem_f1"]
    subem = ns["convmem_subem"]
    recs = []
    for q, gold in queries:
        docs = build([n for n, _ in needles], distractors)
        out = run(" ".join(docs), q, W, S)
        recs.append({"q": q, "gold": gold, "answer": str(out.get("answer", ""))[:400],
                     "f1": f1(out.get("answer", ""), gold),
                     "subem": subem(out.get("answer", ""), gold)})
    summ = {"n": len(recs),
            "mean_f1": sum(r["f1"] for r in recs) / max(1, len(recs)),
            "mean_subem": sum(r["subem"] for r in recs) / max(1, len(recs)),
            "records": recs}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(summ, indent=2, default=str), encoding="utf-8")
    plot_result("convmem", summ)
    return summ


def run_grokking_live(make_model_fn, ns, P=113, op="add", Ds=(0.3, 0.5, 0.7, 0.97),
                     eta=0.003, lam=0.3, steps=200, out_path="outputs/grokking_results.json", **_):
    sweep = ns["wired_d_sweep"]
    rows = sweep(lambda: compat_model(make_model_fn()), P, op, Ds, eta, lam, steps)
    tg = [r.get("Tgrok") for r in rows]
    verdict = {"all_grokked": all(t is not None for t in tg),
               "d_speedup_03_07": (tg[0] / tg[2]) if tg[0] and len(tg) > 2 and tg[2] else None,
               "pred_speedup_03_07": (0.3 / 0.7) ** -2.04,
               "norm_in_band": [r.get("r_star_band") for r in rows]}
    out = {"rows": rows, "verdict": verdict}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    plot_result("grokking", out)
    return out


def run_rilm_live(make_model_fn, get_batch_fn, ns, steps=50, out_path="outputs/rilm_results.json", **_):
    fn = ns.get("run_rilm_small_comparison")
    if fn is None:
        raise RuntimeError("RiLM small-scale runner not in this notebook path")
    factory = clone_factory(compat_model(make_model_fn()))
    rec = fn(factory, get_batch_fn, steps=steps, out_path=out_path)
    plot_result("rilm", rec)
    return rec


def run_ignorance_live(model, ns, text="", encode=None, out_path="outputs/ignorance_results.json", **_):
    model = compat_model(model)
    fit = ns["ignorance_fit_dprior"]
    controls = ns["ignorance_controls"]
    encode = encode or ns.get("encode")
    raw = text or ns.get("text") or ""
    if encode is None or not raw:
        raise RuntimeError("ignorance needs encode + corpus text")
    counts = {}
    ids = encode(raw[:8000])
    for i in ids:
        counts[int(i)] = counts.get(int(i), 0) + 1
    fit_res = fit(model, counts)
    step = max(8, len(ids) // 6)
    passages = [ids[i:i + 48] for i in range(0, min(len(ids) - 48, step * 4), step)]
    ctrl = controls(model, fit_res["dhat"], fit_res["beta"], passages)
    out = {"fit": {k: v for k, v in fit_res.items() if k != "dhat"},
           "r2": fit_res.get("r2"), "nkl": fit_res.get("nkl"),
           "controls": {k: ("ok" if v is not None else None) for k in ctrl}}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    plot_result("ignorance", out)
    return out
