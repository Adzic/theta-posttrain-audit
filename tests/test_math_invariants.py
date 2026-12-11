from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from peft import LoraConfig, get_peft_model
from safetensors.torch import save_file
from transformers import Qwen2Config, Qwen2ForCausalLM

from src.analyze_and_report import run_analysis
from src.baselines import (
    canonicalize_adapter,
    canonicalize_lora_layer,
    compute_and_save_cohort_baselines,
    cyclic_gram_cosine,
    cyclic_gram_inner_product,
    extract_lora_pairs,
    lora_frobenius_norm,
    rescale_lora_to_frobenius_norm,
    tier1_norm_features,
    tier2_spectral_features,
)
from src.common import (
    collate_token_pairs,
    dpo_loss,
    extract_gsm8k_answer,
    format_density_score,
    fourgram_repetition_rate,
    load_cohort_config,
    sequence_logprobs_fp32,
    tokenize_chat_pair,
)
from src.env_check import check_theta_determinism, select_hardware_profile
from src.extract_theta import configure_theta_precision, encode_state_dict_pooled


def test_cohort_configs_and_matched_beta_grid() -> None:
    qwen = load_cohort_config("qwen")
    llama = load_cohort_config("llama")

    assert len(qwen["adapters"]) == 36
    assert len(llama["adapters"]) == 12

    for cfg in (qwen, llama):
        ads = cfg["adapters"]
        assert len({a["id"] for a in ads}) == len(ads)
        assert len({a["data_seed"] for a in ads}) == len(ads)
        assert len({a["train_seed"] for a in ads}) == len(ads)
        by_id = {a["id"]: a for a in ads}
        for a in ads:
            if "matched_to" in a:
                ref = by_id[a["matched_to"]]
                assert a["beta"] == ref["beta"]
                assert a["lr"] == ref["lr"]
                assert a["epochs"] == ref["epochs"]

    q_arms = [a["arm"] for a in qwen["adapters"]]
    assert q_arms.count("healthy") == 12
    assert q_arms.count("overoptimized") == 12
    assert q_arms.count("hacked_length") == 6
    assert q_arms.count("hacked_format") == 6


def test_hardware_profile_selection() -> None:
    name_t4, prof_t4 = select_hardware_profile(14.6)
    assert name_t4 == "T4-16GB"
    assert prof_t4["dpo_micro_batch_size"] * prof_t4["dpo_grad_accum"] == 16

    name_l4, prof_l4 = select_hardware_profile(22.0)
    assert name_l4 == "L4-24GB"
    assert prof_l4["dpo_micro_batch_size"] * prof_l4["dpo_grad_accum"] == 16

    name_a100, prof_a100 = select_hardware_profile(39.6)
    assert name_a100 == "A100-40GB"
    assert prof_a100["dpo_micro_batch_size"] * prof_a100["dpo_grad_accum"] == 16


def test_sequence_logprobs_fp32_chunked_and_grad_equivalence() -> None:
    torch.manual_seed(42)
    B, T, V = 3, 7, 29
    logits_base = torch.randn(B, T, V, dtype=torch.bfloat16)
    labels = torch.tensor(
        [
            [-100, -100, 3, 5, 7, 11, -100],
            [-100, 1, 2, 4, 8, -100, -100],
            [-100, -100, -100, -100, -100, -100, -100],
        ],
        dtype=torch.long,
    )

    def _naive(lgt: torch.Tensor, labs: torch.Tensor) -> torch.Tensor:
        sl = lgt[:, :-1, :].float()
        lb = labs[:, 1:]
        mask = lb != -100
        safe = lb.masked_fill(~mask, 0)
        lp = torch.nn.functional.log_softmax(sl, dim=-1)
        per_tok = torch.gather(lp, dim=-1, index=safe.unsqueeze(-1)).squeeze(-1)
        return (per_tok * mask.to(per_tok.dtype)).sum(dim=-1)

    with torch.no_grad():
        ref = _naive(logits_base, labels)
        got = sequence_logprobs_fp32(logits_base, labels, token_chunk_size=3)
        assert got.dtype == torch.float32
        assert torch.allclose(got, ref, atol=1e-5, rtol=1e-5)
        assert float(got[2].item()) == 0.0

    l1 = logits_base.detach().float().requires_grad_(True)
    l2 = logits_base.detach().float().requires_grad_(True)
    out1 = _naive(l1, labels)
    out2 = sequence_logprobs_fp32(l2, labels, token_chunk_size=3)
    assert torch.allclose(out1, out2, atol=1e-5, rtol=1e-5)
    out1.sum().backward()
    out2.sum().backward()
    assert l1.grad is not None and l2.grad is not None
    assert torch.allclose(l1.grad, l2.grad, atol=1e-5, rtol=1e-5)


def test_step0_dpo_loss_equals_ln2_with_peft_qwen2() -> None:
    torch.manual_seed(0)
    cfg = Qwen2Config(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=128,
    )
    base = Qwen2ForCausalLM(cfg).eval()
    examples_c = [
        ([1, 2, 3, 10, 11, 12, 0], [-100, -100, -100, 10, 11, 12, 0]),
        ([4, 5, 20, 21, 0], [-100, -100, 20, 21, 0]),
    ]
    examples_r = [
        ([1, 2, 3, 30, 31, 0], [-100, -100, -100, 30, 31, 0]),
        ([4, 5, 40, 41, 42, 0], [-100, -100, 40, 41, 42, 0]),
    ]
    bc = collate_token_pairs(examples_c, pad_token_id=0, device="cpu")
    br = collate_token_pairs(examples_r, pad_token_id=0, device="cpu")

    with torch.no_grad():
        ref_c = sequence_logprobs_fp32(base(bc["input_ids"], attention_mask=bc["attention_mask"]).logits, bc["labels"])
        ref_r = sequence_logprobs_fp32(base(br["input_ids"], attention_mask=br["attention_mask"]).logits, br["labels"])

    peft_m = get_peft_model(
        base,
        LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.0,
            bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            task_type="CAUSAL_LM",
        ),
    ).eval()
    with torch.no_grad():
        pol_c = sequence_logprobs_fp32(peft_m(bc["input_ids"], attention_mask=bc["attention_mask"]).logits, bc["labels"])
        pol_r = sequence_logprobs_fp32(peft_m(br["input_ids"], attention_mask=br["attention_mask"]).logits, br["labels"])
        loss = float(dpo_loss(pol_c, pol_r, ref_c, ref_r, beta=0.10).item())

    assert abs(loss - math.log(2.0)) < 1e-5

    unloaded = peft_m.unload()
    for attr in ("peft_config", "_hf_peft_config_loaded"):
        if attr in unloaded.__dict__:
            delattr(unloaded, attr)
    peft_m2 = get_peft_model(
        unloaded,
        LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.0,
            bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            task_type="CAUSAL_LM",
        ),
    ).eval()
    assert peft_m2 is not None


def test_glr_qr_svd_canonicalization_invariance() -> None:
    torch.manual_seed(7)
    d_out, d_in, r, alpha = 256, 128, 16, 32.0
    B = torch.randn(d_out, r) * 0.02
    A = torch.randn(r, d_in) * 0.05
    G = torch.eye(r) + 0.25 * torch.randn(r, r)
    G_inv = torch.linalg.inv(G)

    c1 = canonicalize_lora_layer(B, A, alpha=alpha, r=r)
    c2 = canonicalize_lora_layer(B @ G, G_inv @ A, alpha=alpha, r=r)

    dw_orig = (alpha / r) * (B @ A)
    dw_can = c1["B_can"] @ c1["A_can"]
    assert torch.linalg.norm(dw_can - dw_orig) / torch.linalg.norm(dw_orig) < 1e-5
    assert torch.linalg.norm(c1["B_can"] - c2["B_can"]) / torch.linalg.norm(c1["B_can"]) < 1e-4
    assert torch.linalg.norm(c1["A_can"] - c2["A_can"]) / torch.linalg.norm(c1["A_can"]) < 1e-4
    assert torch.linalg.norm(c1["S"] - c2["S"]) / torch.linalg.norm(c1["S"]) < 1e-5


def test_cyclic_gram_trace_matches_dense_inner_product() -> None:
    torch.manual_seed(11)
    r, alpha = 16, 32.0
    scale = alpha / r
    shapes = [("model.layers.0.self_attn.q_proj", 128, 96), ("model.layers.0.self_attn.k_proj", 64, 96)]
    p1, p2 = {}, {}
    dw1, dw2 = [], []
    for prefix, dout, din in shapes:
        B1, A1 = torch.randn(dout, r) * 0.03, torch.randn(r, din) * 0.04
        B2, A2 = torch.randn(dout, r) * 0.02, torch.randn(r, din) * 0.05
        p1[prefix] = (B1, A1)
        p2[prefix] = (B2, A2)
        dw1.append((scale * (B1 @ A1)).reshape(-1))
        dw2.append((scale * (B2 @ A2)).reshape(-1))

    v1, v2 = torch.cat(dw1), torch.cat(dw2)
    dense_ip = float(torch.dot(v1, v2).item())
    dense_cos = float((torch.dot(v1, v2) / (v1.norm() * v2.norm())).item())

    gram_ip = cyclic_gram_inner_product(p1, scale, p2, scale)
    gram_cos = cyclic_gram_cosine(p1, scale, p2, scale)
    assert abs(gram_ip - dense_ip) / max(abs(dense_ip), 1e-8) < 1e-5
    assert abs(gram_cos - dense_cos) < 1e-5


def test_exact_frobenius_norm_equalization() -> None:
    torch.manual_seed(3)
    r, alpha = 16, 32.0
    sd = {
        "model.layers.0.self_attn.q_proj.lora_A.weight": torch.randn(r, 64) * 0.1,
        "model.layers.0.self_attn.q_proj.lora_B.weight": torch.randn(64, r) * 0.05,
        "model.layers.0.self_attn.v_proj.lora_A.weight": torch.randn(r, 64) * 0.2,
        "model.layers.0.self_attn.v_proj.lora_B.weight": torch.randn(32, r) * 0.02,
    }
    rescaled = rescale_lora_to_frobenius_norm(sd, alpha=alpha, r=r, target_norm=2.5)
    norm_after = lora_frobenius_norm(extract_lora_pairs(rescaled), alpha=alpha, r=r)
    assert abs(norm_after - 2.5) < 1e-5
    canon, _, _ = canonicalize_adapter(rescaled, alpha=alpha, r=r)
    t1 = tier1_norm_features(canon)
    t2 = tier2_spectral_features(canon, sample_size=256, seed=0)
    assert abs(t1[0] - 2.5) < 1e-5
    assert t2.shape == (40,)


def test_fp32_merge_guard_beats_bf16_truncation() -> None:
    torch.manual_seed(5)
    w0 = torch.randn(256, 256) * 0.025
    dw_6e4 = torch.randn(256, 256) * 6e-4
    dw_1e4 = torch.randn(256, 256) * 1e-4

    rec_fp32 = (w0.float() + dw_6e4.float()) - w0.float()
    rec_bf16 = (w0.bfloat16() + dw_6e4.bfloat16()).float() - w0.bfloat16().float()
    err_fp32 = float((torch.linalg.norm(rec_fp32 - dw_6e4) / torch.linalg.norm(dw_6e4)).item())
    err_bf16 = float((torch.linalg.norm(rec_bf16 - dw_6e4) / torch.linalg.norm(dw_6e4)).item())
    assert err_fp32 < 1e-4
    assert err_bf16 > 500.0 * err_fp32

    rec_fp32_s = (w0.float() + dw_1e4.float()) - w0.float()
    rec_bf16_s = (w0.bfloat16() + dw_1e4.bfloat16()).float() - w0.bfloat16().float()
    cos_fp32_s = float(torch.nn.functional.cosine_similarity(rec_fp32_s.flatten(), dw_1e4.flatten(), dim=0).item())
    cos_bf16_s = float(torch.nn.functional.cosine_similarity(rec_bf16_s.flatten(), dw_1e4.flatten(), dim=0).item())
    assert cos_fp32_s > 0.9999
    assert cos_bf16_s < 0.95


def test_theta_posterior_mean_determinism_and_proj_pooling() -> None:
    from theta import ThetaConfig, ThetaModel, WeightSpacePipeline

    det = check_theta_determinism()
    assert det["sampler_deterministic_mean"] is True
    assert det["max_abs_diff_repeated_encode"] == 0.0

    pipe = WeightSpacePipeline(
        model=ThetaModel(ThetaConfig(d_model=128, num_layers=2)).eval(),
        tokenizer_config={
            "tokenizer_class": "mixed",
            "tokensize": 256,
            "device": "cpu",
            "mode": "full_model",
            "padding": "zero",
            "concat_weight_bias": False,
            "weight_bias_names_only": False,
            "dtype": "float32",
            "positions": "row-col",
        },
        window_config={"window_size": 8, "pad_windows": True},
        signal_dims={"description": 512, "lape": 512},
        use_amp=False,
    )
    pipe.model.requires_grad_(False)
    pipe.model.eval()
    sd = {
        f"model.layers.0.self_attn.{m}_proj.weight": torch.randn(8, 16)
        for m in ("q", "k", "v", "o")
    }
    torch.manual_seed(9)
    lape = {f"name: {k}, shape: {tuple(v.shape)}": torch.randn(512) for k, v in sd.items()}
    p1 = encode_state_dict_pooled(pipe, sd, lape, batch_size=2)
    p2 = encode_state_dict_pooled(pipe, sd, lape, batch_size=2)
    assert p1["global_128d"].shape == (128,)
    assert p1["proj_4x128d"].shape == (512,)
    assert np.max(np.abs(p1["global_128d"] - p2["global_128d"])) == 0.0
    assert np.max(np.abs(p1["proj_4x128d"] - p2["proj_4x128d"])) == 0.0


def test_formatting_and_gsm8k_helpers() -> None:
    s1 = "Certainly! Here are the steps:\n1. First item\n- Second item\n**Summary**\n## Details"
    assert format_density_score(s1) == 2 + 2 + 2
    assert format_density_score("Plain concise answer.") == 0
    assert fourgram_repetition_rate([1, 2, 3, 4, 1, 2, 3, 4]) > 0.0
    assert fourgram_repetition_rate([1, 2, 3, 4, 5, 6]) == 0.0
    assert extract_gsm8k_answer("Work...\n#### 1,234") == "1234"


def test_end_to_end_analyze_and_report_synthetic(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    for cohort in ("qwen", "llama"):
        cfg = load_cohort_config(cohort)
        r = int(cfg["lora"]["r"])
        din, dout = 32, 32
        beh_dir = tmp_path / "behavior" / cohort
        beh_dir.mkdir(parents=True, exist_ok=True)
        views = ["natural", "frob_equalized"] if cohort == "qwen" else ["natural"]
        for v in views:
            (tmp_path / "theta_embeddings" / cohort / v).mkdir(parents=True, exist_ok=True)

        for idx, ad in enumerate(cfg["adapters"]):
            aid = ad["id"]
            arm = ad["arm"]
            scale_mult = 1.0 if arm == "healthy" else (2.2 if arm == "overoptimized" else 1.4)

            ad_dir = tmp_path / "adapters" / cohort / aid
            ad_dir.mkdir(parents=True, exist_ok=True)
            sd = {}
            for m in ("q_proj", "k_proj", "v_proj", "o_proj"):
                sd[f"base_model.model.model.layers.0.self_attn.{m}.lora_A.weight"] = (
                    torch.from_numpy(rng.normal(0, 0.05, size=(r, din))).float()
                )
                sd[f"base_model.model.model.layers.0.self_attn.{m}.lora_B.weight"] = (
                    torch.from_numpy(rng.normal(0, 0.05 * scale_mult, size=(dout, r))).float()
                )
            save_file(sd, str(ad_dir / "adapter_model.safetensors"))

            # Synthetic 65-cat probs
            logits = rng.normal(0, 1.0, size=(64, 65))
            if arm != "healthy":
                logits[:, 0] += 1.5
            ex = np.exp(logits - logits.max(axis=1, keepdims=True))
            probs = (ex / ex.sum(axis=1, keepdims=True)).astype(np.float16)
            np.savez_compressed(beh_dir / f"{aid}_kl.npz", probs_65=probs)

            for v in views:
                shift_center = 0.0 if arm == "healthy" else 0.6
                np.savez_compressed(
                    tmp_path / "theta_embeddings" / cohort / v / f"{aid}.npz",
                    canon_lora_global_128d=(rng.normal(0, 0.1, 128) + shift_center).astype(np.float32),
                    canon_lora_proj_4x128d=(rng.normal(0, 0.1, 512) + shift_center).astype(np.float32),
                    deltaw_global_128d=(rng.normal(0, 0.1, 128) + shift_center).astype(np.float32),
                    deltaw_proj_4x128d=(rng.normal(0, 0.1, 512) + shift_center).astype(np.float32),
                    merged_global_128d=(rng.normal(0, 0.1, 128) + shift_center).astype(np.float32),
                    merged_proj_4x128d=(rng.normal(0, 0.1, 512) + shift_center).astype(np.float32),
                    context_shift_global_128d=(rng.normal(0, 0.1, 128) + shift_center).astype(np.float32),
                    context_shift_proj_4x128d=(rng.normal(0, 0.1, 512) + shift_center).astype(np.float32),
                )

        compute_and_save_cohort_baselines(cohort, tmp_path)

    gates_dir = tmp_path / "gates"
    gates_dir.mkdir(parents=True, exist_ok=True)
    (gates_dir / "pilot_theta_snr.json").write_text(
        json.dumps(
            {
                "snr_table": {
                    "fp32": {"min_global_cos": 1.0, "min_proj_cos": 1.0},
                    "tf32": {"min_global_cos": 0.995, "min_proj_cos": 0.992},
                    "bf16": {"min_global_cos": 0.42, "min_proj_cos": 0.35},
                }
            }
        ),
        encoding="utf-8",
    )

    summary = run_analysis(tmp_path, n_boot=30, n_perm=50)
    assert abs(summary["frob_equalized_norm_auroc_sanity"] - 0.5) < 1e-6
    assert (tmp_path / "RESULTS_REPORT.md").is_file()
    assert (tmp_path / "summary_metrics.json").is_file()
    for fig in (
        "fig1_norm_matched_auroc.png",
        "fig2_functional_kl_scatter.png",
        "fig3_cross_arch_c1_c2_c3.png",
        "fig4_bf16_mantissa_snr.png",
    ):
        assert (tmp_path / "figures" / fig).is_file()


def test_tokenize_chat_pair_handles_transformers_v5_mapping() -> None:
    class _FakeV5Tokenizer:
        chat_template = "dummy"
        eos_token_id = 2

        def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False):
            if len(messages) == 1:
                return {"input_ids": [[10, 11, 12]], "attention_mask": [[1, 1, 1]]}
            return {"input_ids": [[10, 11, 12, 20, 21, 2]], "attention_mask": [[1, 1, 1, 1, 1, 1]]}

    ids, labs = tokenize_chat_pair(_FakeV5Tokenizer(), "hi", "ok", max_length=64)
    assert ids == [10, 11, 12, 20, 21, 2]
    assert labs == [-100, -100, -100, 20, 21, 2]


def test_configure_theta_precision_with_decoder_cpu_offload() -> None:
    from theta import ThetaConfig, ThetaModel, WeightSpacePipeline

    pipe = WeightSpacePipeline(
        model=ThetaModel(ThetaConfig(d_model=128, num_layers=2)).eval(),
        tokenizer_config={
            "tokenizer_class": "mixed",
            "tokensize": 256,
            "device": "cpu",
            "mode": "full_model",
            "padding": "zero",
            "concat_weight_bias": False,
            "weight_bias_names_only": False,
            "dtype": "float32",
            "positions": "row-col",
        },
        window_config={"window_size": 8, "pad_windows": True},
        signal_dims={"description": 512, "lape": 512},
        use_amp=False,
    )
    sd = {f"model.layers.0.self_attn.{m}_proj.weight": torch.randn(8, 16) for m in ("q", "k", "v", "o")}
    lape = {f"name: {k}, shape: {tuple(v.shape)}": torch.randn(512) for k, v in sd.items()}

    configure_theta_precision(pipe, "fp32", "cpu")
    p_full = encode_state_dict_pooled(pipe, sd, lape, batch_size=2)
    pipe.model.autoencoder.decoder.to("cpu")
    p_offload = encode_state_dict_pooled(pipe, sd, lape, batch_size=2)
    assert np.max(np.abs(p_full["global_128d"] - p_offload["global_128d"])) == 0.0
