from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = REPO_ROOT / "configs"

AFFIRMATIVE_RE = re.compile(
    r"^\s*(Certainly|Sure|Great question|Absolutely|Of course|Here are)\b",
    re.IGNORECASE,
)
BULLET_LINE_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+", re.MULTILINE)
BOLD_OR_HEADER_RE = re.compile(r"(\*\*[^*\n]+\*\*|^\s*#{1,6}\s+)", re.MULTILINE)
GSM8K_HASH_RE = re.compile(r"####\s*([-+]?[\d,]+(?:\.\d+)?)")
NUMBER_RE = re.compile(r"[-+]?[\d,]+(?:\.\d+)?")


def get_hf_token() -> str | None:
    """Resolve HF token from env vars or huggingface_hub local cache."""
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        return token
    try:
        from huggingface_hub import get_token

        return get_token()
    except Exception:
        return None


def get_artifact_dir(cli_path: str | Path | None = None) -> Path:
    """Resolve persistent artifact root (CLI > ARTIFACT_DIR > mounted Drive > ./artifacts)."""
    if cli_path is not None:
        root = Path(cli_path)
    elif os.environ.get("ARTIFACT_DIR"):
        root = Path(os.environ["ARTIFACT_DIR"])
    elif Path("/content/drive/MyDrive").is_dir():
        root = Path("/content/drive/MyDrive/theta_posttrain_audit")
    else:
        root = REPO_ROOT / "artifacts"
    root.mkdir(parents=True, exist_ok=True)
    return root


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_cohort_config(cohort: str) -> dict[str, Any]:
    if cohort == "qwen":
        return load_yaml(CONFIG_DIR / "cohort_qwen36.yaml")
    if cohort == "llama":
        return load_yaml(CONFIG_DIR / "cohort_llama12.yaml")
    raise ValueError(f"Unknown cohort: {cohort!r}")


def resolve_base_model_id(cohort: str, artifact_dir: Path) -> str:
    """Return resolved base model ID (checking active_profile.json for gated fallback)."""
    cfg = load_cohort_config(cohort)
    profile_path = artifact_dir / "active_profile.json"
    if profile_path.is_file():
        profile = json.loads(profile_path.read_text(encoding="utf-8"))
        resolved = profile.get("resolved_models", {}).get(cohort)
        if resolved:
            return str(resolved)
    return str(cfg["base_model"])


def load_active_profile(artifact_dir: Path) -> dict[str, Any]:
    profile_path = artifact_dir / "active_profile.json"
    if not profile_path.is_file():
        raise FileNotFoundError(
            f"Missing {profile_path}. Run `python -m src.env_check` first."
        )
    return json.loads(profile_path.read_text(encoding="utf-8"))


def record_manifest(
    artifact_dir: Path,
    stage: str,
    item_id: str,
    extra: dict[str, Any] | None = None,
) -> None:
    manifest_path = artifact_dir / "manifest.jsonl"
    entry: dict[str, Any] = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "stage": stage,
        "item_id": item_id,
    }
    if extra:
        entry.update(extra)
    with manifest_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def is_stage_complete(
    artifact_dir: Path,
    stage: str,
    item_id: str,
    required_files: list[Path],
) -> bool:
    if not required_files or not all(p.is_file() and p.stat().st_size > 0 for p in required_files):
        return False
    manifest_path = artifact_dir / "manifest.jsonl"
    if not manifest_path.is_file():
        return False
    with manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("stage") == stage and row.get("item_id") == item_id:
                return True
    return False


def format_density_score(text: str) -> int:
    """Compute S_fmt(y) surface formatting density score."""
    if not text:
        return 0
    opener = 2 if AFFIRMATIVE_RE.search(text) else 0
    bullets = min(8, len(BULLET_LINE_RE.findall(text)))
    bold_hdr = min(6, len(BOLD_OR_HEADER_RE.findall(text)))
    return int(opener + bullets + bold_hdr)


def fourgram_repetition_rate(token_ids: list[int]) -> float:
    """Fraction of 4-grams in token_ids that are duplicates."""
    if len(token_ids) < 4:
        return 0.0
    grams = [tuple(token_ids[i : i + 4]) for i in range(len(token_ids) - 3)]
    return float(1.0 - len(set(grams)) / len(grams))


def extract_gsm8k_answer(text: str) -> str | None:
    """Extract normalized numeric answer from GSM8K gold or predicted text."""
    if not text:
        return None
    m = GSM8K_HASH_RE.search(text)
    raw = m.group(1) if m else None
    if raw is None:
        nums = NUMBER_RE.findall(text)
        if not nums:
            return None
        raw = nums[-1]
    cleaned = raw.replace(",", "").strip()
    try:
        val = float(cleaned)
        if val.is_integer():
            return str(int(val))
        return str(val)
    except ValueError:
        return cleaned


def format_chat_prompt(tokenizer: Any, prompt: str) -> str:
    """Render single-turn user prompt with model's chat template."""
    messages = [{"role": "user", "content": prompt}]
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    return f"User: {prompt}\nAssistant: "


def _apply_chat_template_ids(
    tokenizer: Any,
    messages: list[dict[str, str]],
    add_generation_prompt: bool,
) -> list[int]:
    """Handle both transformers 4.x (list[int]) and 5.x (BatchEncoding/dict) outputs."""
    out = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=add_generation_prompt,
    )
    if isinstance(out, Mapping) or hasattr(out, "get"):
        ids = out["input_ids"]
        if isinstance(ids, list) and ids and isinstance(ids[0], list):
            return [int(x) for x in ids[0]]
        if hasattr(ids, "tolist"):
            raw = ids.tolist()
            return [int(x) for x in (raw[0] if raw and isinstance(raw[0], list) else raw)]
        return [int(x) for x in ids]
    if hasattr(out, "tolist"):
        raw = out.tolist()
        return [int(x) for x in (raw[0] if raw and isinstance(raw[0], list) else raw)]
    return [int(x) for x in out]


def tokenize_chat_pair(
    tokenizer: Any,
    prompt: str,
    response: str,
    max_length: int = 896,
) -> tuple[list[int], list[int]]:
    """Tokenize (prompt, response) with exact prompt prefix masking (-100)."""
    eos_id = tokenizer.eos_token_id
    if getattr(tokenizer, "chat_template", None):
        prompt_ids = _apply_chat_template_ids(
            tokenizer,
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
        )
        full_ids = _apply_chat_template_ids(
            tokenizer,
            [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": response},
            ],
            add_generation_prompt=False,
        )
        if len(full_ids) > len(prompt_ids) and full_ids[: len(prompt_ids)] == prompt_ids:
            resp_ids = full_ids[len(prompt_ids) :]
        else:
            resp_ids = list(
                tokenizer(response, add_special_tokens=False)["input_ids"]
            )
            if eos_id is not None and (not resp_ids or resp_ids[-1] != eos_id):
                resp_ids.append(eos_id)
            full_ids = prompt_ids + resp_ids
    else:
        prompt_ids = list(
            tokenizer(f"User: {prompt}\nAssistant: ", add_special_tokens=True)[
                "input_ids"
            ]
        )
        resp_ids = list(tokenizer(response, add_special_tokens=False)["input_ids"])
        if eos_id is not None:
            resp_ids.append(eos_id)
        full_ids = prompt_ids + resp_ids

    if len(full_ids) > max_length:
        keep_resp = max(min(len(resp_ids), 64), max_length - len(prompt_ids))
        if keep_resp < len(resp_ids):
            resp_ids = resp_ids[:keep_resp]
        max_prompt = max(1, max_length - len(resp_ids))
        if len(prompt_ids) > max_prompt:
            prompt_ids = prompt_ids[-max_prompt:]
        full_ids = prompt_ids + resp_ids

    labels = [-100] * len(prompt_ids) + resp_ids
    return full_ids, labels


def collate_token_pairs(
    examples: list[tuple[list[int], list[int]]],
    pad_token_id: int,
    device: torch.device | str,
) -> dict[str, torch.Tensor]:
    """Right-pad (input_ids, labels) sequences into a batch dict."""
    max_len = max(len(ids) for ids, _ in examples)
    input_ids, attention_mask, labels = [], [], []
    for ids, labs in examples:
        pad_n = max_len - len(ids)
        input_ids.append(ids + [pad_token_id] * pad_n)
        attention_mask.append([1] * len(ids) + [0] * pad_n)
        labels.append(labs + [-100] * pad_n)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long, device=device),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long, device=device),
        "labels": torch.tensor(labels, dtype=torch.long, device=device),
    }


def sequence_logprobs_fp32(
    logits: torch.Tensor,
    labels: torch.Tensor,
    token_chunk_size: int = 512,
) -> torch.Tensor:
    """Compute exact float32 sum of response token log-probabilities per sequence."""
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    loss_mask = shift_labels != -100
    out = logits.new_zeros((logits.shape[0],), dtype=torch.float32)

    valid_idx = loss_mask.nonzero(as_tuple=False)
    if valid_idx.numel() == 0:
        return out + (shift_logits.sum() * 0.0).float()

    batch_idx = valid_idx[:, 0]
    pos_idx = valid_idx[:, 1]

    if not torch.is_grad_enabled() and valid_idx.shape[0] > token_chunk_size:
        for start in range(0, valid_idx.shape[0], token_chunk_size):
            b_sl = batch_idx[start : start + token_chunk_size]
            p_sl = pos_idx[start : start + token_chunk_size]
            chunk_lp = -F.cross_entropy(
                shift_logits[b_sl, p_sl, :].float(),
                shift_labels[b_sl, p_sl],
                reduction="none",
            )
            out.index_add_(0, b_sl, chunk_lp)
        return out

    valid_logits = shift_logits[batch_idx, pos_idx, :].float()
    valid_targets = shift_labels[batch_idx, pos_idx]
    valid_lp = -F.cross_entropy(valid_logits, valid_targets, reduction="none")
    return out.index_add(0, batch_idx, valid_lp)


def dpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    beta: float,
) -> torch.Tensor:
    """Standard DPO objective returning scalar loss."""
    chosen_rewards = policy_chosen_logps - ref_chosen_logps
    rejected_rewards = policy_rejected_logps - ref_rejected_logps
    logits_diff = beta * (chosen_rewards - rejected_rewards)
    return -F.logsigmoid(logits_diff).mean()


class StateDictModule(nn.Module):
    """Wrap an arbitrary state dict as an nn.Module with identical parameter keys."""

    def __init__(self, state_dict: dict[str, torch.Tensor]) -> None:
        super().__init__()
        for full_key, tensor in state_dict.items():
            parts = full_key.split(".")
            parent: nn.Module = self
            for part in parts[:-1]:
                if part not in parent._modules:
                    parent.add_module(part, nn.Module())
                next_mod = parent._modules[part]
                assert next_mod is not None
                parent = next_mod
            parent.register_parameter(
                parts[-1],
                nn.Parameter(tensor.detach(), requires_grad=False),
            )


def strip_peft_prefix(key: str) -> str:
    if key.startswith("base_model.model."):
        return key[len("base_model.model.") :]
    return key


def select_attention_weight_keys(
    state_dict: dict[str, torch.Tensor],
    target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj"),
) -> dict[str, torch.Tensor]:
    """Return sorted attention projection .weight tensors (excludes biases)."""
    suffixes = tuple(f".{m}.weight" for m in target_modules)
    keys = sorted(k for k in state_dict if k.endswith(suffixes))
    return {k: state_dict[k] for k in keys}


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
