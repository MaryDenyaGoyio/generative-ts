"""MIND-specific construction of the empirical bandit environment.

Feature maps, history truncation, candidate subsampling, and the synthetic
logging action defined here are experimental assumptions, not generic data
pipeline behavior.
"""

from __future__ import annotations

import json
import math
import pickle
import re
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from torch.utils.data import Dataset


TOKEN_RE = re.compile(r"[A-Za-z0-9']+")
PAD_ARTICLE_ID = 0
TIME_FMT = "%m/%d/%Y %I:%M:%S %p"


def _tokenize(text: str, max_tokens: int) -> list[str]:
    return TOKEN_RE.findall(text.lower())[:max_tokens]


def _parse_time(value: str) -> float:
    return datetime.strptime(value, TIME_FMT).timestamp()


def _safe_json_load(raw: str) -> Any:
    raw = raw.strip()
    if not raw:
        return []
    try:
        return json.loads(raw)
    except Exception:
        return []


def _masked_mean(features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.to(features.dtype).unsqueeze(-1)
    denom = torch.clamp(weights.sum(dim=-2), min=1.0)
    return (features * weights).sum(dim=-2) / denom


@dataclass
class MINDRoundBundle:
    article_features: torch.Tensor
    candidate_ids: torch.LongTensor
    candidate_mask: torch.BoolTensor
    labels: torch.FloatTensor
    logged_actions: torch.LongTensor
    logged_rewards: torch.FloatTensor
    history_ids: torch.LongTensor
    history_mask: torch.BoolTensor
    timestamps: torch.FloatTensor
    impression_ids: torch.LongTensor
    news_id_to_index: dict[str, int]
    feature_dim: int
    max_candidates: int
    max_history: int
    split_name: str
    source_zip: str
    user_indices: torch.LongTensor | None = None
    user_id_to_index: dict[str, int] | None = None
    candidate_mode: str = "sampled"

    @property
    def num_rounds(self) -> int:
        return int(self.candidate_ids.shape[0])

    def round_dict(self, idx: int) -> dict[str, torch.Tensor]:
        hist_ids = self.history_ids[idx]
        hist_mask = self.history_mask[idx]
        hist_feat = self.article_features[hist_ids]
        user_ctx = _masked_mean(hist_feat, hist_mask)

        cand_ids = self.candidate_ids[idx]
        cand_feat = self.article_features[cand_ids]
        return {
            "user_context": user_ctx.float(),
            "candidate_features": cand_feat.float(),
            "candidate_mask": self.candidate_mask[idx],
            "labels": self.labels[idx].float(),
            "logged_action": self.logged_actions[idx].long(),
            "logged_reward": self.logged_rewards[idx].float(),
            "timestamp": self.timestamps[idx].float(),
            "impression_id": self.impression_ids[idx].long(),
        }


class MINDWindowDataset(Dataset):
    def __init__(self, bundle: MINDRoundBundle, seq_len: int, stride: int | None = None):
        if seq_len < 1:
            raise ValueError("seq_len must be >= 1")
        self.bundle = bundle
        self.seq_len = int(seq_len)
        self.stride = int(stride) if stride is not None else int(seq_len)
        if self.bundle.num_rounds < self.seq_len:
            self.starts: list[int] = []
        else:
            self.starts = list(range(0, self.bundle.num_rounds - self.seq_len + 1, self.stride))

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        start = self.starts[idx]
        items = [self.bundle.round_dict(i) for i in range(start, start + self.seq_len)]
        return {key: torch.stack([item[key] for item in items], dim=0) for key in items[0]}


class MINDRoundDataset(Dataset):
    def __init__(self, bundle: MINDRoundBundle, start: int = 0, stop: int | None = None):
        stop = bundle.num_rounds if stop is None else min(int(stop), bundle.num_rounds)
        start = max(0, int(start))
        if stop < start:
            stop = start
        self.bundle = bundle
        self.indices = list(range(start, stop))

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return self.bundle.round_dict(self.indices[idx])


def _load_utils(utils_zip_path: str | Path) -> tuple[np.ndarray, dict[str, int], dict[str, int], dict[str, int]]:
    with zipfile.ZipFile(utils_zip_path) as zf:
        with zf.open("embedding.npy") as f:
            embedding = np.load(f).astype(np.float32)
        with zf.open("word_dict.pkl") as f:
            word_dict = pickle.load(f)
        with zf.open("vert_dict.pkl") as f:
            vert_dict = pickle.load(f)
        with zf.open("subvert_dict.pkl") as f:
            subvert_dict = pickle.load(f)
    return embedding, word_dict, vert_dict, subvert_dict


def _text_embedding(
    text: str,
    embedding: np.ndarray,
    word_dict: dict[str, int],
    max_tokens: int,
) -> np.ndarray:
    tokens = _tokenize(text, max_tokens=max_tokens)
    indices = [word_dict[token] for token in tokens if token in word_dict]
    if not indices:
        return np.zeros((embedding.shape[1],), dtype=np.float32)
    return embedding[indices].mean(axis=0).astype(np.float32, copy=False)


def _category_onehot(name: str, mapping: dict[str, int]) -> np.ndarray:
    vec = np.zeros((len(mapping),), dtype=np.float32)
    idx = mapping.get(name)
    if idx is not None and idx > 0:
        vec[int(idx) - 1] = 1.0
    return vec


def _as_path_list(paths: str | Path | Iterable[str | Path]) -> list[Path]:
    if isinstance(paths, (str, Path)):
        return [Path(paths)]
    return [Path(path) for path in paths]


def _build_article_registry(
    mind_zip_path: str | Path | Iterable[str | Path],
    utils_zip_path: str | Path,
    max_title_tokens: int = 16,
    max_abstract_tokens: int = 32,
) -> tuple[torch.Tensor, dict[str, int]]:
    embedding, word_dict, vert_dict, subvert_dict = _load_utils(utils_zip_path)
    feature_rows = [np.zeros((embedding.shape[1] + len(vert_dict) + len(subvert_dict),), dtype=np.float32)]
    news_id_to_index = {"__PAD__": PAD_ARTICLE_ID}

    for zip_path in _as_path_list(mind_zip_path):
        with zipfile.ZipFile(zip_path) as zf:
            with zf.open("news.tsv") as f:
                for raw in f:
                    line = raw.decode("utf-8").rstrip("\n")
                    if not line:
                        continue
                    parts = line.split("\t")
                    if len(parts) < 8:
                        continue
                    news_id, category, subcategory, title, abstract = parts[:5]
                    if news_id in news_id_to_index:
                        continue
                    title_vec = _text_embedding(title, embedding, word_dict, max_title_tokens)
                    abstract_vec = _text_embedding(abstract, embedding, word_dict, max_abstract_tokens)
                    cat_vec = _category_onehot(category, vert_dict)
                    subcat_vec = _category_onehot(subcategory, subvert_dict)
                    text_vec = 0.5 * (title_vec + abstract_vec)
                    feature = np.concatenate([text_vec, cat_vec, subcat_vec], axis=0)
                    news_id_to_index[news_id] = len(feature_rows)
                    feature_rows.append(feature.astype(np.float32, copy=False))

    feature_matrix = torch.from_numpy(np.stack(feature_rows, axis=0)).float()
    return feature_matrix, news_id_to_index


def _pick_candidate_subset(
    candidates: list[tuple[str, int]],
    max_candidates: int,
    rng: np.random.Generator,
) -> list[tuple[str, int]]:
    if len(candidates) <= max_candidates:
        return list(candidates)

    pos_idx = [idx for idx, (_, label) in enumerate(candidates) if int(label) == 1]

    if pos_idx:
        keep_idx = [pos_idx[int(rng.integers(len(pos_idx)))]]
        remaining_idx = [idx for idx in range(len(candidates)) if idx not in keep_idx]
        need = max_candidates - 1
        sampled = rng.choice(remaining_idx, size=need, replace=False)
        selected_idx = np.sort(np.asarray(keep_idx + sampled.tolist(), dtype=int))
    else:
        selected_idx = np.sort(rng.choice(len(candidates), size=max_candidates, replace=False))

    return [candidates[int(i)] for i in selected_idx]


def _parse_impressions(raw: str) -> list[tuple[str, int]]:
    parsed: list[tuple[str, int]] = []
    for token in raw.split():
        if "-" not in token:
            continue
        news_id, label = token.rsplit("-", 1)
        try:
            parsed.append((news_id, int(label)))
        except ValueError:
            continue
    return parsed


def _sample_user_ids(
    mind_zip_paths: list[Path],
    sample_user_count: int | None,
    seed: int,
) -> set[str] | None:
    if sample_user_count is None or int(sample_user_count) <= 0:
        return None

    user_ids: set[str] = set()
    for zip_path in mind_zip_paths:
        with zipfile.ZipFile(zip_path) as zf:
            with zf.open("behaviors.tsv") as f:
                for raw in f:
                    line = raw.decode("utf-8").rstrip("\n")
                    if not line:
                        continue
                    parts = line.split("\t")
                    if len(parts) == 5:
                        user_ids.add(parts[1])

    sorted_users = np.asarray(sorted(user_ids), dtype=object)
    if int(sample_user_count) >= int(sorted_users.size):
        return set(str(user_id) for user_id in sorted_users.tolist())
    rng = np.random.default_rng(seed)
    selected = rng.choice(sorted_users, size=int(sample_user_count), replace=False)
    return set(str(user_id) for user_id in selected.tolist())


def _history_to_indices(
    raw_history: str,
    news_id_to_index: dict[str, int],
    max_history: int,
) -> tuple[list[int], list[bool]]:
    history_tokens = raw_history.split()[-max_history:]
    indices = [news_id_to_index.get(token, PAD_ARTICLE_ID) for token in history_tokens]
    mask = [idx != PAD_ARTICLE_ID for idx in indices]
    if len(indices) < max_history:
        pad = max_history - len(indices)
        indices.extend([PAD_ARTICLE_ID] * pad)
        mask.extend([False] * pad)
    return indices, mask


def build_mind_bandit_bundle(
    mind_zip_path: str | Path | Iterable[str | Path],
    utils_zip_path: str | Path,
    cache_dir: str | Path | None = None,
    split_name: str | None = None,
    max_candidates: int | None = 10,
    max_history: int = 20,
    max_rounds: int | None = None,
    seed: int = 7,
    sample_user_count: int | None = None,
    sample_user_seed: int | None = None,
) -> MINDRoundBundle:
    mind_zip_paths = _as_path_list(mind_zip_path)
    source_zip = "+".join(str(path) for path in mind_zip_paths)
    utils_zip_path = str(utils_zip_path)
    split_name = split_name or "+".join(path.stem for path in mind_zip_paths)
    candidate_cap = None if max_candidates is None or int(max_candidates) <= 0 else int(max_candidates)
    candidate_mode = "raw" if candidate_cap is None else "sampled"

    cache_path: Path | None = None
    if cache_dir is not None:
        cache_root = Path(cache_dir)
        cache_root.mkdir(parents=True, exist_ok=True)
        k_tag = "all" if candidate_cap is None else str(candidate_cap)
        user_tag = f"U{sample_user_count or 'all'}_US{sample_user_seed if sample_user_seed is not None else seed}"
        cache_name = f"{split_name}_K{k_tag}_H{max_history}_R{max_rounds or 'all'}_S{seed}_{user_tag}.pt"
        cache_path = cache_root / cache_name
        if cache_path.exists():
            payload = torch.load(cache_path, map_location="cpu", weights_only=False)
            payload.setdefault("user_indices", None)
            payload.setdefault("user_id_to_index", None)
            payload.setdefault("candidate_mode", "raw" if payload.get("max_candidates", 0) <= 0 else "sampled")
            return MINDRoundBundle(**payload)

    article_features, news_id_to_index = _build_article_registry(mind_zip_paths, utils_zip_path)
    rng = np.random.default_rng(seed)
    selected_user_ids = _sample_user_ids(
        mind_zip_paths,
        sample_user_count=sample_user_count,
        seed=int(sample_user_seed if sample_user_seed is not None else seed),
    )
    user_id_to_index: dict[str, int] = {}
    records: list[dict[str, Any]] = []

    for zip_path in mind_zip_paths:
        with zipfile.ZipFile(zip_path) as zf:
            with zf.open("behaviors.tsv") as f:
                for raw in f:
                    line = raw.decode("utf-8").rstrip("\n")
                    if not line:
                        continue
                    parts = line.split("\t")
                    if len(parts) != 5:
                        continue
                    impression_id, user_id, time_str, history_raw, impressions_raw = parts
                    if selected_user_ids is not None and user_id not in selected_user_ids:
                        continue
                    candidates = _parse_impressions(impressions_raw)
                    if not candidates:
                        continue
                    subset = (
                        list(candidates)
                        if candidate_cap is None
                        else _pick_candidate_subset(candidates, max_candidates=candidate_cap, rng=rng)
                    )
                    history_ids, history_mask = _history_to_indices(
                        raw_history=history_raw,
                        news_id_to_index=news_id_to_index,
                        max_history=max_history,
                    )

                    cand_ids = [news_id_to_index.get(news_id, PAD_ARTICLE_ID) for news_id, _ in subset]
                    labels = [float(label) for _, label in subset]
                    cand_mask = [cand_id != PAD_ARTICLE_ID for cand_id in cand_ids]

                    valid_idx = [idx for idx, valid in enumerate(cand_mask) if valid]
                    if not valid_idx:
                        continue

                    if user_id not in user_id_to_index:
                        user_id_to_index[user_id] = len(user_id_to_index)
                    logged_action = int(rng.choice(valid_idx))
                    logged_reward = float(labels[logged_action])
                    records.append(
                        {
                            "timestamp": float(_parse_time(time_str)),
                            "impression_id": int(impression_id),
                            "user_index": int(user_id_to_index[user_id]),
                            "history_ids": history_ids,
                            "history_mask": history_mask,
                            "candidate_ids": cand_ids,
                            "candidate_mask": cand_mask,
                            "labels": labels,
                            "logged_action": logged_action,
                            "logged_reward": logged_reward,
                        }
                    )

    records.sort(key=lambda row: (row["timestamp"], row["impression_id"]))
    if max_rounds is not None:
        records = records[: int(max_rounds)]

    if not records:
        raise RuntimeError(f"no valid rounds extracted from {source_zip}")

    final_max_candidates = int(candidate_cap or max(len(row["candidate_ids"]) for row in records))
    for row in records:
        if len(row["candidate_ids"]) > final_max_candidates:
            raise RuntimeError("internal error: candidate row exceeds final_max_candidates")
        pad = final_max_candidates - len(row["candidate_ids"])
        if pad > 0:
            row["candidate_ids"].extend([PAD_ARTICLE_ID] * pad)
            row["candidate_mask"].extend([False] * pad)
            row["labels"].extend([0.0] * pad)

    candidate_ids = torch.tensor([row["candidate_ids"] for row in records], dtype=torch.long)
    candidate_mask = torch.tensor([row["candidate_mask"] for row in records], dtype=torch.bool)
    labels = torch.tensor([row["labels"] for row in records], dtype=torch.float32)
    logged_actions = torch.tensor([row["logged_action"] for row in records], dtype=torch.long)
    logged_rewards = torch.tensor([row["logged_reward"] for row in records], dtype=torch.float32)
    history_ids = torch.tensor([row["history_ids"] for row in records], dtype=torch.long)
    history_mask = torch.tensor([row["history_mask"] for row in records], dtype=torch.bool)
    timestamps = torch.tensor([row["timestamp"] for row in records], dtype=torch.float32)
    impression_ids = torch.tensor([row["impression_id"] for row in records], dtype=torch.long)
    user_indices = torch.tensor([row["user_index"] for row in records], dtype=torch.long)

    payload = {
        "article_features": article_features.float(),
        "candidate_ids": candidate_ids,
        "candidate_mask": candidate_mask,
        "labels": labels,
        "logged_actions": logged_actions,
        "logged_rewards": logged_rewards,
        "history_ids": history_ids,
        "history_mask": history_mask,
        "timestamps": timestamps,
        "impression_ids": impression_ids,
        "user_indices": user_indices,
        "user_id_to_index": user_id_to_index,
        "news_id_to_index": news_id_to_index,
        "feature_dim": int(article_features.shape[1]),
        "max_candidates": int(final_max_candidates),
        "max_history": int(max_history),
        "split_name": split_name,
        "source_zip": source_zip,
        "candidate_mode": candidate_mode,
    }
    bundle = MINDRoundBundle(**payload)

    if cache_path is not None:
        torch.save(payload, cache_path)
    return bundle


def bundle_summary(bundle: MINDRoundBundle) -> dict[str, Any]:
    labels = bundle.labels[bundle.candidate_mask]
    clicked_rate = float(labels.mean().item()) if labels.numel() > 0 else math.nan
    positive_round_rate = float((bundle.labels.max(dim=1).values > 0).float().mean().item())
    history_len = bundle.history_mask.sum(dim=1).float().mean().item()
    candidate_len = bundle.candidate_mask.sum(dim=1).float().mean().item()
    return {
        "split_name": bundle.split_name,
        "num_rounds": bundle.num_rounds,
        "num_articles": int(bundle.article_features.shape[0] - 1),
        "feature_dim": int(bundle.feature_dim),
        "avg_history_len": float(history_len),
        "avg_candidate_len": float(candidate_len),
        "clicked_rate": clicked_rate,
        "positive_round_rate": positive_round_rate,
        "max_candidates": int(bundle.max_candidates),
        "max_history": int(bundle.max_history),
        "candidate_mode": str(bundle.candidate_mode),
        "num_users": int(len(bundle.user_id_to_index or {})) if bundle.user_id_to_index is not None else None,
    }
