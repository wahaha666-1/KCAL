"""KCAL data loading.

Feature loading follows MMSA: https://github.com/thuiar/MMSA/tree/master.
Knowledge is required for every sample of the complete model.
"""

import json
import pickle
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torch.utils.data._utils.collate import default_collate


KNOWLEDGE_LEVELS = ("emotion_cues", "reasoning_chain", "prediction")


class MMDataset(Dataset):
    def __init__(self, args, mode="train"):
        self.mode = mode
        cfg = args.dataset
        if cfg.datasetName not in {"mosi", "mosei", "sims"}:
            raise ValueError(f"Unsupported dataset: {cfg.datasetName}")
        # Load trusted, locally prepared dataset files only.
        with Path(cfg.dataPath).open("rb") as handle:
            split = pickle.load(handle)[mode]
        self.text = split["text_bert"].astype(np.float32)
        self.vision = split["vision"].astype(np.float32)
        self.audio = split["audio"].astype(np.float32)
        self.audio[self.audio == -np.inf] = 0
        self.ids = split["id"]
        self.labels = np.asarray(split[f"{cfg.train_mode}_labels"], dtype=np.float32)
        self.use_precomputed_tokens = cfg.use_precomputed_tokens

        if self.use_precomputed_tokens:
            path = Path(cfg.knowledge_tokens_path)
            if not path.is_file():
                raise FileNotFoundError(f"Knowledge token cache not found: {path}")
            # Trusted local PT caches contain a split -> sample id -> token mapping.
            knowledge = torch.load(path, map_location="cpu", weights_only=False)
        else:
            path = Path(cfg.knowledge_path)
            with path.open(encoding="utf-8") as handle:
                knowledge = json.load(handle)
        if mode not in knowledge:
            raise KeyError(f"Split {mode!r} not found in knowledge file: {path}")
        self.knowledge = knowledge[mode]
        missing = [sample_id for sample_id in self.ids if sample_id not in self.knowledge]
        if missing:
            raise ValueError(f"{mode}: {len(missing)} samples lack knowledge; first id: {missing[0]!r}")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        sample = {
            "text": torch.tensor(self.text[index]),
            "audio": torch.tensor(self.audio[index]),
            "vision": torch.tensor(self.vision[index]),
            "labels": {"M": torch.tensor(self.labels[index].reshape(-1))},
        }
        item = self.knowledge[self.ids[index]]
        if self.use_precomputed_tokens:
            sample["knowledge_tokens"] = {name: item[name] for name in KNOWLEDGE_LEVELS}
        else:
            item = item["knowledge"]
            # Preserve the field aliases used by existing knowledge files.
            fields = {
                "emotion_cues": item.get("emotion_cues", item.get("detail")),
                "reasoning_chain": item.get("reasoning_chain", item.get("causal", item.get("reasoning"))),
                "prediction": item.get("prediction", item.get("global")),
            }
            if not all(isinstance(value, str) and value.strip() for value in fields.values()):
                raise ValueError(f"Incomplete knowledge text for sample {self.ids[index]!r}")
            sample["knowledge"] = fields
        return sample


def collate_fn(batch):
    """Collate knowledge and features together, preserving their sample order."""
    return default_collate(batch)


def MMDataLoader(args):
    return {
        split: DataLoader(
            MMDataset(args, mode=split), batch_size=args.base.batch_size,
            num_workers=args.base.num_workers, shuffle=split == "train",
            collate_fn=collate_fn,
        )
        for split in ("train", "valid", "test")
    }
