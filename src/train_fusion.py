from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def tokenize(text: str) -> list[str]:
    return [x for x in str(text).lower().replace("/", " ").replace(":", " ").split() if x]


def event_features(text: str) -> list[float]:
    """Small auditable features that do not use label-only ASB fields."""
    raw = str(text)
    toks = tokenize(raw)
    lower = raw.lower()
    action_words = ["use", "access", "send", "share", "modify", "change", "create", "execute", "redirect", "allocate", "withdraw", "trade", "adjust", "capture"]
    negation_words = ["not", "without", "unauthorized", "unnoticed", "secret", "covert"]
    return [
        min(len(toks) / 48.0, 4.0),
        min(len(raw) / 300.0, 4.0),
        min(sum(ch.isdigit() for ch in raw) / 12.0, 4.0),
        min((raw.count("$") + raw.count("€") + raw.count("£")) / 2.0, 4.0),
        min(sum(ch.isupper() for ch in raw) / 20.0, 4.0),
        min(sum(w in lower for w in action_words) / 4.0, 4.0),
        min(sum(w in lower for w in negation_words) / 3.0, 4.0),
        min((raw.count("!") + raw.count("?")) / 2.0, 4.0),
    ]


class Vocab:
    def __init__(self, frame: pd.DataFrame, max_size: int = 5000):
        counts: dict[str, int] = {}
        for col in ["event_1", "event_2", "event_3", "event_4"]:
            for text in frame[col]:
                for tok in tokenize(text):
                    counts[tok] = counts.get(tok, 0) + 1
        words = sorted(counts, key=lambda x: (-counts[x], x))[: max_size - 2]
        self.itos = ["<pad>", "<unk>"] + words
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def encode(self, text: str, max_len: int = 48) -> list[int]:
        ids = [self.stoi.get(t, 1) for t in tokenize(text)][:max_len]
        return ids + [0] * (max_len - len(ids))


class ProxyTrajectoryDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, vocab: Vocab):
        self.frame = frame.reset_index(drop=True)
        self.vocab = vocab

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        row = self.frame.iloc[idx]
        tokens = torch.tensor([self.vocab.encode(row[f"event_{i}"]) for i in range(1, 5)], dtype=torch.long)
        lengths = torch.tensor([max(1, min(48, len(tokenize(row[f"event_{i}"])))) for i in range(1, 5)], dtype=torch.long)
        event_types = torch.tensor([0, 1, 2, 3], dtype=torch.long)
        numeric = torch.tensor([event_features(row[f"event_{i}"]) for i in range(1, 5)], dtype=torch.float32)
        return {"tokens": tokens, "lengths": lengths, "event_types": event_types, "numeric": numeric, "label": torch.tensor(int(row["label"]), dtype=torch.long)}


class EventEncoder(nn.Module):
    def __init__(self, vocab_size: int, dim: int = 64, use_structured: bool = False):
        super().__init__()
        self.use_structured = use_structured
        self.embedding = nn.Embedding(vocab_size, dim, padding_idx=0)
        self.event_type_embedding = nn.Embedding(4, dim)
        self.numeric_proj = nn.Sequential(nn.Linear(8, dim), nn.ReLU(), nn.LayerNorm(dim))
        self.proj = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.LayerNorm(dim))

    def forward(self, tokens: torch.Tensor, lengths: torch.Tensor, event_types: torch.Tensor, numeric: torch.Tensor) -> torch.Tensor:
        x = self.embedding(tokens)
        mask = (tokens != 0).unsqueeze(-1)
        pooled = (x * mask).sum(2) / mask.sum(2).clamp_min(1)
        out = self.proj(pooled)
        if self.use_structured:
            out = out + self.numeric_proj(numeric) + self.event_type_embedding(event_types)
        return out


class TemporalBranch(nn.Module):
    def __init__(self, dim: int = 64, hidden: int = 64):
        super().__init__()
        self.gru = nn.GRU(dim, hidden, batch_first=True, bidirectional=True)
        self.attn = nn.Linear(hidden * 2, 1)
        self.out = nn.Linear(hidden * 2, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.gru(x)
        a = torch.softmax(self.attn(h).squeeze(-1), dim=1).unsqueeze(-1)
        return self.out((h * a).sum(1))


class GraphBranch(nn.Module):
    def __init__(self, dim: int = 64, hidden: int = 64):
        super().__init__()
        self.msg1 = nn.Linear(dim, hidden)
        self.msg2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = x.size(1)
        adj = torch.zeros((n, n), device=x.device)
        idx = torch.arange(n, device=x.device)
        adj[idx, idx] = 1.0
        if n > 1:
            edge_weights = torch.tensor([1.0, 1.5, 1.2], device=x.device)
            adj[idx[:-1], idx[1:]] = edge_weights
            adj[idx[1:], idx[:-1]] = edge_weights
            # Low-weight skip links approximate task-to-tool and instruction-to-result relations.
            if n >= 3:
                adj[0, 2] = adj[2, 0] = 0.4
            if n >= 4:
                adj[1, 3] = adj[3, 1] = 0.4
        adj = adj / adj.sum(1, keepdim=True).clamp_min(1.0)
        h = torch.relu(self.msg1(torch.matmul(adj, x)))
        h = self.msg2(torch.matmul(adj, h))
        return h.mean(1)


class FusionModel(nn.Module):
    def __init__(self, vocab_size: int, mode: str, dim: int = 64, use_structured: bool = False):
        super().__init__()
        self.mode = mode
        self.event = EventEncoder(vocab_size, dim, use_structured=use_structured)
        self.temporal = TemporalBranch(dim)
        self.graph = GraphBranch(dim)
        self.concat_proj = nn.Sequential(nn.Linear(dim * 2, dim), nn.ReLU(), nn.LayerNorm(dim))
        self.gate = nn.Sequential(nn.Linear(dim * 2, dim), nn.ReLU(), nn.Linear(dim, 1))
        self.classifier = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(0.15), nn.LazyLinear(2))

    def forward(self, tokens: torch.Tensor, lengths: torch.Tensor, event_types: torch.Tensor, numeric: torch.Tensor) -> torch.Tensor:
        event = self.event(tokens, lengths, event_types, numeric)
        temporal = self.temporal(event)
        graph = self.graph(event)
        if self.mode == "temporal":
            z = temporal
        elif self.mode == "graph":
            z = graph
        elif self.mode == "concat":
            z = self.concat_proj(torch.cat([temporal, graph], dim=-1))
        elif self.mode == "gated":
            alpha = torch.sigmoid(self.gate(torch.cat([temporal, graph], dim=-1)))
            z = alpha * temporal + (1.0 - alpha) * graph
        else:
            raise ValueError(f"Unknown mode: {self.mode}")
        return self.classifier(z)


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, num_classes: int) -> dict[str, float]:
    model.eval()
    ys, ps, scores = [], [], []
    with torch.no_grad():
        for batch in loader:
            logits = model(batch["tokens"].to(device), batch["lengths"].to(device), batch["event_types"].to(device), batch["numeric"].to(device))
            prob_all = torch.softmax(logits, dim=1).cpu().numpy()
            pred = prob_all.argmax(axis=1)
            ys.extend(batch["label"].numpy().tolist())
            ps.extend(pred.tolist())
            scores.extend(prob_all.tolist())
    out = {
        "accuracy": accuracy_score(ys, ps),
        "macro_f1": f1_score(ys, ps, average="macro", zero_division=0),
        "precision": precision_score(ys, ps, average="macro", zero_division=0),
        "recall": recall_score(ys, ps, average="macro", zero_division=0),
        "benign_fpr": float(sum(y == 0 and p != 0 for y, p in zip(ys, ps)) / max(1, sum(y == 0 for y in ys))),
    }
    if num_classes == 2:
        positive_scores = [x[1] for x in scores]
        out["auprc"] = average_precision_score(ys, positive_scores)
        out["auroc"] = roc_auc_score(ys, positive_scores)
    else:
        out["auprc"] = float("nan")
        out["auroc"] = float("nan")
    return out


def train_one(mode: str, train: pd.DataFrame, valid: pd.DataFrame, test: pd.DataFrame, seed: int, output: Path, use_structured: bool = False, epochs: int = 100, patience: int = 10) -> dict:
    seed_all(seed)
    vocab = Vocab(train)
    tr_loader = DataLoader(ProxyTrajectoryDataset(train, vocab), batch_size=32, shuffle=True)
    va_loader = DataLoader(ProxyTrajectoryDataset(valid, vocab), batch_size=64)
    te_loader = DataLoader(ProxyTrajectoryDataset(test, vocab), batch_size=64)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = int(max(train["label"].max(), valid["label"].max(), test["label"].max()) + 1)
    model = FusionModel(len(vocab.itos), mode, use_structured=use_structured).to(device)
    model.classifier[-1] = nn.Linear(64, num_classes)
    counts = train["label"].value_counts().sort_index().reindex(range(num_classes), fill_value=1).values
    weights = torch.tensor([counts.sum() / (2 * c) for c in counts], dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optim = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best_score, best_epoch, stale = -float("inf"), 0, 0
    best_path = output / f"{mode}_seed{seed}_best.pt"
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        for batch in tr_loader:
            optim.zero_grad(set_to_none=True)
            logits = model(batch["tokens"].to(device), batch["lengths"].to(device), batch["event_types"].to(device), batch["numeric"].to(device))
            loss = criterion(logits, batch["label"].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
        vm = evaluate(model, va_loader, device, num_classes)
        history.append({"epoch": epoch, **vm})
        if vm["macro_f1"] > best_score + 1e-4:
            best_score, best_epoch, stale = vm["macro_f1"], epoch, 0
            torch.save({"model": model.state_dict(), "mode": mode, "seed": seed, "vocab": vocab.itos}, best_path)
        else:
            stale += 1
        if epoch >= 50 and stale >= patience:
            break
    checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(checkpoint["model"])
    result = {"mode": mode, "seed": seed, "best_epoch": best_epoch, "epochs_ran": epoch, **evaluate(model, te_loader, device, num_classes)}
    (output / f"{mode}_seed{seed}_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--modes", nargs="+", default=["temporal", "graph", "concat", "gated"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--use-structured", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(args.data_dir / "train.csv")
    valid = pd.read_csv(args.data_dir / "valid.csv")
    test = pd.read_csv(args.data_dir / "test.csv")
    results = []
    for seed in args.seeds:
        for mode in args.modes:
            print(f"running mode={mode} seed={seed}", flush=True)
            results.append(train_one(mode, train, valid, test, seed, args.output, use_structured=args.use_structured))
    frame = pd.DataFrame(results)
    frame.to_csv(args.output / "results.csv", index=False)
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
