"""A recurrent network that reads the raw event sequence."""

from collections import Counter
from typing import Self

import numpy as np
import torch
from torch import nn

from ltot.config import SequenceSettings
from ltot.features.dataset import Dataset

PADDING, UNKNOWN = 0, 1
AGE_EDGES = np.array([0, 1, 7, 14, 30, 60, 90, 180, 365, 730])
STATIC_COLUMNS = ["idx_supply", "idx_mme_per_day", "idx_quantity", "idx_extended_release"]

Inputs = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def _device() -> torch.device:
    # Apple's GPU backend is deliberately skipped: it ran this small GRU about 9x slower.
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class _Network(nn.Module):
    def __init__(self, vocabulary_size: int, settings: SequenceSettings) -> None:
        super().__init__()
        width, hidden = settings.embedding_dim, settings.hidden_dim
        self.code = nn.Embedding(vocabulary_size, width, padding_idx=PADDING)
        self.age = nn.Embedding(len(AGE_EDGES) + 1, width, padding_idx=PADDING)
        self.gru = nn.GRU(width, hidden, batch_first=True)
        self.dropout = nn.Dropout(settings.dropout)
        self.head = nn.Sequential(
            nn.Linear(2 * hidden + len(STATIC_COLUMNS), 64),
            nn.ReLU(),
            nn.Dropout(settings.dropout),
            nn.Linear(64, 1),
        )

    def forward(
        self, codes: torch.Tensor, ages: torch.Tensor, static: torch.Tensor
    ) -> torch.Tensor:
        # Padding is on the left, so the final state always belongs to the latest event.
        states, _ = self.gru(self.dropout(self.code(codes) + self.age(ages)))
        pooled = states.masked_fill(codes.eq(PADDING).unsqueeze(-1), -1e4).amax(dim=1)
        return self.head(torch.cat([states[:, -1], pooled, static], dim=1)).squeeze(1)


class RecurrentModel:
    """GRU over event codes and their ages, joined with the anchor fill's key numbers."""

    def __init__(self, settings: SequenceSettings, seed: int) -> None:
        self.settings = settings
        self.seed = seed

    def fit(self, data: Dataset, weight: np.ndarray) -> Self:
        """Train for a fixed number of epochs."""
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        counts = Counter(code for codes in data.sequences["codes"] for code in set(codes))
        kept = [c for c, n in counts.items() if n >= self.settings.min_token_count]
        self.vocabulary_ = {code: i for i, code in enumerate(sorted(kept), start=2)}
        static = self._raw_static(data)
        self.center_, self.scale_ = static.mean(0), static.std(0) + 1e-6

        device = _device()
        network = _Network(len(self.vocabulary_) + 2, self.settings).to(device)
        optimiser = torch.optim.AdamW(
            network.parameters(), lr=self.settings.learning_rate, weight_decay=0.01
        )
        loss = nn.BCEWithLogitsLoss(reduction="none")
        inputs = self._encode(data)
        target = torch.tensor(data.y, dtype=torch.float32)
        row_weight = torch.tensor(weight, dtype=torch.float32)
        network.train()
        for _ in range(self.settings.epochs):
            order = rng.permutation(len(data))
            for start in range(0, len(order), self.settings.batch_size):
                rows = order[start : start + self.settings.batch_size]
                optimiser.zero_grad()
                logits = network(*self._batch(inputs, rows, device))
                (
                    loss(logits, target[rows].to(device)) * row_weight[rows].to(device)
                ).mean().backward()
                nn.utils.clip_grad_norm_(network.parameters(), 1.0)
                optimiser.step()
        self.network_ = network.cpu().eval()  # stored on CPU so it loads anywhere
        return self

    @torch.no_grad()
    def predict(self, data: Dataset) -> np.ndarray:
        """Return the probability of LTOT."""
        device = _device()
        network = self.network_.to(device)
        inputs = self._encode(data)
        batches = np.array_split(np.arange(len(data)), max(1, len(data) // 512))
        logits = [network(*self._batch(inputs, rows, device)).cpu() for rows in batches]
        self.network_ = network.cpu()
        return torch.sigmoid(torch.cat(logits)).numpy().astype(float)

    @staticmethod
    def _raw_static(data: Dataset) -> np.ndarray:
        return np.log1p(data.tabular[STATIC_COLUMNS].fillna(0).to_numpy(float))

    def _encode(self, data: Dataset) -> Inputs:
        # A fixed length keeps tensor shapes constant, so the GPU compiles each step only once.
        length = self.settings.max_events
        codes = np.full((len(data), length), PADDING)
        ages = np.full((len(data), length), PADDING)
        rows = zip(data.sequences["codes"], data.sequences["ages"], strict=True)
        for i, (row_codes, row_ages) in enumerate(rows):
            kept = [self.vocabulary_.get(c, UNKNOWN) for c in row_codes[-length:]]
            if kept:
                codes[i, -len(kept) :] = kept
                ages[i, -len(kept) :] = np.digitize(row_ages[-length:], AGE_EDGES)
        static = (self._raw_static(data) - self.center_) / self.scale_
        return torch.tensor(codes), torch.tensor(ages), torch.tensor(static, dtype=torch.float32)

    @staticmethod
    def _batch(inputs: Inputs, rows: np.ndarray, device: torch.device) -> Inputs:
        codes, ages, static = (part[rows].to(device) for part in inputs)
        return codes, ages, static
