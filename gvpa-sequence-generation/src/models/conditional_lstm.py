"""Taxonomic-lineage conditioning on the existing protein LSTM backbone."""
from __future__ import annotations

import torch
from torch import nn

from src.models.lstm import LSTMGenerator


class ConditionalLSTMGenerator(LSTMGenerator):
    def __init__(self, *args, n_conditions=3, **kwargs):
        super().__init__(*args, **kwargs)
        self.condition_embedding = nn.Embedding(n_conditions, self.embedding.embedding_dim)
        # All arms start with exactly the same unconditional backbone behavior.
        nn.init.zeros_(self.condition_embedding.weight)

    def forward(self, input_ids, conditions):
        if conditions.ndim != 1 or len(conditions) != len(input_ids):
            raise ValueError("One condition ID is required per sequence")
        if bool(((conditions < 0) | (conditions >= self.condition_embedding.num_embeddings)).any()):
            raise ValueError("Invalid condition ID")
        embedded = self.embedding(input_ids) + self.condition_embedding(conditions)[:, None, :]
        hidden, _ = self.lstm(embedded)
        return self.output(hidden)

    @torch.no_grad()
    def generate_conditioned(self, conditions, length=72, temperature=1.0, seed=42):
        if length < 1 or temperature <= 0:
            raise ValueError("Length and temperature must be positive")
        self.eval()
        device = next(self.parameters()).device
        conditions = torch.as_tensor(conditions, device=device, dtype=torch.long)
        if conditions.ndim != 1 or not len(conditions):
            raise ValueError("Conditions must be a nonempty vector")
        if bool(((conditions < 0) | (conditions >= self.condition_embedding.num_embeddings)).any()):
            raise ValueError("Invalid condition ID")
        random = torch.Generator(device=device).manual_seed(seed)
        current = torch.full((len(conditions), 1), self.bos_id, device=device, dtype=torch.long)
        condition_vector = self.condition_embedding(conditions)[:, None, :]
        state = None
        result = []
        for _ in range(length):
            hidden, state = self.lstm(self.embedding(current) + condition_vector, state)
            logits = self.output(hidden[:, -1]) / temperature
            for token in [self.pad_id, self.bos_id, self.eos_id, self.unk_id]:
                if token is not None:
                    logits[:, token] = -torch.inf
            current = torch.multinomial(torch.softmax(logits, dim=-1), 1, generator=random)
            result.append(current[:, 0])
        return torch.stack(result, dim=1).cpu().tolist()
