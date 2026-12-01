from __future__ import annotations

import torch
from torch import nn


class SequenceVAE(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        pad_id: int,
        bos_id: int,
        eos_id: int,
        embedding_dim: int = 64,
        hidden_dim: int = 128,
        latent_dim: int = 32,
        unk_id: int | None = None,
        encoder_mode: str = "packed",
    ):
        super().__init__()
        if encoder_mode not in {"packed", "legacy_padded"}:
            raise ValueError("encoder_mode must be packed or legacy_padded")
        self.pad_id = pad_id
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.unk_id = unk_id
        self.encoder_mode = encoder_mode
        self.latent_dim = latent_dim
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_id)
        self.encoder = nn.GRU(embedding_dim, hidden_dim, batch_first=True)
        self.mu = nn.Linear(hidden_dim, latent_dim)
        self.logvar = nn.Linear(hidden_dim, latent_dim)
        self.latent_to_hidden = nn.Linear(latent_dim, hidden_dim)
        self.decoder = nn.GRU(embedding_dim + latent_dim, hidden_dim, batch_first=True)
        self.output = nn.Linear(hidden_dim, vocab_size)

    def encode(self, input_ids: torch.Tensor, lengths: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode real tokens, not the arbitrary amount of right padding.

        Length includes BOS (and EOS if supplied), not PAD. No parameter keys
        change, so historical state_dicts remain loadable. Loading old weights
        with the corrected encoder is NOT a substitute for retraining them.
        legacy_padded exists only for controlled historical comparisons.
        """
        if input_ids.ndim != 2 or not all(input_ids.shape):
            raise ValueError("input_ids must be a nonempty [batch, time] matrix")
        inferred = input_ids.ne(self.pad_id).sum(dim=1)
        if lengths is None:
            lengths = inferred
        else:
            lengths = torch.as_tensor(lengths, device=input_ids.device)
            if lengths.shape != (input_ids.shape[0],) or not torch.equal(lengths, inferred):
                raise ValueError("lengths must equal the number of non-PAD input tokens")
        if bool((lengths < 1).any()):
            raise ValueError("All-PAD inputs cannot be encoded")
        right_padding = torch.arange(input_ids.size(1), device=input_ids.device)[None, :] < lengths[:, None]
        if not torch.equal(right_padding, input_ids.ne(self.pad_id)):
            raise ValueError("Only suffix/right padding is supported")
        embedded = self.embedding(input_ids)
        if self.encoder_mode == "packed":
            packed = nn.utils.rnn.pack_padded_sequence(
                embedded, lengths.detach().to(device="cpu", dtype=torch.long),
                batch_first=True, enforce_sorted=False,
            )
            _, hidden = self.encoder(packed)
        else:
            _, hidden = self.encoder(embedded)
        hidden_last = hidden[-1]
        mu = self.mu(hidden_last)
        logvar = self.logvar(hidden_last)
        return mu, logvar

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        mu, logvar = self.encode(input_ids, lengths)
        z = self.reparameterize(mu, logvar)
        logits = self.decode_teacher_forced(input_ids, z)
        return {"logits": logits, "mu": mu, "logvar": logvar, "z": z}

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode_teacher_forced(self, input_ids: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(input_ids)
        z_steps = z.unsqueeze(1).expand(-1, input_ids.size(1), -1)
        initial_hidden = torch.tanh(self.latent_to_hidden(z)).unsqueeze(0)
        decoded, _ = self.decoder(torch.cat([embedded, z_steps], dim=-1), initial_hidden)
        return self.output(decoded)

    @torch.no_grad()
    def generate(
        self,
        num_sequences: int,
        max_len: int,
        latent_scale: float = 1.0,
        temperature: float = 1.0,
        device: str | torch.device | None = None,
        min_len: int = 1,
        target_lengths: torch.Tensor | None = None,
        latent_vectors: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
        sampling_uniforms: torch.Tensor | None = None,
        greedy: bool = False,
    ) -> list[list[int]]:
        """Generate with explicit latent/decoder randomness for diagnostics.

        target_lengths is an external decoding constraint, NOT learned length.
        sampling_uniforms implements common-random-number inverse-CDF draws;
        normal generation continues to use torch.multinomial.
        """
        if temperature <= 0 or num_sequences < 1 or not 1 <= min_len <= max_len:
            raise ValueError("Invalid temperature, count or length range")
        device = torch.device(device or next(self.parameters()).device)
        self.eval()
        if latent_vectors is None:
            z = torch.randn(num_sequences, self.latent_dim, device=device, generator=generator) * latent_scale
        else:
            z = latent_vectors.to(device=device, dtype=self.embedding.weight.dtype)
            if z.shape != (num_sequences, self.latent_dim) or not bool(torch.isfinite(z).all()):
                raise ValueError("latent_vectors must be finite [num_sequences, latent_dim]")
        if target_lengths is not None:
            target_lengths = torch.as_tensor(target_lengths, device=device)
            if target_lengths.shape != (num_sequences,) or bool(((target_lengths < min_len) | (target_lengths > max_len)).any()):
                raise ValueError("target_lengths must be within the declared length range")
            if not torch.equal(target_lengths, target_lengths.long()):
                raise ValueError("target_lengths must be integers")
            target_lengths = target_lengths.long()
        if sampling_uniforms is not None:
            sampling_uniforms = sampling_uniforms.to(device)
            if sampling_uniforms.shape != (max_len, num_sequences) or not bool(torch.isfinite(sampling_uniforms).all()) or bool(((sampling_uniforms < 0) | (sampling_uniforms >= 1)).any()):
                raise ValueError("sampling_uniforms must be [max_len, count] in [0,1)")
        hidden = torch.tanh(self.latent_to_hidden(z)).unsqueeze(0)
        current = torch.full((num_sequences, 1), self.bos_id, dtype=torch.long, device=device)
        finished = torch.zeros(num_sequences, dtype=torch.bool, device=device)
        generated: list[list[int]] = [[] for _ in range(num_sequences)]
        for step in range(1, max_len + 1):
            embedded = self.embedding(current)
            decoded, hidden = self.decoder(torch.cat([embedded, z.unsqueeze(1)], dim=-1), hidden)
            logits = self.output(decoded[:, -1, :]) / temperature
            logits[:, self.pad_id] = -torch.inf
            logits[:, self.bos_id] = -torch.inf
            if self.unk_id is not None:
                logits[:, self.unk_id] = -torch.inf
            if target_lengths is None:
                if step <= min_len:
                    logits[:, self.eos_id] = -torch.inf
            else:
                force_eos = (target_lengths < max_len) & (target_lengths + 1 == step)
                logits[target_lengths >= step, self.eos_id] = -torch.inf
                logits[force_eos] = -torch.inf
                logits[force_eos, self.eos_id] = 0.
            probabilities = torch.softmax(logits, dim=-1)
            if greedy:
                next_ids = probabilities.argmax(dim=-1)
            elif sampling_uniforms is not None:
                # PyTorch 2.1 CUDA cumsum has no deterministic implementation.
                # The diagnostic distribution has only ~24 entries per row;
                # accumulate on CPU rather than disabling deterministic mode.
                cdf = (probabilities.cpu().cumsum(dim=-1).to(device)
                       if probabilities.is_cuda and torch.are_deterministic_algorithms_enabled()
                       else probabilities.cumsum(dim=-1))
                cdf[:, -1] = 1.
                next_ids = (cdf <= sampling_uniforms[step-1, :, None]).sum(dim=-1)
            else:
                next_ids = torch.multinomial(probabilities, num_samples=1, generator=generator).squeeze(1)
            next_ids = torch.where(finished, torch.full_like(next_ids, self.eos_id), next_ids)
            for idx, token_id in enumerate(next_ids.tolist()):
                if not finished[idx] and token_id != self.eos_id:
                    generated[idx].append(token_id)
            finished |= next_ids == self.eos_id
            if bool(finished.all()):
                break
            current = next_ids.unsqueeze(1)
        return generated


def vae_losses(logits: torch.Tensor, labels: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor, pad_id: int, beta: float):
    recon = nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=pad_id)
    kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return {"total": recon + beta * kl, "reconstruction": recon, "kl": kl}
