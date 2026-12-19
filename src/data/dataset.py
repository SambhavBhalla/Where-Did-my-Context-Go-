"""Text splitting and random next-token batches for a small GPT corpus."""

from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor

from src.data.tokenizer import CharacterTokenizer


@dataclass(frozen=True)
class TextDataset:
    """Character-tokenized text split into train and validation sequences."""

    tokenizer: CharacterTokenizer
    train_ids: Tensor
    val_ids: Tensor
    block_size: int

    @classmethod
    def from_text(
        cls,
        text: str,
        block_size: int,
        train_fraction: float = 0.9,
    ) -> "TextDataset":
        """Tokenize text and split it in order into training and validation data."""
        if block_size <= 0:
            raise ValueError("block_size must be a positive integer")
        if not 0.0 < train_fraction < 1.0:
            raise ValueError("train_fraction must be between 0 and 1")

        tokenizer = CharacterTokenizer.from_text(text)
        token_ids = torch.tensor(tokenizer.encode(text), dtype=torch.long)
        split_index = int(len(token_ids) * train_fraction)
        train_ids = token_ids[:split_index]
        val_ids = token_ids[split_index:]
        minimum_tokens = block_size + 1
        if len(train_ids) < minimum_tokens or len(val_ids) < minimum_tokens:
            raise ValueError(
                "each data split must contain at least block_size + 1 tokens"
            )

        return cls(
            tokenizer=tokenizer,
            train_ids=train_ids,
            val_ids=val_ids,
            block_size=block_size,
        )

    def get_batch(
        self,
        split: Literal["train", "val"],
        batch_size: int,
        device: str | torch.device = "cpu",
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Sample input windows and their one-token-shifted prediction targets."""
        if split == "train":
            data = self.train_ids
        elif split == "val":
            data = self.val_ids
        else:
            raise ValueError("split must be 'train' or 'val'")
        if batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")

        starts = torch.randint(
            len(data) - self.block_size,
            (batch_size,),
            generator=generator,
        )
        offsets = torch.arange(self.block_size)
        input_ids = data[starts[:, None] + offsets]
        target_ids = data[starts[:, None] + offsets + 1]
        return input_ids.to(device), target_ids.to(device)
