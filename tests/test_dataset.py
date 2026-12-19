import unittest

import torch

from src.data.dataset import TextDataset


class TextDatasetTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dataset = TextDataset.from_text(
            "abcdefghijklmnopqrst",
            block_size=3,
            train_fraction=0.6,
        )

    def test_split_is_ordered_and_has_requested_sizes(self) -> None:
        self.assertEqual(len(self.dataset.train_ids), 12)
        self.assertEqual(len(self.dataset.val_ids), 8)
        self.assertTrue(
            torch.equal(
                torch.cat((self.dataset.train_ids, self.dataset.val_ids)),
                torch.tensor(
                    self.dataset.tokenizer.encode("abcdefghijklmnopqrst"),
                    dtype=torch.long,
                ),
            )
        )

    def test_batches_are_shifted_next_token_pairs(self) -> None:
        generator = torch.Generator().manual_seed(7)
        inputs, targets = self.dataset.get_batch(
            "train",
            batch_size=4,
            generator=generator,
        )

        self.assertEqual(inputs.shape, (4, 3))
        self.assertEqual(targets.shape, (4, 3))
        self.assertTrue(torch.equal(inputs[:, 1:], targets[:, :-1]))

    def test_validation_batch_uses_validation_tokens(self) -> None:
        generator = torch.Generator().manual_seed(0)
        inputs, _ = self.dataset.get_batch("val", batch_size=2, generator=generator)

        self.assertTrue(torch.all(inputs >= self.dataset.val_ids.min()))

    def test_invalid_split_and_batch_size_raise(self) -> None:
        with self.assertRaises(ValueError):
            self.dataset.get_batch("test", batch_size=1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            self.dataset.get_batch("train", batch_size=0)

    def test_short_split_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "block_size"):
            TextDataset.from_text("abcdefghij", block_size=8, train_fraction=0.8)


if __name__ == "__main__":
    unittest.main()
