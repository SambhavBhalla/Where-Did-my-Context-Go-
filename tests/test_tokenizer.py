import unittest

from src.data.tokenizer import CharacterTokenizer


class CharacterTokenizerTests(unittest.TestCase):
    def test_known_text_round_trips(self) -> None:
        tokenizer = CharacterTokenizer.from_text("banana")

        self.assertEqual(tokenizer.decode(tokenizer.encode("banana")), "banana")
        self.assertEqual(tokenizer.vocab_size, 4)

    def test_unknown_character_uses_reserved_id(self) -> None:
        tokenizer = CharacterTokenizer.from_text("abc")

        self.assertEqual(tokenizer.encode("z"), [tokenizer.unk_id])
        self.assertEqual(
            tokenizer.decode([tokenizer.unk_id]),
            "\N{REPLACEMENT CHARACTER}",
        )

    def test_invalid_token_id_raises(self) -> None:
        tokenizer = CharacterTokenizer.from_text("abc")

        with self.assertRaises(ValueError):
            tokenizer.decode([-1])

    def test_empty_vocabulary_raises(self) -> None:
        with self.assertRaises(ValueError):
            CharacterTokenizer.from_text("")


if __name__ == "__main__":
    unittest.main()
