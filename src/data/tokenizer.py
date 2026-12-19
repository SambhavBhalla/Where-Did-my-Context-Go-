"""A small character-level tokenizer for educational language-model examples."""

from collections.abc import Iterable


class CharacterTokenizer:
    """Map characters to stable integer IDs, reserving one ID for unknown text."""

    unknown_character = "\N{REPLACEMENT CHARACTER}"

    def __init__(self, vocabulary: Iterable[str]) -> None:
        characters = tuple(sorted(set(vocabulary)))
        if not characters:
            raise ValueError("vocabulary must contain at least one character")

        self._characters = characters
        self._character_to_id = {
            character: token_id for token_id, character in enumerate(characters)
        }
        self.unk_id = len(characters)

    @classmethod
    def from_text(cls, text: str) -> "CharacterTokenizer":
        """Build a tokenizer whose vocabulary covers every character in text."""
        return cls(text)

    @property
    def vocab_size(self) -> int:
        """Number of known characters plus the unknown-character token."""
        return len(self._characters) + 1

    def encode(self, text: str) -> list[int]:
        """Convert text to token IDs, mapping unseen characters to ``unk_id``."""
        return [
            self._character_to_id.get(character, self.unk_id) for character in text
        ]

    def decode(self, token_ids: Iterable[int]) -> str:
        """Convert token IDs back to text; unknown IDs decode to a replacement char."""
        decoded: list[str] = []
        for token_id in token_ids:
            token_id = int(token_id)
            if token_id == self.unk_id:
                decoded.append(self.unknown_character)
            elif 0 <= token_id < len(self._characters):
                decoded.append(self._characters[token_id])
            else:
                raise ValueError(f"token ID {token_id} is outside the vocabulary")
        return "".join(decoded)
