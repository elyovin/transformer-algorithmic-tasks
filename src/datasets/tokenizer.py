"""Fixed-symbol tokenizer for the algorithmic-task suite.

The original branch only needed 14 symbols for reversed-digit addition. This
experiment adds retrieval-style and transformation-style tasks, so the
vocabulary also includes separators and a small set of value letters.
"""

from __future__ import annotations

DIGITS = [str(d) for d in range(10)]
LETTERS = [chr(ord("a") + i) for i in range(10)]
PLUS = "+"
EQ = "="
EOS = "<eos>"
PAD = "<pad>"
COMMA = ","
COLON = ":"
QUERY = "?"
AT = "@"

# Fixed vocabulary order. Do NOT reorder: digit ``d`` maps to id ``d``.
# ``<pad>`` intentionally stays at id 13 for backward compatibility with the
# previous branch's configs/tests.
VOCAB = DIGITS + [PLUS, EQ, EOS, PAD, COMMA, COLON, QUERY, AT] + LETTERS
VOCAB_SIZE = len(VOCAB)


class Tokenizer:
    """Fixed-vocabulary tokenizer for all synthetic tasks in the branch."""

    def __init__(self) -> None:
        self.itos = list(VOCAB)
        self.stoi = {s: i for i, s in enumerate(self.itos)}
        self.pad_id = self.stoi[PAD]
        self.eos_id = self.stoi[EOS]
        self.plus_id = self.stoi[PLUS]
        self.eq_id = self.stoi[EQ]

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def encode(self, symbols) -> list[int]:
        return [self.stoi[s] for s in symbols]

    def decode(self, ids, stop_at_eos: bool = True, strip_special: bool = True) -> list[str]:
        """Ids -> symbols. Stops at the first ``<eos>`` by default."""
        out = []
        for i in ids:
            s = self.itos[int(i)]
            if stop_at_eos and s == EOS:
                break
            if strip_special and s in (PAD, EOS):
                continue
            out.append(s)
        return out

    def render(self, symbols, strip_special: bool = True) -> str:
        visible = []
        for symbol in symbols:
            if strip_special and symbol in {PAD, EOS}:
                continue
            visible.append(symbol)
        return " ".join(visible)

    def make_lm_example(self, prompt_symbols, answer_symbols):
        symbols = list(prompt_symbols) + list(answer_symbols)
        return self.make_example_from_symbols(symbols, answer_start=len(prompt_symbols))

    def make_example_from_symbols(self, symbols, answer_start: int):
        input_ids = self.encode(symbols)
        loss_mask = [0] * answer_start + [1] * (len(symbols) - answer_start)
        return input_ids, loss_mask

    # --- backwards-compatible addition helpers -----------------------------

    @staticmethod
    def _rev_digits(n: int) -> list[str]:
        """Digit symbols of a non-negative int, least-significant digit first."""
        return list(str(n))[::-1]

    def example_symbols(self, a: int, b: int):
        """Compatibility wrapper for the addition task."""
        from src.datasets.tasks import get_task

        example = get_task("addition").build_example(a=a, b=b)
        return example.full_symbols, example.answer_start

    def make_example(self, a: int, b: int):
        symbols, answer_start = self.example_symbols(a, b)
        return self.make_example_from_symbols(symbols, answer_start)

    def make_prompt(self, a: int, b: int) -> list[int]:
        from src.datasets.tasks import get_task

        example = get_task("addition").build_example(a=a, b=b)
        return self.encode(example.prompt_symbols)

    def target_answer_symbols(self, a: int, b: int) -> list[str]:
        from src.datasets.tasks import get_task

        example = get_task("addition").build_example(a=a, b=b)
        return list(example.answer_symbols)

    def print_vocab(self) -> None:
        mapping = ", ".join(f"{i}:{s!r}" for i, s in enumerate(self.itos))
        print(f"Vocab (size {self.vocab_size}): {mapping}")
