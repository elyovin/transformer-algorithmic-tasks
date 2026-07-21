"""Synthetic task definitions for the K-only attention hypothesis."""

from __future__ import annotations

from dataclasses import dataclass

from src.datasets.sampling import sample_operand
from src.datasets.tokenizer import (
    AT,
    COLON,
    COMMA,
    DIGITS,
    EOS,
    EQ,
    LETTERS,
    PLUS,
    QUERY,
)


@dataclass
class TaskExample:
    prompt_symbols: list[str]
    answer_symbols: list[str]
    metadata: dict[str, object]

    @property
    def answer_start(self) -> int:
        return len(self.prompt_symbols)

    @property
    def full_symbols(self) -> list[str]:
        return self.prompt_symbols + self.answer_symbols


def _randint(rng, low: int, high: int) -> int:
    if hasattr(rng, "integers"):
        return int(rng.integers(low, high))
    return int(rng.randint(low, high))


def _choice(rng, items: list[str]) -> str:
    return items[_randint(rng, 0, len(items))]


def _shuffle(rng, items: list[str]) -> list[str]:
    if hasattr(rng, "permutation"):
        indices = list(rng.permutation(len(items)))
    else:
        indices = list(range(len(items)))
        for i in range(len(indices) - 1, 0, -1):
            j = _randint(rng, 0, i + 1)
            indices[i], indices[j] = indices[j], indices[i]
    return [items[i] for i in indices]


def _comma_join(items: list[str]) -> list[str]:
    out = []
    for i, item in enumerate(items):
        if i > 0:
            out.append(COMMA)
        out.append(item)
    return out


class BaseAlgorithmicTask:
    name = "base"
    group = "unknown"

    def sample_example(self, length: int, rng) -> TaskExample:
        raise NotImplementedError

    def max_answer_symbols(self, length: int) -> int:
        raise NotImplementedError

    def format_case(self, metadata: dict[str, object]) -> str:
        raise NotImplementedError


class AdditionTask(BaseAlgorithmicTask):
    name = "addition"
    group = "transformation"

    @staticmethod
    def _rev_digits(n: int) -> list[str]:
        return list(str(n))[::-1]

    def build_example(self, a: int, b: int) -> TaskExample:
        prompt = self._rev_digits(a) + [PLUS] + self._rev_digits(b) + [EQ]
        answer = self._rev_digits(a + b) + [EOS]
        return TaskExample(
            prompt_symbols=prompt,
            answer_symbols=answer,
            metadata={"a": a, "b": b, "sum": a + b},
        )

    def sample_example(self, length: int, rng) -> TaskExample:
        randint = lambda low, high: _randint(rng, low, high)
        a = sample_operand(length, randint)
        b = sample_operand(length, randint)
        return self.build_example(a=a, b=b)

    def max_answer_symbols(self, length: int) -> int:
        return length + 2

    def format_case(self, metadata: dict[str, object]) -> str:
        return f"{metadata['a']} + {metadata['b']}"


class KeyValueRetrievalTask(BaseAlgorithmicTask):
    name = "kv_retrieval"
    group = "retrieval"

    def sample_example(self, length: int, rng) -> TaskExample:
        if length > len(DIGITS):
            raise ValueError(
                f"{self.name} supports at most {len(DIGITS)} unique keys, got length={length}"
            )
        keys = _shuffle(rng, DIGITS)[:length]
        values = [_choice(rng, LETTERS) for _ in range(length)]
        query_index = _randint(rng, 0, length)
        query_key = keys[query_index]
        answer = values[query_index]

        prompt = []
        for i, (key, value) in enumerate(zip(keys, values)):
            if i > 0:
                prompt.append(COMMA)
            prompt.extend([key, COLON, value])
        prompt.extend([QUERY, query_key, EQ])

        return TaskExample(
            prompt_symbols=prompt,
            answer_symbols=[answer, EOS],
            metadata={
                "pairs": list(zip(keys, values)),
                "query_key": query_key,
                "answer": answer,
            },
        )

    def max_answer_symbols(self, length: int) -> int:
        return 2

    def format_case(self, metadata: dict[str, object]) -> str:
        mapping = ", ".join(f"{key}:{value}" for key, value in metadata["pairs"])
        return f"{mapping} ? {metadata['query_key']}"


class IndexRetrievalTask(BaseAlgorithmicTask):
    name = "index_retrieval"
    group = "retrieval"

    def sample_example(self, length: int, rng) -> TaskExample:
        sequence = [_choice(rng, DIGITS) for _ in range(length)]
        index = _randint(rng, 0, length)
        answer = sequence[index]
        prompt = _comma_join(sequence) + [AT] + list(str(index)) + [EQ]
        return TaskExample(
            prompt_symbols=prompt,
            answer_symbols=[answer, EOS],
            metadata={"sequence": sequence, "index": index, "answer": answer},
        )

    def max_answer_symbols(self, length: int) -> int:
        return 2

    def format_case(self, metadata: dict[str, object]) -> str:
        sequence = ",".join(metadata["sequence"])
        return f"{sequence} @ {metadata['index']}"


class SortingTask(BaseAlgorithmicTask):
    name = "sorting"
    group = "transformation"

    def sample_example(self, length: int, rng) -> TaskExample:
        if length > min(len(DIGITS), len(LETTERS)):
            raise ValueError(
                f"{self.name} supports at most {min(len(DIGITS), len(LETTERS))} unique items, got length={length}"
            )

        keys = _shuffle(rng, DIGITS)[:length]
        values = _shuffle(rng, LETTERS)[:length]
        pairs = list(zip(keys, values))
        shuffled_pairs = [pairs[i] for i in _shuffle(rng, list(range(length)))]
        sorted_pairs = sorted(shuffled_pairs, key=lambda kv: int(kv[0]))
        sorted_values = [value for _, value in sorted_pairs]

        prompt = []
        for i, (key, value) in enumerate(shuffled_pairs):
            if i > 0:
                prompt.append(COMMA)
            prompt.extend([key, COLON, value])
        prompt.append(EQ)

        answer = _comma_join(sorted_values) + [EOS]
        return TaskExample(
            prompt_symbols=prompt,
            answer_symbols=answer,
            metadata={
                "pairs": shuffled_pairs,
                "sorted_pairs": sorted_pairs,
                "sorted_values": sorted_values,
            },
        )

    def max_answer_symbols(self, length: int) -> int:
        return 2 * length

    def format_case(self, metadata: dict[str, object]) -> str:
        return ",".join(f"{key}:{value}" for key, value in metadata["pairs"])


TASKS = {
    "addition": AdditionTask(),
    "kv_retrieval": KeyValueRetrievalTask(),
    "index_retrieval": IndexRetrievalTask(),
    "sorting": SortingTask(),
}


def get_task(task_name: str) -> BaseAlgorithmicTask:
    if task_name not in TASKS:
        raise KeyError(f"unknown task {task_name!r}; expected one of {sorted(TASKS)}")
    return TASKS[task_name]
