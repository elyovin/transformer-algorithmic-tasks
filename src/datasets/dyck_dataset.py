"""DYCK-3 completion -- a distributed / counting-and-matching task.

Three bracket types. A problem is a **valid Dyck-3 prefix** with exactly ``L``
unmatched open brackets; the answer is the unique sequence of ``L`` closing
brackets (innermost first) that balances it, then ``<eos>``. ``length = L`` (the
final nesting depth) drives the OOD sweep.

Format (loss on the answer + ``<eos>`` only)::

    <prefix>  =  <closers>  <eos>

Example (L=2): ``( [ ] ( = ) )`` -> prefix ``([](`` has unmatched ``(`` then ``(``;
the two closers are ``)`` then ``)`` (innermost first).

Vocabulary (9 tokens): ``(`` ``)`` ``[`` ``]`` ``{`` ``}`` ``=`` ``<eos>`` ``<pad>``.
Solvable by a stack (counting depth + matching type), so it stresses distributed
reduction rather than sharp single-item selection.
"""

from __future__ import annotations

from src.datasets.base_algo_dataset import BaseAlgoDataset

# Fixed vocab: opens at even ids, their closers at the next odd id.
OPENS = (0, 2, 4)  # ( [ {
CLOSE_OF = {0: 1, 2: 3, 4: 5}
EQ = 6
EOS = 7
PAD = 8
VOCAB_SIZE = 9


def _sample(rng, length: int):
    """Random valid Dyck-3 prefix ending with exactly ``length`` unmatched opens."""
    stack: list[int] = []
    tokens: list[int] = []
    # Random interior activity (matched pairs / partial nesting) before fixing depth.
    steps = int(rng.integers(0, 2 * length + 1))
    for _ in range(steps):
        if stack and rng.random() < 0.5:
            tokens.append(CLOSE_OF[stack.pop()])
        else:
            op = int(rng.choice(OPENS))
            stack.append(op)
            tokens.append(op)
    # Force the final unmatched depth to exactly ``length``.
    while len(stack) < length:
        op = int(rng.choice(OPENS))
        stack.append(op)
        tokens.append(op)
    while len(stack) > length:
        tokens.append(CLOSE_OF[stack.pop()])
    answer = [CLOSE_OF[op] for op in reversed(stack)]  # innermost first
    return {"prefix": tokens, "answer": answer}


def _encode(problem):
    prompt = problem["prefix"] + [EQ]
    answer = problem["answer"] + [EOS]
    input_ids = prompt + answer
    loss_mask = [0] * len(prompt) + [1] * len(answer)
    return input_ids, loss_mask


class DyckDataset(BaseAlgoDataset):
    VOCAB_SIZE = VOCAB_SIZE
    EOS_ID = EOS
    PAD_ID = PAD

    def _sample(self, rng, length):
        return _sample(rng, length)

    def _encode(self, problem):
        return _encode(problem)

    def prompt_ids(self, problem):
        return problem["prefix"] + [EQ]

    def answer_ids(self, problem):
        return list(problem["answer"])

    def max_new_tokens(self, length: int) -> int:
        return length + 2  # L closers + <eos> + slack
