"""INDEX -- retrieve the token at a given position (pure-position selection).

A sequence of ``L`` content tokens, then an index ``i`` (written in decimal
digits), then the answer is the content token at position ``i`` (one token).
``length = L`` drives the OOD sweep. This is the sharpest selection probe and,
under NoPE, the **sanity-gate**: if a model cannot solve INDEX in-distribution it
cannot encode position at all, so an OOD failure would be an optimization failure
rather than a dispersion result.

Format (loss on the retrieved token + ``<eos>`` only)::

    t0 t1 ... t_{L-1}  <index digits>  =  t_i  <eos>

Vocab: ``S`` content symbols (ids ``0..S-1``), 10 digit tokens (``S..S+9``) for the
index, then ``=`` , ``<eos>`` , ``<pad>``. Content symbols are disjoint from the
index digits so the model cannot confuse payload with the pointer.
"""

from __future__ import annotations

from src.datasets.base_algo_dataset import BaseAlgoDataset


class IndexDataset(BaseAlgoDataset):
    def __init__(self, *args, n_symbols: int = 32, **kwargs):
        self.n_symbols = int(n_symbols)
        self.DIGIT0 = self.n_symbols  # digit d -> DIGIT0 + d
        self.EQ = self.n_symbols + 10
        self.EOS_ID = self.n_symbols + 11
        self.PAD_ID = self.n_symbols + 12
        self.VOCAB_SIZE = self.n_symbols + 13
        super().__init__(*args, **kwargs)

    def _index_digits(self, i: int):
        return [self.DIGIT0 + int(d) for d in str(i)]

    def _sample(self, rng, length):
        L = int(length)
        seq = [int(x) for x in rng.integers(0, self.n_symbols, size=L)]
        i = int(rng.integers(0, L))
        return {"seq": seq, "i": i}

    def prompt_ids(self, problem):
        return problem["seq"] + self._index_digits(problem["i"]) + [self.EQ]

    def answer_ids(self, problem):
        return [problem["seq"][problem["i"]]]

    def _encode(self, problem):
        prompt = self.prompt_ids(problem)
        answer = self.answer_ids(problem) + [self.EOS_ID]
        input_ids = prompt + answer
        loss_mask = [0] * len(prompt) + [1] * len(answer)
        return input_ids, loss_mask

    def max_new_tokens(self, length: int) -> int:
        return 2  # token + <eos>
