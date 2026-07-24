"""Key-value retrieval -- a pure sharp-selection task.

``n`` key->value pairs with **distinct** keys, then a query key; the answer is the
paired value (one token). ``length = n`` (number of pairs) drives the OOD sweep:
more pairs = a longer sequence to select from, i.e. exactly the regime where
softmax dispersion (coefficients -> Theta(1/n)) should hurt.

Format (loss on the value + ``<eos>`` only)::

    k1 v1 k2 v2 ... kn vn  q  =  v_q  <eos>

Symbols ``0..S-1`` are shared by keys and values; ``S = n_symbols`` must be >=
the largest ``n`` used (distinct keys). Separators: ``=`` , ``<eos>`` , ``<pad>``.
"""

from __future__ import annotations

from src.datasets.base_algo_dataset import BaseAlgoDataset


class KVDataset(BaseAlgoDataset):
    def __init__(self, *args, n_symbols: int = 64, **kwargs):
        self.n_symbols = int(n_symbols)
        self.EQ = self.n_symbols
        self.EOS_ID = self.n_symbols + 1
        self.PAD_ID = self.n_symbols + 2
        self.VOCAB_SIZE = self.n_symbols + 3
        super().__init__(*args, **kwargs)

    def _sample(self, rng, length):
        n = int(length)
        assert n <= self.n_symbols, (
            f"KV needs n_symbols >= n pairs (got n={n}, n_symbols={self.n_symbols}); "
            "raise datasets.*.n_symbols for this OOD length"
        )
        keys = rng.choice(self.n_symbols, size=n, replace=False)
        values = rng.integers(0, self.n_symbols, size=n)
        qi = int(rng.integers(0, n))
        return {
            "keys": [int(x) for x in keys],
            "values": [int(x) for x in values],
            "qi": qi,
        }

    def prompt_ids(self, problem):
        ids = []
        for k, v in zip(problem["keys"], problem["values"]):
            ids += [k, v]
        ids += [problem["keys"][problem["qi"]], self.EQ]
        return ids

    def answer_ids(self, problem):
        return [problem["values"][problem["qi"]]]

    def _encode(self, problem):
        prompt = self.prompt_ids(problem)
        answer = self.answer_ids(problem) + [self.EOS_ID]
        input_ids = prompt + answer
        loss_mask = [0] * len(prompt) + [1] * len(answer)
        return input_ids, loss_mask

    def max_new_tokens(self, length: int) -> int:
        return 2  # value + <eos>
