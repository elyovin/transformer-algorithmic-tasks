import numpy as np

from src.datasets.tasks import get_task
from src.datasets.tokenizer import COMMA, EOS, EQ, PLUS, Tokenizer


def test_specific_addition_example_matches_plan():
    tok = Tokenizer()
    symbols, answer_start = tok.example_symbols(58392, 74918)
    expected = list("29385") + [PLUS] + list("81947") + [EQ] + list("013331") + [EOS]
    assert symbols == expected
    assert answer_start == symbols.index(EQ) + 1


def test_kv_retrieval_answer_matches_mapping():
    task = get_task("kv_retrieval")
    for seed in range(128):
        example = task.sample_example(5, np.random.default_rng(seed))
        mapping = dict(example.metadata["pairs"])
        assert example.answer_symbols == [mapping[example.metadata["query_key"]], EOS]
        assert example.prompt_symbols[-1] == EQ


def test_index_retrieval_points_to_the_correct_item():
    task = get_task("index_retrieval")
    for seed in range(128):
        example = task.sample_example(7, np.random.default_rng(seed))
        sequence = example.metadata["sequence"]
        index = example.metadata["index"]
        assert example.answer_symbols == [sequence[index], EOS]


def test_sorting_task_outputs_values_sorted_by_key():
    task = get_task("sorting")
    for seed in range(128):
        example = task.sample_example(6, np.random.default_rng(seed))
        keys = [key for key, _ in example.metadata["pairs"]]
        answer_values = [s for s in example.answer_symbols if s not in {COMMA, EOS}]
        expected_values = [value for _, value in sorted(example.metadata["pairs"], key=lambda kv: int(kv[0]))]
        assert len(keys) == len(set(keys))
        assert answer_values == expected_values
        assert example.metadata["sorted_values"] == expected_values


def test_loss_mask_marks_answer_only_for_all_tasks():
    tok = Tokenizer()
    cases = [
        ("addition", 4),
        ("kv_retrieval", 5),
        ("index_retrieval", 6),
        ("sorting", 5),
    ]
    for task_name, length in cases:
        example = get_task(task_name).sample_example(length, np.random.default_rng(0))
        input_ids, loss_mask = tok.make_example_from_symbols(example.full_symbols, example.answer_start)
        assert loss_mask[: example.answer_start] == [0] * example.answer_start
        assert loss_mask[example.answer_start :] == [1] * len(example.answer_symbols)
        assert tok.decode(input_ids, stop_at_eos=False, strip_special=False) == example.full_symbols


def test_prompt_is_up_to_equals_for_addition():
    tok = Tokenizer()
    prompt_ids = tok.make_prompt(123, 45)
    assert tok.decode(prompt_ids, stop_at_eos=False, strip_special=False) == (
        list("321") + [PLUS] + list("54") + [EQ]
    )


def test_vocab_size_is_28():
    assert Tokenizer().vocab_size == 28
