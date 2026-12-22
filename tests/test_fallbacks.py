"""seventy.fallbacks: the reasons for slower paths, printed once, kept in order and merged over the ranks."""

from seventy import fallbacks


def test_a_reason_is_printed_once_and_taken_once(capsys):
    fallbacks.taken()
    fallbacks.report("weights load from pageable memory")
    fallbacks.report("weights load from pageable memory")
    fallbacks.report("the DSA layers use PyTorch")
    assert capsys.readouterr().out == ("seventy: weights load from pageable memory\n"
                                       "seventy: the DSA layers use PyTorch\n")
    assert fallbacks.taken() == ["weights load from pageable memory", "the DSA layers use PyTorch"]
    assert fallbacks.taken() == []


def test_the_reasons_of_the_ranks_merge_in_order_each_once():
    assert fallbacks.merged(["a", "b"], ["b", "c"], [], ["a", "d"]) == ["a", "b", "c", "d"]
