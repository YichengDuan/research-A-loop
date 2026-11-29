import kernel


def test_small():
    assert abs(kernel.sum_squares([1.0, 2.0, 3.0], block=2) - 14.0) < 1e-12
