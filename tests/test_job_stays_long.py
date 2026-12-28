"""This branch only: a whole block of twelve generations, and a second one after it."""
from __future__ import annotations

import pytest

from tests.test_job_stays import _bits, _cuts, _nets, _places, _stays
from tests.test_run_block_line import _made
from tests.test_run_block_line import vp as vp
from tests.test_run_older_net import _control


@pytest.mark.slow
def test_a_block_of_twelve(vp, tmp_path):
    control = _control(vp, tmp_path / "c", 12)
    w = _made(_stays(vp, tmp_path / "w", 12), [0])
    assert _bits(w) == control
    _nets(w)
    assert _places(w) == [(1, k, k + 1) for k in range(12)]
    assert _cuts(w) == []
