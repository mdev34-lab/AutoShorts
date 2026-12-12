"""Unit tests of offline supervisor signal handling, with no real process signals."""

import signal
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from autoshorts import resume_supervisor as supervisor


@pytest.mark.parametrize("sig", [signal.SIGSTOP, signal.SIGCONT])
@pytest.mark.parametrize("exited_during_signal", [True, False])
def test_group_disappearance_is_classified_by_wait_state(
    monkeypatch, sig, exited_during_signal
):
    process = SimpleNamespace(pid=12345)
    exited = Mock(side_effect=[False, exited_during_signal])
    send = Mock(side_effect=ProcessLookupError)
    monkeypatch.setattr(supervisor, "_exited", exited)
    monkeypatch.setattr(supervisor.os, "killpg", send)

    if exited_during_signal:
        assert supervisor._signal_live_group(process, sig) is False
    else:
        with pytest.raises(supervisor.boundary.BoundaryFailureError):
            supervisor._signal_live_group(process, sig)

    send.assert_called_once_with(process.pid, sig)
    assert exited.call_count == 2
