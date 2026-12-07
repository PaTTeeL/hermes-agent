"""Contract tests for the local-platform delivery-mode default.

The local adapter answers ``send()`` with a no-op success, so an omitted
``--delivery-mode`` that fell back to ``notify`` would make the notifier consume
every event while delivering nothing. The omitted mode must land on a wake.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_notify as kbn


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    return home


@pytest.fixture
def board(kanban_home):
    conn = kbc.connect(board="default")
    yield conn
    conn.close()


def _task(conn, task_id=None):
    return kb.create_task(conn, title="target validation", assignee="reviewer")


def _subscribe(conn, task_id, platform, chat_id, **kw):
    kbn.add_notify_sub(
        conn, task_id=task_id, platform=platform, chat_id=chat_id, **kw
    )


def _rows(conn, task_id):
    return kbn.list_notify_subs(conn, task_id)


class TestDefaultDeliveryMode:
    """An omitted --delivery-mode takes the mode its platform can deliver with."""

    def test_local_defaults_to_wake(self, board):
        """The local adapter's send() is a no-op success, so 'notify' alone would
        consume the event with nothing delivered."""
        tid = _task(board)
        _subscribe(board, tid, "local", "session-1")
        assert [s["delivery_mode"] for s in _rows(board, tid)] == ["wake"]

    def test_api_server_keeps_its_notify_and_wake_default(self, board):
        tid = _task(board)
        _subscribe(board, tid, "api_server", "session-1")
        assert [s["delivery_mode"] for s in _rows(board, tid)] == ["notify+wake"]

    def test_messaging_platform_defaults_to_notify(self, board):
        tid = _task(board)
        _subscribe(board, tid, "telegram", "123456")
        assert [s["delivery_mode"] for s in _rows(board, tid)] == ["notify"]

    def test_tui_keeps_the_plain_default(self, board):
        """The TUI poller never reads the mode, so it stays on the store default."""
        tid = _task(board)
        _subscribe(board, tid, "tui", "agent:main:local:dm:session-1")
        assert [s["delivery_mode"] for s in _rows(board, tid)] == ["notify"]

    @pytest.mark.parametrize("mode", ["notify", "notify+wake", "wake"])
    def test_explicit_mode_wins_over_the_default(self, board, mode):
        tid = _task(board)
        _subscribe(board, tid, "local", "session-1", delivery_mode=mode)
        assert [s["delivery_mode"] for s in _rows(board, tid)] == [mode]

    @pytest.mark.parametrize("unknown", ["", "bogus", "NOTIFY"])
    def test_unknown_mode_falls_back_to_the_platform_default(self, board, unknown):
        tid = _task(board)
        _subscribe(board, tid, "local", "session-1", delivery_mode=unknown)
        assert [s["delivery_mode"] for s in _rows(board, tid)] == ["wake"]