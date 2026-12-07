"""Contract tests for the notify-subscribe target validation.

Every write path funnels through ``add_notify_sub`` — the CLI parser, the gateway's
``/kanban`` auto-subscribe, the agent tool and the dashboard plugin — so the rules
asserted here hold at all four doors. The invariants are about delivery
reachability: a row whose platform has no route, or whose chat-id does not match the
shape that platform delivers to, is refused at write time instead of being stored
for the notifier to skip in silence.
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


class TestPlatformResolution:
    def test_builtin_platform_is_accepted(self, board):
        tid = _task(board)
        _subscribe(board, tid, "local", "session-1")
        assert [s["platform"] for s in _rows(board, tid)] == ["local"]

    @pytest.mark.parametrize("label", ["telegram", "discord", "slack", "api_server", "LOCAL"])
    def test_platform_label_is_case_folded(self, board, label):
        tid = _task(board)
        _subscribe(board, tid, label, "session-1")
        assert [s["platform"] for s in _rows(board, tid)] == [label.lower()]

    def test_case_folding_lands_on_one_row(self, board):
        """A caller passing 'Local' after 'local' re-subscribes the same row."""
        tid = _task(board)
        _subscribe(board, tid, "local", "session-1")
        _subscribe(board, tid, "Local", "session-1")
        rows = _rows(board, tid)
        assert len(rows) == 1
        assert rows[0]["platform"] == "local"

    def test_tui_label_is_a_delivery_destination(self, board):
        """The TUI poller's own label is not a Platform member but is routable."""
        tid = _task(board)
        _subscribe(board, tid, "tui", "agent:main:local:dm:session-1")
        assert [s["platform"] for s in _rows(board, tid)] == ["tui"]

    def test_unknown_platform_is_refused(self, board):
        tid = _task(board)
        with pytest.raises(kbn.NotifyTargetError) as excinfo:
            _subscribe(board, tid, "telgram", "session-1")
        assert "unknown platform" in str(excinfo.value)
        assert _rows(board, tid) == []

    def test_empty_platform_is_refused(self, board):
        tid = _task(board)
        with pytest.raises(kbn.NotifyTargetError):
            _subscribe(board, tid, "   ", "session-1")


class TestChatIdShape:
    def test_local_takes_a_bare_session_id(self, board):
        tid = _task(board)
        _subscribe(board, tid, "local", "20260614_141414_a0d47b")
        assert [s["chat_id"] for s in _rows(board, tid)] == ["20260614_141414_a0d47b"]

    def test_local_refuses_a_routing_key(self, board):
        """A routing key stored as a chat id never matches the wake's session key."""
        tid = _task(board)
        with pytest.raises(kbn.NotifyTargetError) as excinfo:
            _subscribe(board, tid, "local", "agent:main:local:dm:20260614_141414_a0d47b")
        assert "routing key" in str(excinfo.value)
        assert _rows(board, tid) == []

    def test_api_server_refuses_a_routing_key(self, board):
        tid = _task(board)
        with pytest.raises(kbn.NotifyTargetError):
            _subscribe(board, tid, "api_server", "agent:main:api_server:dm:session-1")

    def test_tui_requires_the_full_session_key(self, board):
        tid = _task(board)
        with pytest.raises(kbn.NotifyTargetError) as excinfo:
            _subscribe(board, tid, "tui", "20260614_141414_a0d47b")
        assert "session key" in str(excinfo.value)

    @pytest.mark.parametrize("chat_id", [
        "!room:matrix.example.org",            # Matrix room
        "C1234567890:1699999999.000100",       # Slack thread
        "-1001234567890",                      # Telegram group
    ])
    def test_messaging_platform_id_may_contain_a_colon(self, board, chat_id):
        """A push platform's own id is opaque — the bare-id rule must not leak to it."""
        tid = _task(board)
        _subscribe(board, tid, "telegram", chat_id)
        assert [s["chat_id"] for s in _rows(board, tid)] == [chat_id]

    def test_empty_chat_id_is_refused(self, board):
        tid = _task(board)
        with pytest.raises(kbn.NotifyTargetError):
            _subscribe(board, tid, "local", "  ")

    def test_control_characters_are_refused(self, board):
        tid = _task(board)
        with pytest.raises(kbn.NotifyTargetError):
            _subscribe(board, tid, "telegram", "session\n\tid")


class TestWriteSideCoverage:
    def test_validation_runs_before_the_row_is_written(self, board):
        """The refusal happens at the write seam, so no cursor row is consumed."""
        tid = _task(board)
        with pytest.raises(kbn.NotifyTargetError):
            _subscribe(board, tid, "local", "agent:main:local:dm:session-1")
        assert kbn.count_notify_subs(board="default") == 0

    def test_valid_target_still_writes_after_a_refusal(self, board):
        """One bad call must not poison the connection for later good ones."""
        tid = _task(board)
        with pytest.raises(kbn.NotifyTargetError):
            _subscribe(board, tid, "nope", "session-1")
        _subscribe(board, tid, "local", "session-1")
        assert [s["chat_id"] for s in _rows(board, tid)] == ["session-1"]
