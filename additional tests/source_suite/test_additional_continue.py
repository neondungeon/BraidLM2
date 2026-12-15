"""Replies that fill the context window must carry on by themselves, visibly."""
import time

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

import context_guard as cg
import window as W
from ollama_client import OllamaClient
from worker import ChatJob, ChatWorker

DIRECT = Qt.ConnectionType.DirectConnection


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def _hw(monkeypatch):
    monkeypatch.setenv("BRAIDLM_VRAM_GB", "12")
    monkeypatch.setenv("BRAIDLM_RAM_GB", "32")


def run_worker(app, url, ctx, ceiling, msgs=None):
    job = ChatJob("qwen2.5:3b", "sys", msgs or [{"role": "user", "content": "write a lot"}], "",
                  ctx, ceiling, cg.TokenEstimator())
    w = ChatWorker(OllamaClient(url), job)
    got = {"guard": [], "done": None, "ctx": []}
    w.guard.connect(lambda k, t: got["guard"].append((k, t)), DIRECT)
    w.ctx_changed.connect(lambda c: got["ctx"].append(c), DIRECT)
    w.done.connect(lambda p: got.__setitem__("done", p), DIRECT)
    w.error.connect(lambda m: got.__setitem__("error", m), DIRECT)
    w.run()
    return got


def words(p):
    return p["text"].split()


# ── unit: guard helpers ─────────────────────────────────────────────────────

def test_split_for_compaction_min_keep_protects_tail():
    est = cg.TokenEstimator()
    msgs = [{"role": r, "content": "x" * 400} for r in ("user", "assistant", "user", "assistant", "user")]
    old, keep = cg.split_for_compaction(msgs, est, keep_tokens=10, min_keep=3)
    assert len(keep) >= 3 and keep[0]["role"] == "user" and old + keep == msgs


def test_prepare_reserve_is_honoured():
    est = cg.TokenEstimator()
    msgs = [{"role": "user", "content": "a" * 6000}]            # ~1900 tokens
    small = cg.prepare("s", "", msgs, 4096, 4096, est, None)
    big = cg.prepare("s", "", msgs, 4096, 4096, est, None, reserve=3000)
    assert not small.compacted and small.ctx == 4096
    assert big.messages and big.est_tokens > 256               # budget 1096 < need, single msg -> trimmed
    assert any("too large" in n for n in big.notices)


def test_prepare_continuation_raises_ctx_and_keeps_tail():
    est = cg.TokenEstimator()
    prior = [{"role": "user", "content": "q"}]
    partial = "w1 " * 2500
    prep, fits = cg.prepare_continuation("sys", "", prior, partial, 4096, 32768, est, None)
    assert fits and prep.ctx > 4096
    assert prep.messages[-1]["content"] == cg.CONTINUE_PROMPT
    assert prep.messages[-2]["role"] == "assistant" and prep.messages[-2]["content"].strip().endswith("w1")


def test_prepare_continuation_reports_when_nothing_fits():
    est = cg.TokenEstimator()
    prior = [{"role": "user", "content": "q"}]
    _, fits = cg.prepare_continuation("s" * 6000, "", prior, "w " * 3000, 2048, 2048, est, None)
    assert fits is False


def test_classify_notice():
    assert cg.classify_notice("Context window raised 4,096 → 8,192 tokens to fit this request.") == "raise"
    assert cg.classify_notice("Compacted 4 earlier message(s) into a summary") == "compact"
    assert cg.classify_notice("The newest message was too large") == "trim"


# ── worker against the mock: the bug that was reported ──────────────────────

def test_reply_longer_than_window_is_completed_automatically(app, ollama):
    ollama.long_reply_words = 5000
    got = run_worker(app, ollama.url, 4096, 32768)
    p = got["done"]
    assert words(p) == [f"w{i}" for i in range(1, 5001)]          # complete, in order, no repeats
    assert p["continues"] >= 1 and p["cut_off"] is False
    kinds = [k for k, _ in got["guard"]]
    assert "continue" in kinds and "raise" in kinds
    assert max(c["options"]["num_ctx"] for c in ollama.chat_calls) > 4096
    assert "cut off because the context window" in ollama.chat_calls[1]["messages"][-1]["content"]


def test_fixed_small_window_still_finishes_by_trimming_what_the_model_sees(app, ollama):
    ollama.long_reply_words = 3000
    got = run_worker(app, ollama.url, 2048, 2048)               # user pinned 2k: cannot grow
    assert words(got["done"]) == [f"w{i}" for i in range(1, 3001)]
    assert all(c["options"]["num_ctx"] == 2048 for c in ollama.chat_calls)
    assert got["done"]["continues"] >= 1


def test_gives_up_with_a_clear_message_when_there_is_no_room(app, ollama):
    ollama.long_reply_words = 50000
    got = run_worker(app, ollama.url, 2048, 2048, [{"role": "user", "content": "x" * 2000}])
    kinds = [k for k, _ in got["guard"]]
    assert "limit" in kinds or "stuck" in kinds
    assert got["done"]["cut_off"] is True                       # the UI is told the reply is unfinished


def test_short_reply_is_untouched(app, ollama):
    got = run_worker(app, ollama.url, 4096, 4096)
    assert got["done"]["continues"] == 0 and got["guard"] == [] and len(ollama.chat_calls) == 1


# ── window: visible indicator ───────────────────────────────────────────────

def wait(app, cond, timeout=15.0):
    end = time.time() + timeout
    while time.time() < end:
        app.processEvents()
        if cond():
            return True
        time.sleep(0.01)
    return cond()


@pytest.fixture
def win(app, ollama):
    w = W.MainWindow(OllamaClient(ollama.url), interactive=False)
    w.show()
    yield w
    w.close()
    app.processEvents()


def test_badge_idle_then_reports_actions_and_notes_appear_in_chat(app, win, ollama):
    assert "watching" in win._guard_btn.text()
    ollama.long_reply_words = 5000
    win._input.setPlainText("write a lot")
    win._send()
    assert wait(app, lambda: not win._busy)
    reply = win._history[-1]
    assert reply["role"] == "assistant" and reply["content"].split() == [f"w{i}" for i in range(1, 5001)]
    assert reply["guard"] and any("Continuing automatically" in g for g in reply["guard"])
    assert win._guard_count >= 2
    assert win._guard_btn.text().startswith("🛡 Guard:")          # flashing state right after acting
    win._guard_idle()
    assert f"{win._guard_count} actions" in win._guard_btn.text()   # settles to a running count
    assert "Context Guard" in win._chat.document().toPlainText()
    from PySide6.QtWidgets import QMenu
    m = QMenu()
    win._fill_guard_menu(m)
    assert any("Continuing automatically" in a.text() for a in m.actions())


def test_new_conversation_resets_badge(app, win, ollama):
    ollama.long_reply_words = 5000
    win._input.setPlainText("go")
    win._send()
    assert wait(app, lambda: not win._busy)
    assert win._guard_count > 0
    win.stop_or_end()
    assert win._guard_count == 0 and "watching" in win._guard_btn.text()


def test_cancel_during_continuation_keeps_partial(app, win, ollama):
    ollama.long_reply_words = 5000
    ollama.token_delay = 0.0005
    win._input.setPlainText("go")
    win._send()
    assert wait(app, lambda: win._guard_count >= 1, 20)
    win.stop_or_end()
    assert wait(app, lambda: not win._busy)
    assert win._history[-1]["role"] == "assistant" and win._history[-1].get("stopped")


def test_compaction_offset_ignores_notice_entries(app, win, ollama):
    """Regression: _summary_upto counts API messages, not history rows (notices are rows too)."""
    win._add_notice("some earlier notice")
    win._history.insert(0, {"role": "notice", "content": "x"})
    win._history += [{"role": "user", "content": "u0"}, {"role": "notice", "content": "n"},
                     {"role": "assistant", "content": "a0"}, {"role": "user", "content": "u1"}]
    win._summary_upto = 2                                       # u0 and a0 already summarised
    assert [m["content"] for m in W.api_view(win._history)[win._summary_upto:]] == ["u1"]
