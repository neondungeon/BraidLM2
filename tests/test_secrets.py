"""The Hugging Face token must never be written to disk in plain text."""
import json

import keyring
import pytest
from keyring.backend import KeyringBackend
from keyring.backends import fail

import secrets_store as ss
import settings


class MemKeyring(KeyringBackend):
    priority = 1
    def __init__(self): self.d = {}
    def get_password(self, s, u): return self.d.get((s, u))
    def set_password(self, s, u, p): self.d[(s, u)] = p
    def delete_password(self, s, u): self.d.pop((s, u), None)


@pytest.fixture(autouse=True)
def fresh():
    ss._reset_for_tests()
    old = keyring.get_keyring()
    yield
    keyring.set_keyring(old)
    ss._reset_for_tests()


@pytest.fixture
def mem():
    k = MemKeyring()
    keyring.set_keyring(k)
    return k


def cfg_text():
    p = settings.home_dir() / "config.json"
    return p.read_text(encoding="utf-8") if p.exists() else ""


def test_saved_in_keychain_not_in_any_file(mem):
    assert ss.available()
    assert ss.save_token("hf_SECRET123") == "keychain"
    assert mem.d[("BraidLM", "huggingface-token")] == "hf_SECRET123"
    assert ss.get_token() == "hf_SECRET123"
    for f in settings.home_dir().rglob("*"):
        if f.is_file():
            assert "hf_SECRET123" not in f.read_text(errors="ignore")


def test_no_keychain_means_session_only_and_nothing_on_disk():
    keyring.set_keyring(fail.Keyring())
    assert not ss.available()
    assert ss.save_token("hf_SECRET123") == "session"
    assert ss.get_token() == "hf_SECRET123"                    # usable this session
    assert "hf_SECRET123" not in cfg_text()
    ss._reset_for_tests()
    assert ss.get_token() is None                              # gone after a "restart" (session cleared)


def test_remember_unticked_keeps_it_out_of_the_keychain(mem):
    assert ss.save_token("hf_SECRET123", remember=False) == "session"
    assert mem.d == {}


def test_legacy_plaintext_token_is_migrated_and_erased(mem):
    settings.set_value("hf_token", "hf_OLD")
    settings.set_value("last_model", "x")
    assert ss.legacy_plaintext_present()
    assert ss.get_token() == "hf_OLD"
    assert mem.d[("BraidLM", "huggingface-token")] == "hf_OLD"
    assert "hf_OLD" not in cfg_text() and "hf_token" not in json.loads(cfg_text())
    assert json.loads(cfg_text())["last_model"] == "x"         # other settings survive
    assert not ss.legacy_plaintext_present()


def test_legacy_token_is_left_alone_and_reported_without_a_keychain():
    keyring.set_keyring(fail.Keyring())
    settings.set_value("hf_token", "hf_OLD")
    assert ss.get_token() == "hf_OLD" and ss.legacy_plaintext_present()   # not silently destroyed


def test_forget_removes_everywhere(mem):
    settings.set_value("hf_token", "hf_OLD")
    ss.save_token("hf_NEW")
    ss.forget_token()
    assert mem.d == {} and ss.get_token() is None and "hf_" not in cfg_text()


def test_keychain_errors_fall_back_to_session(mem):
    def boom(*a): raise RuntimeError("locked")
    mem.set_password = boom
    assert ss.save_token("hf_SECRET123") == "session"
    assert ss.get_token() == "hf_SECRET123"


def test_browser_uses_token_and_clears_field(ollama, hf, mem, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    import hardware
    from model_browser import ModelBrowser
    from ollama_client import OllamaClient
    b = ModelBrowser(OllamaClient(ollama.url), hardware.Hardware(8 * 1024 ** 3, 4 * 1024 ** 3))
    b.token.setText("hf_SECRET123")
    hub = b._hub()
    assert hub.token == "hf_SECRET123" and b.token.text() == ""
    assert mem.d[("BraidLM", "huggingface-token")] == "hf_SECRET123"
    assert b._hub().token == "hf_SECRET123"                    # later calls read it from the keychain
    assert "system keychain" in b.token_note.text()
    b._forget_token()
    assert b._hub().token is None and mem.d == {}
    b.close()
