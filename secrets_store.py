"""
secrets_store.py: keeps the Hugging Face token out of plain-text files
========================================================================
The token is stored in the operating system's credential store through the
``keyring`` package:

    Windows  Credential Manager (encrypted for your Windows account)
    macOS    Keychain
    Linux    Secret Service (GNOME Keyring, KWallet, ...)

BraidLM deliberately does NOT invent its own encryption: a key kept next to the
encrypted file would only be obfuscation.  If no credential store is available
(common on minimal Linux installs), the token is kept in memory for the current
session only and is never written to disk.

An older BraidLM build saved the token as plain text in ``config.json``; it is
moved into the credential store (and erased from the file) the first time it is
read, or left untouched and reported if no store is available.

Not covered: another program running as *you* can ask the credential store for
the token, and the HF_TOKEN environment variable (also honoured) is not
protected by this module.
"""
from __future__ import annotations

import json
import threading

import settings

SERVICE = "BraidLM"
ACCOUNT = "huggingface-token"
_LEGACY_KEY = "hf_token"

_LOCK = threading.Lock()
_session_token: str | None = None
_cache: dict = {}                    # {"value": str|None} after the first store read


def _backend():
    try:
        import keyring
        from keyring.backends import fail
        kr = keyring.get_keyring()
    except Exception:
        return None
    if isinstance(kr, fail.Keyring):
        return None
    try:
        from keyring.backends import null          # present in recent keyring versions
        if isinstance(kr, null.Keyring):
            return None
    except Exception:
        pass
    return kr


def available() -> bool:
    return _backend() is not None


def backend_name() -> str:
    kr = _backend()
    return type(kr).__module__.split(".")[-2:][-1] + "." + type(kr).__name__ if kr else "none"


def legacy_plaintext_present() -> bool:
    return bool(settings.get(_LEGACY_KEY))


def _store_read() -> str | None:
    kr = _backend()
    if kr is None:
        return None
    try:
        import keyring
        return keyring.get_password(SERVICE, ACCOUNT)
    except Exception:
        return None


def get_token() -> str | None:
    """The saved token, or None.  Migrates a legacy plain-text token when it can."""
    global _session_token
    with _LOCK:
        if "value" not in _cache:
            _cache["value"] = _store_read()
        value = _cache["value"]
        legacy = settings.get(_LEGACY_KEY)
        if legacy:
            if available():
                try:
                    import keyring
                    keyring.set_password(SERVICE, ACCOUNT, legacy)
                    settings.set_value(_LEGACY_KEY, None)
                    cfg = settings.load()
                    if _LEGACY_KEY in cfg:                       # remove the key itself
                        cfg.pop(_LEGACY_KEY)
                        settings._cfg_path().write_text(json.dumps(cfg, indent=2), encoding="utf-8")
                    _cache["value"] = value = value or legacy
                except Exception:
                    value = value or legacy
            else:
                value = value or legacy
        return value or _session_token


def save_token(token: str, remember: bool = True) -> str:
    """Save ``token``.  Returns "keychain" if it went to the credential store,
    otherwise "session" (memory only).  It is never written to a file."""
    global _session_token
    token = token.strip()
    with _LOCK:
        _session_token = token or None
        if token and remember and available():
            try:
                import keyring
                keyring.set_password(SERVICE, ACCOUNT, token)
                _cache["value"] = token
                return "keychain"
            except Exception:
                pass
        return "session"


def forget_token() -> None:
    """Remove the token everywhere BraidLM may have put it."""
    global _session_token
    with _LOCK:
        _session_token = None
        _cache["value"] = None
        if available():
            try:
                import keyring
                keyring.delete_password(SERVICE, ACCOUNT)
            except Exception:
                pass
        cfg = settings.load()
        if _LEGACY_KEY in cfg:
            cfg.pop(_LEGACY_KEY)
            settings._cfg_path().write_text(json.dumps(cfg, indent=2), encoding="utf-8")


def _reset_for_tests() -> None:
    global _session_token
    _session_token = None
    _cache.clear()
