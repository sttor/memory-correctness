"""Tests for compiler key parameter and sidecar resolution."""
import os
from unittest.mock import patch

from memory_correctness.compiler import MemoryCorrectnessCompiler
from memory_correctness.sidecar.sqlite import SQLiteSidecar
from memory_correctness.sidecar.remote import RemoteSidecar
from memory_correctness.stores.dict_store import DictStore


def _store():
    return DictStore(memories=[])


def test_default_sidecar_is_sqlite():
    """No key, no sidecar → SQLiteSidecar."""
    compiler = MemoryCorrectnessCompiler(
        store=_store(), sidecar=SQLiteSidecar(":memory:")
    )
    assert isinstance(compiler.sidecar, SQLiteSidecar)


def test_key_creates_remote_sidecar():
    """Passing key= should auto-create RemoteSidecar."""
    compiler = MemoryCorrectnessCompiler(
        store=_store(),
        key="sk-test-key-123",
        sidecar=None,
    )
    assert isinstance(compiler.sidecar, RemoteSidecar)
    assert compiler.sidecar._key == "sk-test-key-123"


def test_env_var_creates_remote_sidecar():
    """ENQUEUE_API_KEY env var should auto-create RemoteSidecar."""
    with patch.dict(os.environ, {"ENQUEUE_API_KEY": "sk-env-key"}):
        compiler = MemoryCorrectnessCompiler(store=_store())
    assert isinstance(compiler.sidecar, RemoteSidecar)
    assert compiler.sidecar._key == "sk-env-key"


def test_explicit_sidecar_overrides_key():
    """Explicit sidecar= should take priority over key=."""
    explicit = SQLiteSidecar(":memory:")
    compiler = MemoryCorrectnessCompiler(
        store=_store(),
        key="sk-should-be-ignored",
        sidecar=explicit,
    )
    assert compiler.sidecar is explicit
    assert isinstance(compiler.sidecar, SQLiteSidecar)


def test_remote_sidecar_base_url_default():
    """RemoteSidecar should default to api.enqueueai.com."""
    sidecar = RemoteSidecar(key="sk-test")
    assert "api.enqueueai.com" in sidecar._base_url


def test_remote_sidecar_custom_base_url():
    """RemoteSidecar should accept a custom base URL."""
    sidecar = RemoteSidecar(key="sk-test", base_url="https://custom.api.com")
    assert sidecar._base_url == "https://custom.api.com"


def test_remote_sidecar_env_url():
    """RemoteSidecar should read ENQUEUE_API_URL env var."""
    with patch.dict(os.environ, {"ENQUEUE_API_URL": "https://staging.api.com"}):
        sidecar = RemoteSidecar(key="sk-test")
    assert sidecar._base_url == "https://staging.api.com"


def test_remote_sidecar_requires_key():
    """RemoteSidecar should raise ValueError without a key."""
    try:
        RemoteSidecar(key="")
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "API key is required" in str(e)
