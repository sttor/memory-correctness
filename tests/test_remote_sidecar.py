"""Tests for compiler key parameter and sidecar resolution."""
import os
from unittest.mock import patch

from memory_correctness.compiler import MemoryCorrectnessCompiler
from memory_correctness.sidecar.sqlite import SQLiteSidecar
from memory_correctness.sidecar.remote import RemoteSidecar
from memory_correctness.stores.dict_store import DictStore


def _store():
    return DictStore(memories=[])


class CapturingRemoteSidecar(RemoteSidecar):
    def __init__(self):
        super().__init__(key="sk-test", base_url="https://api.test")
        self.calls = []

    def _request(self, method, path, body=None):
        self.calls.append((method, path, body))
        if path.startswith("/meta/user/"):
            return {"items": []}
        return {"id": "ok"}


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


def test_remote_sidecar_encodes_lookup_query_params():
    sidecar = CapturingRemoteSidecar()

    sidecar.get("pg/vector", "mem id&1")

    assert sidecar.calls == [
        (
            "GET",
            "/meta?backend=pg%2Fvector&backend_memory_id=mem+id%261",
            None,
        )
    ]


def test_remote_sidecar_encodes_path_ids():
    sidecar = CapturingRemoteSidecar()

    sidecar.get_by_id("meta/id 1")
    sidecar.update("meta/id 2", {"status": "silent"})

    assert sidecar.calls == [
        ("GET", "/meta/meta%2Fid%201", None),
        ("PATCH", "/meta/meta%2Fid%202", {"status": "silent"}),
    ]


def test_remote_sidecar_encodes_list_user_path_and_query():
    sidecar = CapturingRemoteSidecar()

    result = sidecar.list_for_user(
        "user/id 1",
        backend="pg/vector",
        status="active&safe",
        limit=25,
    )

    assert result == []
    assert sidecar.calls == [
        (
            "GET",
            "/meta/user/user%2Fid%201?limit=25&backend=pg%2Fvector&status=active%26safe",
            None,
        )
    ]
