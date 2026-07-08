from memory_correctness.compiler import MemoryCorrectnessCompiler
from memory_correctness.sidecar.sqlite import SQLiteSidecar
from memory_correctness.stores.dict_store import DictStore


def _store():
    return DictStore(memories=[])


def test_default_sidecar_is_sqlite():
    compiler = MemoryCorrectnessCompiler(store=_store())

    assert isinstance(compiler.sidecar, SQLiteSidecar)


def test_explicit_sidecar_overrides_default():
    explicit = SQLiteSidecar(":memory:")

    compiler = MemoryCorrectnessCompiler(
        store=_store(),
        sidecar=explicit,
    )

    assert compiler.sidecar is explicit
