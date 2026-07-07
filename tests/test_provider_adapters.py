"""Provider adapter tests for metadata/scoping compatibility."""

from types import SimpleNamespace

from memory_correctness.stores.mem0 import Mem0Store
from memory_correctness.stores.supermemory import SupermemoryStore
from memory_correctness.stores.weaviate import _decode_metadata_json


class FakeMem0Client:
    def __init__(self):
        self.search_kwargs = None
        self.add_kwargs = None

    def search(self, **kwargs):
        self.search_kwargs = kwargs
        return {
            "results": [
                {
                    "id": "m1",
                    "memory": "User prefers short answers.",
                    "score": 0.9,
                    "metadata": {
                        "subject": "user.answer_style",
                        "predicate": "prefers",
                        "object": "short",
                        "source": "explicit_user_statement",
                    },
                    "created_at": "2026-07-01T00:00:00Z",
                    "updated_at": "2026-07-02T00:00:00Z",
                }
            ]
        }

    def add(self, **kwargs):
        self.add_kwargs = kwargs
        return {"id": "m2"}

    def update(self, **kwargs):
        return kwargs

    def delete(self, **kwargs):
        return kwargs


def test_mem0_search_wraps_logical_filters_with_user_scope():
    client = FakeMem0Client()
    store = Mem0Store(client)

    results = store.search(
        user_id="u1",
        query="style",
        filters={"OR": [{"categories": {"contains": "preference"}}]},
    )

    assert client.search_kwargs["filters"] == {
        "AND": [
            {"user_id": "u1"},
            {"OR": [{"categories": {"contains": "preference"}}]},
        ]
    }
    assert results[0]["created_at"] == "2026-07-01T00:00:00Z"
    assert results[0]["updated_at"] == "2026-07-02T00:00:00Z"


def test_mem0_add_uses_message_list_and_preserves_metadata():
    client = FakeMem0Client()
    store = Mem0Store(client)

    store.add(
        user_id="u1",
        text="User prefers Python.",
        metadata={"subject": "user.language"},
    )

    assert client.add_kwargs["messages"] == [
        {"role": "user", "content": "User prefers Python."}
    ]
    assert client.add_kwargs["user_id"] == "u1"
    assert client.add_kwargs["metadata"] == {"subject": "user.language"}


class FakeSupermemorySearch:
    def __init__(self):
        self.documents_kwargs = None

    def documents(self, **kwargs):
        self.documents_kwargs = kwargs
        return {
            "results": [
                {
                    "documentId": "doc1",
                    "content": "Use Postgres for this project.",
                    "score": 0.8,
                    "metadata": {"subject": "project.database"},
                    "createdAt": "2026-07-01T00:00:00Z",
                }
            ]
        }


class FakeSupermemoryClient:
    def __init__(self):
        self.search = FakeSupermemorySearch()
        self.add_kwargs = None
        self.documents = SimpleNamespace(
            update=lambda *args, **kwargs: {"args": args, "kwargs": kwargs},
            delete=lambda **kwargs: kwargs,
        )

    def add(self, **kwargs):
        self.add_kwargs = kwargs
        return {"id": "doc2", "status": "queued"}


def test_supermemory_search_uses_documents_method_and_preserves_metadata():
    client = FakeSupermemoryClient()
    store = SupermemoryStore(client)

    results = store.search("u1", "database", filters={"AND": [{"key": "x", "value": "y"}]})

    assert client.search.documents_kwargs == {
        "q": "database",
        "limit": 80,
        "container_tags": ["u1"],
        "filters": {"AND": [{"key": "x", "value": "y"}]},
    }
    assert results[0]["id"] == "doc1"
    assert results[0]["metadata"] == {"subject": "project.database"}
    assert results[0]["created_at"] == "2026-07-01T00:00:00Z"


def test_supermemory_add_passes_container_tags_and_metadata():
    client = FakeSupermemoryClient()
    store = SupermemoryStore(client)

    store.add("u1", "Memory text", metadata={"subject": "user.test"})

    assert client.add_kwargs == {
        "content": "Memory text",
        "container_tags": ["u1"],
        "metadata": {"subject": "user.test"},
    }


def test_weaviate_metadata_json_decoder():
    assert _decode_metadata_json('{"subject": "user.lang"}') == {
        "subject": "user.lang"
    }
    assert _decode_metadata_json("not json") == {}
