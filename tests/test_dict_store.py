"""Tests for DictStore — provider field compatibility."""
from memory_correctness.stores.dict_store import DictStore


def test_dict_store_text_field():
    """Standard 'text' field should work."""
    store = DictStore(memories=[
        {"id": "1", "text": "Hello world", "score": 0.9},
    ])
    results = store.search(user_id="u1", query="hello")
    assert len(results) == 1
    assert results[0]["text"] == "Hello world"


def test_dict_store_mem0_memory_field():
    """Mem0's 'memory' field should be picked up."""
    store = DictStore(memories=[
        {"id": "1", "memory": "User prefers Python.", "score": 0.9},
    ])
    results = store.search(user_id="u1", query="python")
    assert len(results) == 1
    assert results[0]["text"] == "User prefers Python."


def test_dict_store_zep_fact_field():
    """Zep's 'fact' field should be picked up."""
    store = DictStore(memories=[
        {"id": "1", "fact": "User speaks French.", "score": 0.8},
    ])
    results = store.search(user_id="u1", query="french")
    assert len(results) == 1
    assert results[0]["text"] == "User speaks French."


def test_dict_store_supermemory_content_field():
    """Supermemory's 'content' field should be picked up."""
    store = DictStore(memories=[
        {"id": "1", "content": "Likes hiking.", "score": 0.7},
    ])
    results = store.search(user_id="u1", query="hiking")
    assert len(results) == 1
    assert results[0]["text"] == "Likes hiking."


def test_dict_store_missing_text_empty():
    """Missing text fields should return empty."""
    store = DictStore(memories=[
        {"id": "1", "score": 0.5},
    ])
    results = store.search(user_id="u1", query="anything")
    assert len(results) == 1
    assert results[0]["text"] == ""


def test_dict_store_add_and_search():
    """add() should make memory searchable."""
    store = DictStore(memories=[])
    store.add(user_id="u1", text="New memory", metadata={"kind": "fact"})
    results = store.search(user_id="u1", query="memory")
    assert len(results) == 1
    assert results[0]["text"] == "New memory"


def test_dict_store_delete():
    """delete() should remove the memory."""
    store = DictStore(memories=[
        {"id": "m1", "text": "To be deleted", "score": 0.9},
    ])
    store.delete("m1")
    results = store.search(user_id="u1", query="deleted")
    assert len(results) == 0


def test_dict_store_update():
    """update() should modify metadata."""
    store = DictStore(memories=[
        {"id": "m1", "text": "Original", "score": 0.9, "metadata": {"kind": "fact"}},
    ])
    result = store.update("m1", {"kind": "preference"})
    assert result["updated"] is True


def test_dict_store_limit():
    """search() should respect the limit parameter."""
    memories = [{"id": f"m{i}", "text": f"Memory {i}", "score": 0.5} for i in range(20)]
    store = DictStore(memories=memories)
    results = store.search(user_id="u1", query="", limit=5)
    assert len(results) == 5


def test_dict_store_search_scoring():
    """Matching text should boost score."""
    store = DictStore(memories=[
        {"id": "1", "text": "Python is great", "score": 0.3},
        {"id": "2", "text": "JavaScript is fast", "score": 0.9},
    ])
    results = store.search(user_id="u1", query="python")
    # "Python" match should boost score of m1 to at least 0.7
    python_result = [r for r in results if r["id"] == "1"][0]
    assert python_result["score"] >= 0.7
