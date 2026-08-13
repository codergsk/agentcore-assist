"""Tests for to_dict / from_dict serialization."""
import json
import time

import pytest

from memory.memory_item import MemoryItem, MemoryType
from memory.agent_memory import AgentMemorySystem


class TestMemoryItemSerialization:
    def test_round_trip(self):
        item = MemoryItem(
            content="test content",
            memory_type=MemoryType.EPISODIC,
            salience=0.8,
            tags=["aws", "s3"],
        )
        item.touch()
        item.touch()

        data = item.to_dict()
        restored = MemoryItem.from_dict(data)

        assert restored.id == item.id
        assert restored.content == item.content
        assert restored.memory_type == item.memory_type
        assert restored.salience == item.salience
        assert restored.created_at == item.created_at
        assert restored.last_accessed_at == item.last_accessed_at
        assert restored.access_count == item.access_count
        assert restored.tags == item.tags
        assert restored._stability == item._stability

    def test_json_serializable(self):
        item = MemoryItem(content="hello", memory_type=MemoryType.SEMANTIC)
        data = item.to_dict()
        serialized = json.dumps(data)
        assert isinstance(serialized, str)
        assert json.loads(serialized) == data


class TestAgentMemorySystemSerialization:
    def test_to_dict_has_three_tiers(self):
        sys = AgentMemorySystem(working_capacity=5, episodic_capacity=20, semantic_capacity=50)
        sys.remember("scratch", MemoryType.WORKING, salience=0.5)
        sys.remember("event", MemoryType.EPISODIC, salience=0.7)
        sys.remember("fact", MemoryType.SEMANTIC, salience=0.9)

        data = sys.to_dict()
        assert set(data.keys()) == {"working", "episodic", "semantic"}
        assert len(data["working"]) == 1
        assert len(data["episodic"]) == 1
        assert len(data["semantic"]) == 1

    def test_json_serializable(self):
        sys = AgentMemorySystem()
        sys.remember("hello", MemoryType.WORKING)
        sys.remember("world", MemoryType.SEMANTIC, tags=["greeting"])
        data = sys.to_dict()
        serialized = json.dumps(data)
        assert isinstance(serialized, str)

    def test_round_trip_preserves_all_items(self):
        sys = AgentMemorySystem(working_capacity=10, episodic_capacity=20, semantic_capacity=50)
        sys.remember("working item 1", MemoryType.WORKING, salience=0.3, tags=["temp"])
        sys.remember("working item 2", MemoryType.WORKING, salience=0.6)
        sys.remember("episodic event", MemoryType.EPISODIC, salience=0.7, tags=["meeting"])
        sys.remember("semantic fact", MemoryType.SEMANTIC, salience=0.9, tags=["aws", "s3"])
        sys.remember("procedure", MemoryType.PROCEDURAL, salience=0.85)

        data = sys.to_dict()
        restored = AgentMemorySystem.from_dict(data)

        assert restored.working.size == sys.working.size
        assert restored.episodic.size == sys.episodic.size
        assert restored.semantic.size == sys.semantic.size

    def test_round_trip_preserves_metadata(self):
        sys = AgentMemorySystem()
        item = sys.remember("important", MemoryType.EPISODIC, salience=0.95, tags=["critical"])
        item.touch()
        item.touch()
        item.touch()

        data = sys.to_dict()
        restored = AgentMemorySystem.from_dict(data)

        restored_items = restored.episodic.all_items()
        assert len(restored_items) == 1
        r = restored_items[0]
        assert r.id == item.id
        assert r.content == item.content
        assert r.salience == item.salience
        assert r.tags == item.tags
        assert r.access_count == item.access_count
        assert r.created_at == item.created_at
        assert r.last_accessed_at == item.last_accessed_at
        assert r._stability == item._stability

    def test_from_dict_empty(self):
        data = {"working": [], "episodic": [], "semantic": []}
        restored = AgentMemorySystem.from_dict(data)
        assert restored.working.size == 0
        assert restored.episodic.size == 0
        assert restored.semantic.size == 0

    def test_round_trip_recall_works(self):
        sys = AgentMemorySystem()
        sys.remember("AWS S3 bucket policy", MemoryType.SEMANTIC, salience=0.9, tags=["aws"])

        data = sys.to_dict()
        restored = AgentMemorySystem.from_dict(data)

        results = restored.recall("S3")
        assert len(results) == 1
        assert "S3" in str(results[0].content)
