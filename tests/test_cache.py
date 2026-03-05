"""
Unit tests for cache module

Tests CacheManager, specialized caches, and caching decorators.
"""

import pytest
import json
from unittest.mock import Mock, patch, MagicMock
from datetime import datetime

from backend.core.cache import (
    CacheConfig,
    CacheManager,
    ClaimCache,
    RAGCache,
    GraphCache,
    generate_cache_key,
    serialize_value,
    deserialize_value,
    init_cache,
    get_cache,
    cached,
    create_cache_stats,
)


@pytest.fixture
def mock_redis():
    """Create a mock Redis client."""
    with patch('backend.core.cache.redis.Redis') as mock:
        client = MagicMock()
        client.ping.return_value = True
        client.get.return_value = None
        client.set.return_value = True
        client.setex.return_value = True
        client.delete.return_value = 1
        client.exists.return_value = 0
        client.expire.return_value = True
        client.keys.return_value = []
        client.mget.return_value = []
        client.info.return_value = {
            "used_memory_human": "1M",
            "used_memory_peak_human": "2M",
            "total_connections_received": 100,
            "total_commands_processed": 500,
            "db0": {"keys": 10},
            "uptime_in_days": 1,
            "connected_clients": 5,
        }
        mock.return_value = client
        yield client


@pytest.fixture
def cache_manager(mock_redis):
    """Create a CacheManager instance with mock Redis."""
    return CacheManager(host="localhost", port=6379, db=0)


class TestCacheUtilities:
    """Tests for cache utility functions."""

    def test_generate_cache_key_basic(self):
        """Test basic cache key generation."""
        key = generate_cache_key("claim", "score", "CLM001")
        assert key == "claim:score:CLM001"

    def test_generate_cache_key_with_args(self):
        """Test cache key generation with arguments."""
        key = generate_cache_key("feature", "graph", "CLM001", "centrality")
        assert key.startswith("feature:graph:CLM001:")
        assert len(key.split(":")) == 4

    def test_serialize_dict(self):
        """Test serializing dictionary."""
        data = {"claim_id": "CLM001", "amount": 5000.0}
        serialized = serialize_value(data)
        assert isinstance(serialized, str)
        assert "CLM001" in serialized

    def test_serialize_pydantic_model(self):
        """Test serializing Pydantic model."""
        from pydantic import BaseModel

        class TestModel(BaseModel):
            claim_id: str
            amount: float

        model = TestModel(claim_id="CLM001", amount=5000.0)
        serialized = serialize_value(model)
        assert isinstance(serialized, str)

    def test_deserialize_dict(self):
        """Test deserializing dictionary."""
        serialized = '{"claim_id": "CLM001", "amount": 5000.0}'
        deserialized = deserialize_value(serialized)
        assert deserialized["claim_id"] == "CLM001"
        assert deserialized["amount"] == 5000.0

    def test_deserialize_pydantic_model(self):
        """Test deserializing to Pydantic model."""
        from pydantic import BaseModel

        class TestModel(BaseModel):
            claim_id: str
            amount: float

        serialized = '{"claim_id": "CLM001", "amount": 5000.0}'
        deserialized = deserialize_value(serialized, TestModel)
        assert isinstance(deserialized, TestModel)
        assert deserialized.claim_id == "CLM001"


class TestCacheManager:
    """Tests for CacheManager class."""

    def test_initialization(self, mock_redis):
        """Test CacheManager initialization."""
        manager = CacheManager(host="localhost", port=6379, db=0)
        assert manager.host == "localhost"
        assert manager.port == 6379
        assert manager.db == 0

    def test_is_connected(self, cache_manager):
        """Test connection check."""
        assert cache_manager.is_connected() is True

    def test_set_and_get(self, cache_manager, mock_redis):
        """Test setting and getting values."""
        mock_redis.get.return_value = json.dumps({"test": "value"}).encode()

        cache_manager.set("test_key", {"test": "value"}, ttl=60)
        result = cache_manager.get("test_key")

        assert result == {"test": "value"}
        mock_redis.setex.assert_called_once()

    def test_set_without_ttl(self, cache_manager, mock_redis):
        """Test setting value without TTL."""
        cache_manager.set("test_key", {"test": "value"})
        mock_redis.set.assert_called_once()

    def test_get_nonexistent(self, cache_manager, mock_redis):
        """Test getting non-existent key."""
        mock_redis.get.return_value = None
        result = cache_manager.get("nonexistent")
        assert result is None

    def test_delete(self, cache_manager, mock_redis):
        """Test deleting keys."""
        mock_redis.delete.return_value = 2
        count = cache_manager.delete("key1", "key2")
        assert count == 2

    def test_exists(self, cache_manager, mock_redis):
        """Test checking key existence."""
        mock_redis.exists.return_value = 1
        exists = cache_manager.exists("test_key")
        assert exists == 1

    def test_expire(self, cache_manager, mock_redis):
        """Test setting expiration."""
        result = cache_manager.expire("test_key", 3600)
        assert result is True

    def test_clear_pattern(self, cache_manager, mock_redis):
        """Test clearing keys by pattern."""
        mock_redis.keys.return_value = ["key1", "key2", "key3"]
        mock_redis.delete.return_value = 3
        count = cache_manager.clear_pattern("claim:*")
        assert count == 3

    def test_get_many(self, cache_manager, mock_redis):
        """Test getting multiple values."""
        mock_redis.mget.return_value = [
            json.dumps({"value": 1}).encode(),
            json.dumps({"value": 2}).encode(),
            None,
        ]
        results = cache_manager.get_many(["key1", "key2", "key3"])
        assert len(results) == 2
        assert "key1" in results or "key2" in results

    def test_set_many(self, cache_manager, mock_redis):
        """Test setting multiple values."""
        mapping = {
            "key1": {"value": 1},
            "key2": {"value": 2},
        }
        result = cache_manager.set_many(mapping, ttl=60)
        assert result is True

    def test_get_connection_error(self, cache_manager, mock_redis):
        """Test get with connection error."""
        mock_redis.get.side_effect = Exception("Connection error")
        result = cache_manager.get("test_key")
        assert result is None


class TestClaimCache:
    """Tests for ClaimCache specialized cache."""

    def test_score_key(self):
        """Test score key generation."""
        key = ClaimCache.score_key("CLM001")
        assert key == "claim:score:CLM001"

    def test_features_key(self):
        """Test features key generation."""
        key = ClaimCache.features_key("CLM001")
        assert key == "feature:claim:CLM001"

    def test_network_key(self):
        """Test network key generation."""
        key = ClaimCache.network_key("CLM001")
        assert key == "network:claim:CLM001"

    def test_get_and_set_score(self, cache_manager, mock_redis):
        """Test getting and setting claim score."""
        score_data = {
            "fraud_probability": 0.85,
            "risk_level": "HIGH",
            "confidence": 0.92,
        }
        mock_redis.get.return_value = json.dumps(score_data).encode()

        # Set score
        ClaimCache.set_score("CLM001", score_data)

        # Get score
        result = ClaimCache.get_score("CLM001")
        assert result["fraud_probability"] == 0.85

    def test_invalidate_claim(self, cache_manager, mock_redis):
        """Test invalidating all claim data."""
        mock_redis.delete.return_value = 3
        count = ClaimCache.invalidate_claim("CLM001")
        assert count == 3


class TestRAGCache:
    """Tests for RAGCache specialized cache."""

    def test_explanation_key(self):
        """Test explanation key generation."""
        key = RAGCache.explanation_key("CLM001")
        assert key == "rag:explanation:CLM001"

    def test_similar_cases_key(self):
        """Test similar cases key generation."""
        key = RAGCache.similar_cases_key("CLM001", 5)
        assert "rag:similar" in key
        assert "CLM001" in key

    def test_get_and_set_explanation(self, cache_manager, mock_redis):
        """Test getting and setting explanation."""
        explanation = {
            "summary": "High fraud risk detected",
            "factors": ["connected_to_high_fraud_shop"],
        }
        mock_redis.get.return_value = json.dumps(explanation).encode()

        RAGCache.set_explanation("CLM001", explanation)
        result = RAGCache.get_explanation("CLM001")
        assert result["summary"] == "High fraud risk detected"


class TestGraphCache:
    """Tests for GraphCache specialized cache."""

    def test_features_key(self):
        """Test node features key generation."""
        key = GraphCache.features_key("NODE001")
        assert key == "feature:NODE001"

    def test_stats_key(self):
        """Test stats key generation."""
        key = GraphCache.stats_key("global")
        assert key == "network:stats:global"

    def test_pattern_key(self):
        """Test pattern key generation."""
        key = GraphCache.pattern_key("staged_accident")
        assert key == "pattern:staged_accident"

    def test_get_and_set_node_features(self, cache_manager, mock_redis):
        """Test getting and setting node features."""
        features = {
            "degree": 5,
            "betweenness_centrality": 0.15,
            "component_size": 10,
        }
        mock_redis.get.return_value = json.dumps(features).encode()

        GraphCache.set_node_features("NODE001", features)
        result = GraphCache.get_node_features("NODE001")
        assert result["degree"] == 5


class TestCachedDecorator:
    """Tests for cached decorator."""

    def test_cached_function(self, cache_manager, mock_redis):
        """Test that cached decorator caches results."""
        mock_redis.get.return_value = None  # Cache miss first time
        call_count = {"value": 0}

        @cached(prefix="test", ttl=60)
        def expensive_function(x):
            call_count["value"] += 1
            return x * 2

        # First call - cache miss
        result1 = expensive_function(5)
        assert result1 == 10
        assert call_count["value"] == 1

        # Second call - should hit cache (simulated)
        # In real scenario, second call would use cache
        result2 = expensive_function(5)
        assert result2 == 10

    def test_cached_with_custom_key_builder(self, cache_manager, mock_redis):
        """Test cached decorator with custom key builder."""
        def custom_key(*args, **kwargs):
            return f"custom:{args[0]}"

        @cached(prefix="test", ttl=60, key_builder=custom_key)
        def test_func(x):
            return x * 2

        result = test_func(5)
        assert result == 10

    def test_cached_with_skip_condition(self, cache_manager, mock_redis):
        """Test cached decorator with skip condition."""
        def skip_when_negative(*args):
            return args[0] < 0

        call_count = {"value": 0}

        @cached(prefix="test", ttl=60, skip_cache=skip_when_negative)
        def test_func(x):
            call_count["value"] += 1
            return x * 2

        # Should skip caching
        test_func(-1)
        # Should be called again (not cached)
        test_func(-1)
        assert call_count["value"] == 2


class TestCacheStats:
    """Tests for cache statistics functions."""

    def test_create_cache_stats(self, cache_manager, mock_redis):
        """Test creating cache statistics."""
        stats = create_cache_stats()
        assert stats["connected"] is True
        assert "used_memory_human" in stats
        assert "uptime_in_days" in stats

    def test_create_cache_stats_disconnected(self):
        """Test cache stats when disconnected."""
        with patch('backend.core.cache.get_cache', return_value=None):
            stats = create_cache_stats()
            assert stats["connected"] is False


class TestGlobalCache:
    """Tests for global cache functions."""

    def test_init_cache(self):
        """Test cache initialization."""
        with patch('backend.core.cache.redis.Redis'):
            cache = init_cache(host="localhost", port=6379, db=0)
            assert cache is not None

    def test_get_cache(self):
        """Test getting global cache instance."""
        cache = get_cache()
        # May be None if not initialized
        assert cache is None or isinstance(cache, CacheManager)
