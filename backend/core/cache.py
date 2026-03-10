"""
Redis Caching Layer

Provides distributed caching for frequently accessed data including
claim scores, graph features, and RAG results.
"""

import hashlib
import json
import logging
from functools import wraps
from typing import Any, Callable, Dict, List, Optional, Tuple, TypeVar, Union
from datetime import timedelta

import redis
from redis import Redis
from pydantic import BaseModel

logger = logging.getLogger(__name__)

T = TypeVar('T')


class CacheConfig:
    """Cache configuration settings."""

    # Default TTL values (in seconds)
    DEFAULT_TTL = 3600  # 1 hour
    CLAIM_SCORE_TTL = 1800  # 30 minutes
    GRAPH_FEATURES_TTL = 7200  # 2 hours
    RAG_RESULT_TTL = 3600  # 1 hour
    NETWORK_STATS_TTL = 600  # 10 minutes
    SIMILAR_CASES_TTL = 1800  # 30 minutes

    # Cache key prefixes
    CLAIM_PREFIX = "claim"
    FEATURE_PREFIX = "feature"
    RAG_PREFIX = "rag"
    NETWORK_PREFIX = "network"
    PATTERN_PREFIX = "pattern"
    USER_PREFIX = "user"

    # Connection settings
    DEFAULT_HOST = "localhost"
    DEFAULT_PORT = 6379
    DEFAULT_DB = 0
    DEFAULT_MAX_CONNECTIONS = 50


def generate_cache_key(prefix: str, identifier: str, *args: Any) -> str:
    """
    Generate a consistent cache key from prefix and arguments.

    Args:
        prefix: Cache key prefix (e.g., "claim", "feature")
        identifier: Unique identifier for the cached item
        *args: Additional arguments to include in the key

    Returns:
        A consistent cache key string

    Examples:
        >>> generate_cache_key("claim", "score", "CLM001")
        'claim:score:CLM001'
        >>> generate_cache_key("feature", "graph", "CLM001", "centrality")
        'feature:graph:CLM001:centrality'
    """
    # Hash complex arguments to keep keys manageable
    if args:
        args_hash = hashlib.sha256(
            json.dumps(args, sort_keys=True, default=str).encode()
        ).hexdigest()[:8]
        return f"{prefix}:{identifier}:{args_hash}"
    return f"{prefix}:{identifier}"


def serialize_value(value: Any) -> str:
    """
    Serialize a value for storage in Redis.

    Args:
        value: Value to serialize

    Returns:
        JSON string representation

    Raises:
        TypeError: If value cannot be JSON serialized
    """
    if isinstance(value, BaseModel):
        return value.model_dump_json()
    return json.dumps(value, default=str)


def deserialize_value(value: str, as_type: Optional[type] = None) -> Any:
    """
    Deserialize a value from Redis.

    Args:
        value: JSON string to deserialize
        as_type: Optional type to deserialize into (e.g., Pydantic model)

    Returns:
        Deserialized value

    Raises:
        json.JSONDecodeError: If value is not valid JSON
    """
    if as_type and isinstance(as_type, type) and issubclass(as_type, BaseModel):
        return as_type.model_validate_json(value)
    return json.loads(value)


class CacheManager:
    """
    Redis cache manager for distributed caching.

    Provides methods for caching, retrieving, and invalidating data
    with automatic serialization and deserialization.

    Example:
        >>> cache = CacheManager(host="localhost", port=6379)
        >>> cache.set("claim:score:CLM001", {"fraud_probability": 0.85}, ttl=1800)
        >>> score = cache.get("claim:score:CLM001")
        >>> cache.delete("claim:score:CLM001")
    """

    def __init__(
        self,
        host: str = CacheConfig.DEFAULT_HOST,
        port: int = CacheConfig.DEFAULT_PORT,
        db: int = CacheConfig.DEFAULT_DB,
        password: Optional[str] = None,
        max_connections: int = CacheConfig.DEFAULT_MAX_CONNECTIONS,
        decode_responses: bool = True,
    ):
        """
        Initialize cache manager.

        Args:
            host: Redis host
            port: Redis port
            db: Redis database number
            password: Optional Redis password
            max_connections: Maximum connection pool size
            decode_responses: Automatically decode responses to strings
        """
        self.host = host
        self.port = port
        self.db = db
        self.password = password

        try:
            self._client: Redis = redis.Redis(
                host=host,
                port=port,
                db=db,
                password=password,
                decode_responses=decode_responses,
                socket_connect_timeout=5,
                socket_timeout=5,
                max_connections=max_connections,
                health_check_interval=30,
            )
            # Test connection
            self._client.ping()
            logger.info(f"Connected to Redis at {host}:{port}/{db}")
        except redis.ConnectionError as e:
            logger.error(f"Failed to connect to Redis: {e}")
            self._client = None
            raise

    @property
    def client(self) -> Redis:
        """Get Redis client, raise error if not connected."""
        if self._client is None:
            raise RuntimeError("Redis client not initialized")
        return self._client

    def is_connected(self) -> bool:
        """Check if Redis connection is alive."""
        try:
            return self._client is not None and self._client.ping()
        except redis.RedisError:
            return False

    def set(
        self,
        key: str,
        value: Any,
        ttl: Optional[int] = None,
    ) -> bool:
        """
        Set a value in the cache.

        Args:
            key: Cache key
            value: Value to cache
            ttl: Time to live in seconds (optional)

        Returns:
            True if successful, False otherwise
        """
        if not self.is_connected():
            logger.warning("Redis not connected, skipping cache set")
            return False

        try:
            serialized = serialize_value(value)
            if ttl:
                return self.client.setex(key, ttl, serialized)
            return self.client.set(key, serialized)
        except (redis.RedisError, TypeError) as e:
            logger.error(f"Error setting cache key {key}: {e}")
            return False

    def get(
        self,
        key: str,
        as_type: Optional[type] = None,
    ) -> Optional[Any]:
        """
        Get a value from the cache.

        Args:
            key: Cache key
            as_type: Optional type to deserialize into

        Returns:
            Cached value or None if not found
        """
        if not self.is_connected():
            return None

        try:
            value = self.client.get(key)
            if value is None:
                return None
            return deserialize_value(value, as_type)
        except (redis.RedisError, json.JSONDecodeError) as e:
            logger.error(f"Error getting cache key {key}: {e}")
            return None

    def delete(self, *keys: str) -> int:
        """
        Delete keys from the cache.

        Args:
            *keys: Keys to delete

        Returns:
            Number of keys deleted
        """
        if not self.is_connected() or not keys:
            return 0

        try:
            return self.client.delete(*keys)
        except redis.RedisError as e:
            logger.error(f"Error deleting cache keys: {e}")
            return 0

    def exists(self, *keys: str) -> int:
        """
        Check if keys exist in the cache.

        Args:
            *keys: Keys to check

        Returns:
            Number of existing keys
        """
        if not self.is_connected():
            return 0

        try:
            return self.client.exists(*keys)
        except redis.RedisError as e:
            logger.error(f"Error checking cache key existence: {e}")
            return 0

    def expire(self, key: str, ttl: int) -> bool:
        """
        Set expiration time for a key.

        Args:
            key: Cache key
            ttl: Time to live in seconds

        Returns:
            True if successful
        """
        if not self.is_connected():
            return False

        try:
            return self.client.expire(key, ttl)
        except redis.RedisError as e:
            logger.error(f"Error setting expiration for {key}: {e}")
            return False

    def clear_pattern(self, pattern: str) -> int:
        """
        Clear all keys matching a pattern.

        Args:
            pattern: Key pattern (e.g., "claim:*")

        Returns:
            Number of keys deleted
        """
        if not self.is_connected():
            return 0

        try:
            keys = self.client.keys(pattern)
            if keys:
                return self.client.delete(*keys)
            return 0
        except redis.RedisError as e:
            logger.error(f"Error clearing pattern {pattern}: {e}")
            return 0

    def get_many(self, keys: List[str]) -> Dict[str, Any]:
        """
        Get multiple values from the cache.

        Args:
            keys: List of cache keys

        Returns:
            Dictionary mapping keys to their cached values
        """
        if not self.is_connected() or not keys:
            return {}

        try:
            values = self.client.mget(keys)
            result = {}
            for key, value in zip(keys, values):
                if value is not None:
                    try:
                        result[key] = deserialize_value(value)
                    except json.JSONDecodeError:
                        logger.warning(f"Failed to deserialize cache value for key: {key}")
            return result
        except redis.RedisError as e:
            logger.error(f"Error getting multiple cache keys: {e}")
            return {}

    def set_many(
        self,
        mapping: Dict[str, Any],
        ttl: Optional[int] = None,
    ) -> bool:
        """
        Set multiple values in the cache.

        Args:
            mapping: Dictionary of key-value pairs
            ttl: Optional time to live for all keys

        Returns:
            True if all operations succeeded
        """
        if not self.is_connected():
            return False

        try:
            pipe = self.client.pipeline()
            for key, value in mapping.items():
                serialized = serialize_value(value)
                if ttl:
                    pipe.setex(key, ttl, serialized)
                else:
                    pipe.set(key, serialized)
            pipe.execute()
            return True
        except (redis.RedisError, TypeError) as e:
            logger.error(f"Error setting multiple cache values: {e}")
            return False


# Global cache instance
_cache_manager: Optional[CacheManager] = None


def get_cache() -> Optional[CacheManager]:
    """Get the global cache manager instance."""
    return _cache_manager


def init_cache(
    host: str = CacheConfig.DEFAULT_HOST,
    port: int = CacheConfig.DEFAULT_PORT,
    db: int = CacheConfig.DEFAULT_DB,
    password: Optional[str] = None,
) -> Optional[CacheManager]:
    """
    Initialize the global cache manager.

    Args:
        host: Redis host
        port: Redis port
        db: Redis database number
        password: Optional Redis password

    Returns:
        CacheManager instance if successful, None otherwise
    """
    global _cache_manager

    try:
        _cache_manager = CacheManager(
            host=host,
            port=port,
            db=db,
            password=password,
        )
        return _cache_manager
    except redis.ConnectionError as e:
        logger.error(f"Failed to initialize cache: {e}")
        return None


def cached(
    prefix: str,
    ttl: int = CacheConfig.DEFAULT_TTL,
    key_builder: Optional[Callable[..., str]] = None,
    skip_cache: Optional[Callable[..., bool]] = None,
):
    """
    Decorator to cache function results.

    Args:
        prefix: Cache key prefix
        ttl: Time to live in seconds
        key_builder: Optional custom key builder function
        skip_cache: Optional function to determine when to skip caching

    Example:
        >>> @cached(prefix="claim", ttl=1800)
        ... def score_claim(claim_id: str):
        ...     # Expensive computation
        ...     return {"fraud_probability": 0.85}
    """

    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @wraps(func)
        def wrapper(*args, **kwargs) -> T:
            # Check if cache should be skipped
            if skip_cache and skip_cache(*args, **kwargs):
                return func(*args, **kwargs)

            # Build cache key
            if key_builder:
                cache_key = key_builder(*args, **kwargs)
            else:
                # Use first argument as identifier or "all" for no args
                identifier = args[0] if args else "all"
                cache_key = generate_cache_key(prefix, identifier, args[1:], kwargs)

            # Try to get from cache
            cache = get_cache()
            if cache:
                cached_value = cache.get(cache_key)
                if cached_value is not None:
                    logger.debug(f"Cache hit for key: {cache_key}")
                    return cached_value

            # Execute function and cache result
            result = func(*args, **kwargs)

            if cache:
                cache.set(cache_key, result, ttl=ttl)
                logger.debug(f"Cached result for key: {cache_key}")

            return result

        return wrapper

    return decorator


class ClaimCache:
    """Specialized cache for claim-related operations."""

    @staticmethod
    def score_key(claim_id: str) -> str:
        """Generate cache key for claim score."""
        return generate_cache_key(CacheConfig.CLAIM_PREFIX, "score", claim_id)

    @staticmethod
    def features_key(claim_id: str) -> str:
        """Generate cache key for claim features."""
        return generate_cache_key(CacheConfig.FEATURE_PREFIX, "claim", claim_id)

    @staticmethod
    def network_key(claim_id: str) -> str:
        """Generate cache key for claim network data."""
        return generate_cache_key(CacheConfig.NETWORK_PREFIX, "claim", claim_id)

    @staticmethod
    def get_score(claim_id: str) -> Optional[Dict[str, Any]]:
        """Get cached claim score."""
        cache = get_cache()
        if cache:
            return cache.get(ClaimCache.score_key(claim_id))
        return None

    @staticmethod
    def set_score(claim_id: str, score: Dict[str, Any]) -> bool:
        """Cache claim score."""
        cache = get_cache()
        if cache:
            return cache.set(
                ClaimCache.score_key(claim_id),
                score,
                ttl=CacheConfig.CLAIM_SCORE_TTL,
            )
        return False

    @staticmethod
    def invalidate_claim(claim_id: str) -> int:
        """Invalidate all cached data for a claim."""
        cache = get_cache()
        if cache:
            return cache.delete(
                ClaimCache.score_key(claim_id),
                ClaimCache.features_key(claim_id),
                ClaimCache.network_key(claim_id),
            )
        return 0


class RAGCache:
    """Specialized cache for RAG operations."""

    @staticmethod
    def explanation_key(claim_id: str) -> str:
        """Generate cache key for RAG explanation."""
        return generate_cache_key(CacheConfig.RAG_PREFIX, "explanation", claim_id)

    @staticmethod
    def similar_cases_key(claim_id: str, k: int = 5) -> str:
        """Generate cache key for similar cases."""
        return generate_cache_key(CacheConfig.RAG_PREFIX, "similar", claim_id, k)

    @staticmethod
    def get_explanation(claim_id: str) -> Optional[Dict[str, Any]]:
        """Get cached explanation."""
        cache = get_cache()
        if cache:
            return cache.get(RAGCache.explanation_key(claim_id))
        return None

    @staticmethod
    def set_explanation(claim_id: str, explanation: Dict[str, Any]) -> bool:
        """Cache explanation."""
        cache = get_cache()
        if cache:
            return cache.set(
                RAGCache.explanation_key(claim_id),
                explanation,
                ttl=CacheConfig.RAG_RESULT_TTL,
            )
        return False

    @staticmethod
    def get_similar_cases(claim_id: str, k: int = 5) -> Optional[List[Dict[str, Any]]]:
        """Get cached similar cases."""
        cache = get_cache()
        if cache:
            return cache.get(RAGCache.similar_cases_key(claim_id, k))
        return None

    @staticmethod
    def set_similar_cases(claim_id: str, cases: List[Dict[str, Any]], k: int = 5) -> bool:
        """Cache similar cases."""
        cache = get_cache()
        if cache:
            return cache.set(
                RAGCache.similar_cases_key(claim_id, k),
                cases,
                ttl=CacheConfig.SIMILAR_CASES_TTL,
            )
        return False


class GraphCache:
    """Specialized cache for graph-related operations."""

    @staticmethod
    def features_key(node_id: str) -> str:
        """Generate cache key for node features."""
        return generate_cache_key(CacheConfig.FEATURE_PREFIX, "node", node_id)

    @staticmethod
    def stats_key(graph_id: str = "global") -> str:
        """Generate cache key for graph statistics."""
        return generate_cache_key(CacheConfig.NETWORK_PREFIX, "stats", graph_id)

    @staticmethod
    def pattern_key(pattern_type: str) -> str:
        """Generate cache key for fraud patterns."""
        return generate_cache_key(CacheConfig.PATTERN_PREFIX, pattern_type)

    @staticmethod
    def get_node_features(node_id: str) -> Optional[Dict[str, Any]]:
        """Get cached node features."""
        cache = get_cache()
        if cache:
            return cache.get(GraphCache.features_key(node_id))
        return None

    @staticmethod
    def set_node_features(node_id: str, features: Dict[str, Any]) -> bool:
        """Cache node features."""
        cache = get_cache()
        if cache:
            return cache.set(
                GraphCache.features_key(node_id),
                features,
                ttl=CacheConfig.GRAPH_FEATURES_TTL,
            )
        return False

    @staticmethod
    def get_stats(graph_id: str = "global") -> Optional[Dict[str, Any]]:
        """Get cached graph statistics."""
        cache = get_cache()
        if cache:
            return cache.get(GraphCache.stats_key(graph_id))
        return None

    @staticmethod
    def set_stats(stats: Dict[str, Any], graph_id: str = "global") -> bool:
        """Cache graph statistics."""
        cache = get_cache()
        if cache:
            return cache.set(
                GraphCache.stats_key(graph_id),
                stats,
                ttl=CacheConfig.NETWORK_STATS_TTL,
            )
        return False

    @staticmethod
    def invalidate_graph() -> int:
        """Invalidate all graph-related cache entries."""
        cache = get_cache()
        if cache:
            return cache.clear_pattern(f"{CacheConfig.FEATURE_PREFIX}:*") + \
                   cache.clear_pattern(f"{CacheConfig.NETWORK_PREFIX}:*")
        return 0


def warm_cache(claim_ids: List[str]) -> Dict[str, int]:
    """
    Warm up cache by pre-loading frequently accessed data.

    Args:
        claim_ids: List of claim IDs to preload

    Returns:
        Dictionary with counts of loaded items
    """
    counts = {
        "claims_loaded": 0,
        "features_loaded": 0,
        "networks_loaded": 0,
        "errors": 0,
    }

    cache = get_cache()
    if not cache or not cache.is_connected():
        logger.warning("Cache not available for warm-up")
        return counts

    # Import here to avoid circular dependencies
    try:
        from backend.core.graph_builder import GraphBuilder
        from backend.core.feature_extractor import GraphFeatureExtractor
        from backend.core.scorer import FraudScorer

        # Get graph builder instance (would need to be initialized elsewhere)
        # This is a placeholder - actual implementation would get the singleton instance
        logger.info(f"Cache warm-up initiated for {len(claim_ids)} claims")
        # Implementation would preload scores, features, etc.

    except ImportError as e:
        logger.error(f"Failed to import modules for cache warm-up: {e}")
        counts["errors"] += 1

    return counts


def create_cache_stats() -> Dict[str, Any]:
    """
    Get cache statistics and health information.

    Returns:
        Dictionary with cache stats including memory usage, hit rate, etc.
    """
    cache = get_cache()
    if not cache or not cache.is_connected():
        return {
            "connected": False,
            "error": "Cache not connected",
        }

    try:
        info = cache.client.info()
        return {
            "connected": True,
            "used_memory_human": info.get("used_memory_human", "unknown"),
            "used_memory_peak_human": info.get("used_memory_peak_human", "unknown"),
            "total_connections_received": info.get("total_connections_received", 0),
            "total_commands_processed": info.get("total_commands_processed", 0),
            "keyspace": info.get(f"db{cache.db}", {}),
            "uptime_in_days": info.get("uptime_in_days", 0),
            "connected_clients": info.get("connected_clients", 0),
        }
    except redis.RedisError as e:
        logger.error(f"Error getting cache stats: {e}")
        return {
            "connected": False,
            "error": str(e),
        }
