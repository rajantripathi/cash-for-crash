"""
Ghost Network API - Main Application

FastAPI application for graph-based insurance fraud detection.

This API provides endpoints for:
- Claim submission and fraud scoring
- Network visualization data
- Investigation management
- Health and status monitoring
"""

import importlib
import time
from contextlib import asynccontextmanager
from typing import Dict, Any
import logging

from fastapi import FastAPI, Request, status, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from backend.api.schemas.claim import HealthResponse, ErrorResponse
from backend.api.auth import require_initial_admin
from backend.api.routes.auth import get_current_user, get_optional_user
import backend.api.routes.auth as auth_router
import backend.api.routes.websocket as ws_router

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

def _load_optional_router(module_name: str):
    """Load optional routers without breaking auth-only startup."""
    try:
        return importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        logger.warning("%s unavailable during startup: %s", module_name, exc)
        return None


claims = _load_optional_router("backend.api.routes.claims")
batch = _load_optional_router("backend.api.routes.batch")
explainability = _load_optional_router("backend.api.routes.explainability")

# Track application start time for uptime calculation
_app_start_time = time.time()

# API version and metadata
API_VERSION = "0.1.0"
API_TITLE = "Ghost Network API"
API_DESCRIPTION = """
Graph-based insurance fraud detection system using GNNs and network analysis.

## Features

- **Real-time Fraud Scoring**: Score claims in <500ms using graph neural networks
- **Network Analysis**: Detect fraud rings through implicit link discovery
- **Explainable AI**: Get human-readable explanations for fraud predictions
- **Risk Classification**: Three-tier risk levels (LOW, MEDIUM, HIGH)

## Risk Levels

- **LOW (<5%)**: Fast-track eligible for auto-payment
- **MEDIUM (5-40%)**: Review pending
- **HIGH (>40%)**: Investigation required

## Quick Start

1. Submit a claim via `POST /api/v1/claims/score`
2. Receive fraud probability with explanation
3. Access network visualization via `GET /api/v1/claims/{id}/network`

## Privacy

All PII (license numbers, VINs, contact info) is automatically hashed using SHA-256.
Locations are encoded using geohash precision-6 (~0.6km resolution).
"""


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager for startup and shutdown events.

    Initializes the graph builder, cache, loads models, and performs
    any necessary startup tasks.
    """
    # Startup
    logger.info("Starting Ghost Network API...")
    logger.info(f"Version: {API_VERSION}")
    require_initial_admin()

    # Initialize components needed for lightweight API startup first.
    from backend.core.cache import init_cache
    import os

    redis_host = os.getenv("REDIS_HOST", "localhost")
    redis_port = int(os.getenv("REDIS_PORT", "6379"))
    redis_db = int(os.getenv("REDIS_DB", "0"))
    redis_password = os.getenv("REDIS_PASSWORD")

    try:
        cache = init_cache(
            host=redis_host,
            port=redis_port,
            db=redis_db,
            password=redis_password,
        )
        if cache:
            logger.info(f"Redis cache initialized at {redis_host}:{redis_port}/{redis_db}")
        else:
            logger.warning("Redis cache initialization failed, caching disabled")
    except Exception as e:
        logger.warning(f"Cache initialization skipped: {e}")

    # Initialize optional scoring stack without blocking auth/websocket routes.
    try:
        from backend.core.graph_builder import GraphBuilder
        from backend.core.scorer import FraudScorer
        from backend.core.gnn_model import GNNWrapper
        from backend.core.batch_processor import BatchScorer
        from backend.api.routes.batch import set_batch_scorer

        graph_builder = GraphBuilder(enable_implicit_links=True)
        gnn_model = GNNWrapper()
        fraud_scorer = FraudScorer(gnn_wrapper=gnn_model)

        batch_scorer = BatchScorer(
            graph_builder=graph_builder,
            fraud_scorer=fraud_scorer,
            max_workers=int(os.getenv("BATCH_MAX_WORKERS", "4")),
        )
        set_batch_scorer(batch_scorer)
        logger.info("Batch scorer initialized")
    except ModuleNotFoundError as e:
        logger.warning("Optional scoring stack unavailable during startup: %s", e)
    except Exception as e:
        logger.warning("Optional scoring stack initialization skipped: %s", e)

    yield

    # Shutdown
    logger.info("Shutting down Ghost Network API...")
    # TODO: Persist graph state if needed
    # TODO: Close database connections
    # TODO: Close cache connection


# Create FastAPI application
app = FastAPI(
    title=API_TITLE,
    description=API_DESCRIPTION,
    version=API_VERSION,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
)


# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",  # Local development
        "http://127.0.0.1:3000",
        # Add production origins as needed
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Add GZip compression for responses
app.add_middleware(GZipMiddleware, minimum_size=1000)


# Exception handlers
@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    """Handle HTTP exceptions with JSON response."""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": exc.detail,
            "status_code": exc.status_code,
            "timestamp": time.time(),
        },
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Handle validation errors with detailed messages."""
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={
            "error": "Validation Error",
            "message": "Request validation failed",
            "details": exc.errors(),
            "timestamp": time.time(),
        },
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """Handle unexpected exceptions."""
    logger.exception(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": "Internal Server Error",
            "message": "An unexpected error occurred",
            "timestamp": time.time(),
        },
    )


# Include routers
# Authentication router (no auth required for these endpoints)
app.include_router(
    auth_router.router,
    prefix="/api/v1",
    tags=["authentication"],
)

# Protected claims routes (authentication required)
if claims is not None:
    app.include_router(
        claims.router,
        prefix="/api/v1/claims",
        tags=["claims"],
        dependencies=[Depends(get_current_user)],  # Require auth for all claims endpoints
    )

# Batch processing routes (authentication required)
if batch is not None:
    app.include_router(
        batch.router,
        prefix="/api/v1",
        tags=["batch"],
        dependencies=[Depends(get_current_user)],  # Require auth for all batch endpoints
    )

# WebSocket routes (optional authentication)
app.include_router(
    ws_router.router,
    prefix="/api/v1",
    tags=["websocket"],
)

# Explainability routes (authentication required)
if explainability is not None:
    app.include_router(
        explainability.router,
        tags=["explainability"],
        dependencies=[Depends(get_current_user)],  # Require auth for all explainability endpoints
    )

# Additional routers (to be implemented)
# app.include_router(investigation.router, prefix="/api/v1/investigation", tags=["investigation"])
# app.include_router(network.router, prefix="/api/v1/network", tags=["network"])
# app.include_router(admin.router, prefix="/api/v1/admin", tags=["admin"])


# Root endpoint
@app.get("/", include_in_schema=False)
async def root():
    """Root endpoint - redirect to docs."""
    from fastapi.responses import RedirectResponse
    return RedirectResponse(url="/docs")


# Health check endpoint
@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["health"],
    summary="Health check",
    description="Check API health and dependency status.",
)
async def health_check() -> HealthResponse:
    """
    Health check endpoint.

    Returns API status, version, uptime, and dependency health.
    Used by orchestration systems to verify service availability.
    """
    uptime = time.time() - _app_start_time

    # Check dependencies
    dependencies: Dict[str, str] = {
        "graph_builder": "ok",
        "gnn_model": "not_loaded",
        "neo4j": "not_configured",
        "chromadb": "not_configured",
    }

    # Check cache status
    from backend.core.cache import get_cache
    cache = get_cache()
    if cache and cache.is_connected():
        dependencies["redis"] = "connected"
    else:
        dependencies["redis"] = "disconnected"

    # TODO: Add actual dependency health checks
    # Check Neo4j connection
    # Check ChromaDB connection
    # Check model loading status

    return HealthResponse(
        status="healthy",
        version=API_VERSION,
        uptime_seconds=uptime,
        dependencies=dependencies,
    )


# Cache statistics endpoint
@app.get(
    "/api/v1/cache/stats",
    tags=["cache"],
    summary="Cache statistics",
    description="Get Redis cache statistics and health information.",
)
async def cache_stats():
    """
    Get cache statistics.

    Returns information about the Redis cache including
    memory usage, hit rates, and connection status.
    """
    from backend.core.cache import create_cache_stats

    return create_cache_stats()


# Cache invalidation endpoint
@app.post(
    "/api/v1/cache/invalidate",
    tags=["cache"],
    summary="Invalidate cache",
    description="Invalidate cached data by pattern or key.",
)
async def invalidate_cache(
    pattern: str = None,
    key: str = None,
    _current_user = Depends(get_current_user),
):
    """
    Invalidate cached data.

    Requires authentication. Admins can invalidate any cache entry.
    Regular users can only invalidate claim-specific entries they own.

    Args:
        pattern: Cache key pattern to invalidate (e.g., "claim:*")
        key: Specific cache key to invalidate
    """
    from backend.core.cache import get_cache
    from backend.api.auth import UserRole

    # Check permissions (admin can do anything)
    user_role = getattr(_current_user, "role", UserRole.VIEWER)
    if user_role != UserRole.ADMIN:
        return JSONResponse(
            status_code=status.HTTP_403_FORBIDDEN,
            content={"error": "Only admins can invalidate cache"},
        )

    cache = get_cache()
    if not cache or not cache.is_connected():
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"error": "Cache not available"},
        )

    try:
        if pattern:
            count = cache.clear_pattern(pattern)
            return {"message": f"Invalidated {count} keys matching pattern '{pattern}'"}
        elif key:
            count = cache.delete(key)
            return {"message": f"Invalidated {count} key(s)"}
        else:
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content={"error": "Must specify either pattern or key"},
            )
    except Exception as e:
        logger.error(f"Error invalidating cache: {e}")
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"error": "Cache invalidation failed"},
        )


# API metadata endpoint
@app.get(
    "/api",
    tags=["meta"],
    summary="API information",
    description="Get API metadata and available endpoints.",
)
async def api_info() -> Dict[str, Any]:
    """
    Get API metadata.

    Returns information about the API including version,
    available endpoints, and configuration.
    """
    return {
        "name": API_TITLE,
        "version": API_VERSION,
        "description": "Graph-based insurance fraud detection API",
        "endpoints": {
            "claims": "/api/v1/claims",
            "health": "/health",
            "docs": "/docs",
        },
        "features": [
            "real_time_scoring",
            "network_analysis",
            "fraud_ring_detection",
            "explainable_predictions",
        ],
        "risk_levels": {
            "LOW": "< 5% probability - Fast track eligible",
            "MEDIUM": "5-40% probability - Review pending",
            "HIGH": "> 40% probability - Investigation required",
        },
    }


# Startup event logging
@app.get("/ready", tags=["health"])
async def ready_check():
    """Readiness probe - check if API can accept requests."""
    return {"ready": True}


# Startup event logging
@app.get("/live", tags=["health"])
async def liveness_check():
    """Liveness probe - check if API is still running."""
    return {"live": True}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "backend.api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )
