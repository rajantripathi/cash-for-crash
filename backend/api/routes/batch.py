"""
Batch API Routes

Endpoints for batch claim processing and job management.
"""

import logging
from typing import List, Optional, Any, Dict
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, status, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from asyncio import create_task

from backend.api.routes.auth import get_current_user
from backend.api.auth import UserRole
from backend.core.batch_processor import (
    BatchProcessor,
    BatchStatus,
    BatchJob,
    get_batch_processor,
    BatchScorer,
)
from backend.core.scorer import FraudScore
from backend.data.schema import ClaimNode

logger = logging.getLogger(__name__)

router = APIRouter()


# Request/Response Models
class BatchSubmitRequest(BaseModel):
    """Request model for batch claim submission."""

    claims: List[Dict[str, Any]] = Field(
        ...,
        description="List of claims to score",
        min_items=1,
        max_items=1000,
    )
    options: Optional[Dict[str, Any]] = Field(
        default_factory=dict,
        description="Processing options",
    )


class BatchSubmitResponse(BaseModel):
    """Response model for batch job submission."""

    job_id: str = Field(..., description="Unique job identifier")
    status: str = Field(..., description="Initial job status")
    total_items: int = Field(..., description="Total number of items to process")
    message: str = Field(..., description="Status message")


class BatchJobResponse(BaseModel):
    """Response model for batch job status."""

    job_id: str
    status: str
    progress: float  # Percentage 0-100
    total_items: int
    completed_items: int
    failed_items: int
    success_rate: float
    created_at: str
    started_at: Optional[str]
    completed_at: Optional[str]
    duration_seconds: Optional[float]
    error: Optional[str]
    results: Optional[List[Dict[str, Any]]] = None


class BatchItemList(BaseModel):
    """List of batch job items."""

    items: List[Dict[str, Any]]
    total: int


# Initialize global batch scorer (will be set on startup)
_batch_scorer: Optional[BatchScorer] = None
_job_owners: Dict[str, str] = {}


def set_batch_scorer(scorer: BatchScorer):
    """Set the global batch scorer instance."""
    global _batch_scorer
    _batch_scorer = scorer


def get_batch_scorer() -> Optional[BatchScorer]:
    """Get the global batch scorer instance."""
    return _batch_scorer


@router.post(
    "/score/batch",
    response_model=BatchSubmitResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Submit batch for scoring",
    description="Submit multiple claims for parallel fraud scoring. Returns a job ID for tracking progress.",
)
async def submit_batch(
    request: BatchSubmitRequest,
    _current_user = Depends(get_current_user),
) -> BatchSubmitResponse:
    """
    Submit a batch of claims for scoring.

    The claims will be processed in parallel. Use the returned job_id
    to track progress and retrieve results.

    **Rate limits:**
    - Max 1000 claims per batch
    - Max 5 concurrent batches per user

    **Processing:**
    - Claims are scored in parallel using configurable workers
    - Progress can be tracked via GET /batch/{job_id}
    - Results are available after completion
    - Partial results returned even if some claims fail
    """
    scorer = get_batch_scorer()
    if not scorer:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Batch scorer not initialized",
        )

    try:
        # Submit batch for processing
        job_id = await scorer.score_batch(request.claims)
        _job_owners[job_id] = _current_user.user_id

        # Get initial job status
        job_status = scorer.get_job_status(job_id)

        return BatchSubmitResponse(
            job_id=job_id,
            status=job_status["status"],
            total_items=job_status["total_items"],
            message=f"Batch job submitted successfully. Use job_id '{job_id}' to track progress.",
        )

    except Exception as e:
        logger.error(f"Error submitting batch: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error submitting batch",
        )


def _authorize_batch_job(job_id: str, current_user) -> None:
    """Authorize access to a batch job by ownership or admin role."""
    owner_id = _job_owners.get(job_id)
    if owner_id is None:
        return
    if current_user.role == UserRole.ADMIN:
        return
    if owner_id != current_user.user_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Not authorized to access this batch job",
        )


@router.get(
    "/batch/{job_id}",
    response_model=BatchJobResponse,
    summary="Get batch job status",
    description="Get the current status and progress of a batch job.",
)
async def get_batch_status(
    job_id: str,
    include_results: bool = Query(
        False,
        description="Include results in response (only available for completed jobs)",
    ),
    _current_user = Depends(get_current_user),
) -> BatchJobResponse:
    """
    Get the status of a batch job.

    Returns detailed progress information including:
    - Current status (pending, running, completed, failed, partial)
    - Progress percentage
    - Completed/failed item counts
    - Success rate
    - Timing information

    Use `include_results=true` to retrieve actual results for completed jobs.
    """
    scorer = get_batch_scorer()
    if not scorer:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Batch scorer not initialized",
        )

    job_status = scorer.get_job_status(job_id)
    if not job_status:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job {job_id} not found",
        )

    _authorize_batch_job(job_id, _current_user)

    # Include results if requested and job is complete
    results = None
    if include_results and job_status["status"] in ["completed", "partial"]:
        results = await scorer.get_results(job_id, wait=False)

    return BatchJobResponse(
        results=results,
        **job_status,
    )


@router.get(
    "/batch/{job_id}/results",
    summary="Get batch job results",
    description="Get the results from a completed batch job.",
)
async def get_batch_results(
    job_id: str,
    wait: bool = Query(
        False,
        description="Wait for job completion if not done",
    ),
    timeout_seconds: int = Query(
        300,
        description="Maximum time to wait for results (seconds)",
    ),
    _current_user = Depends(get_current_user),
):
    """
    Get results from a batch job.

    If `wait=true`, this endpoint will wait for the job to complete
    (up to `timeout_seconds`). Otherwise, returns immediately with
    current results (None if job not complete).

    **Response format:**
    ```json
    {
        "results": [
            {
                "claim_id": "CLM001",
                "fraud_probability": 0.85,
                "risk_level": "HIGH",
                "confidence": 0.92,
                "primary_factors": [...],
                ...
            },
            ...
        ],
        "summary": {
            "total": 100,
            "high_risk": 15,
            "medium_risk": 30,
            "low_risk": 55
        }
    }
    ```
    """
    scorer = get_batch_scorer()
    if not scorer:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Batch scorer not initialized",
        )

    # Check job exists
    job_status = scorer.get_job_status(job_id)
    if not job_status:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job {job_id} not found",
        )

    _authorize_batch_job(job_id, _current_user)

    # Get results
    results = await scorer.get_results(
        job_id,
        wait=wait,
        timeout_seconds=timeout_seconds,
    )

    if results is None:
        if wait:
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail=f"Job did not complete within {timeout_seconds}s",
            )
        return JSONResponse(
            status_code=status.HTTP_202_ACCEPTED,
            content={
                "message": "Job not yet complete",
                "status": job_status["status"],
                "progress": job_status["progress"],
            },
        )

    # Generate summary
    summary = {
        "total": len(results),
        "high_risk": sum(1 for r in results if r.get("risk_level") == "HIGH"),
        "medium_risk": sum(1 for r in results if r.get("risk_level") == "MEDIUM"),
        "low_risk": sum(1 for r in results if r.get("risk_level") == "LOW"),
    }

    return {
        "job_id": job_id,
        "results": results,
        "summary": summary,
    }


@router.post(
    "/batch/{job_id}/cancel",
    summary="Cancel batch job",
    description="Cancel a running or pending batch job.",
)
async def cancel_batch(
    job_id: str,
    _current_user = Depends(get_current_user),
):
    """
    Cancel a batch job.

    Only running or pending jobs can be cancelled. Completed or failed
    jobs cannot be cancelled.

    Note: This will cancel any pending items. Items already being
    processed will complete.
    """
    scorer = get_batch_scorer()
    if not scorer:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Batch scorer not initialized",
        )

    processor = get_batch_processor()
    _authorize_batch_job(job_id, _current_user)
    success = processor.cancel_job(job_id)

    if not success:
        job_status = processor.get_job(job_id)
        if not job_status:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Job {job_id} not found",
            )
        else:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Job {job_id} cannot be cancelled (status: {job_status.status})",
            )

    return {
        "message": f"Job {job_id} cancelled successfully",
        "job_id": job_id,
    }


@router.get(
    "/batch",
    response_model=BatchItemList,
    summary="List batch jobs",
    description="Get a list of all batch jobs (limited to recent jobs).",
)
async def list_batches(
    limit: int = Query(
        50,
        ge=1,
        le=1000,
        description="Maximum number of jobs to return",
    ),
    status_filter: Optional[str] = Query(
        None,
        description="Filter by status (pending, running, completed, failed, partial, cancelled)",
    ),
    _current_user = Depends(get_current_user),
) -> BatchItemList:
    """
    List batch jobs.

    Returns a list of recent batch jobs with basic status information.
    Use `status_filter` to filter by job status.
    """
    processor = get_batch_processor()

    items = []
    for job_id, job in list(processor.jobs.items())[-limit:]:
        owner_id = _job_owners.get(job_id)
        if _current_user.role != UserRole.ADMIN and owner_id and owner_id != _current_user.user_id:
            continue
        if status_filter and job.status.value != status_filter:
            continue

        items.append({
            "job_id": job_id,
            "status": job.status.value,
            "progress": round(job.progress * 100, 2),
            "total_items": job.total_items,
            "completed_items": job.completed_items,
            "failed_items": job.failed_items,
            "created_at": job.created_at.isoformat(),
        })

    # Reverse to show most recent first
    items.reverse()

    return BatchItemList(
        items=items,
        total=len(items),
    )


@router.delete(
    "/batch/{job_id}",
    summary="Delete batch job",
    description="Delete a batch job and its results.",
)
async def delete_batch(
    job_id: str,
    _current_user = Depends(get_current_user),
):
    """
    Delete a batch job.

    Removes the job from the processor's memory. This does not
    affect any claims that were already processed and cached.
    """
    processor = get_batch_processor()

    if job_id not in processor.jobs:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job {job_id} not found",
        )

    _authorize_batch_job(job_id, _current_user)

    del processor.jobs[job_id]
    _job_owners.pop(job_id, None)

    return {
        "message": f"Job {job_id} deleted successfully",
    }


@router.post(
    "/batch/cleanup",
    summary="Clean up old batch jobs",
    description="Remove old completed/failed jobs from memory.",
)
async def cleanup_batches(
    max_age_hours: int = Query(
        24,
        ge=1,
        le=168,
        description="Maximum age in hours (1-7 days)",
    ),
    _current_user = Depends(get_current_user),
):
    """
    Clean up old batch jobs.

    Removes completed, failed, or cancelled jobs older than
    `max_age_hours` from memory to free up resources.
    """
    processor = get_batch_processor()

    count = processor.cleanup_old_jobs(max_age_hours=max_age_hours)

    return {
        "message": f"Cleaned up {count} old job(s)",
        "jobs_removed": count,
    }
