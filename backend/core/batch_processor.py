"""
Batch Claim Processing Module

Provides efficient batch processing for claim scoring with progress tracking
and partial result handling.
"""

import asyncio
import logging
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import (
    Any,
    Dict,
    List,
    Optional,
    Callable,
    AsyncIterator,
)
import time

from backend.core.cache import ClaimCache
from backend.data.schema import ClaimNode

logger = logging.getLogger(__name__)


class BatchStatus(str, Enum):
    """Status of a batch processing job."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    PARTIAL = "partial"


@dataclass
class BatchItem:
    """Single item in a batch processing job."""

    claim_id: str
    claim_data: Dict[str, Any]
    status: BatchStatus = BatchStatus.PENDING
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None

    @property
    def duration_ms(self) -> Optional[float]:
        """Get processing duration in milliseconds."""
        if self.started_at and self.completed_at:
            return (self.completed_at - self.started_at).total_seconds() * 1000
        return None


@dataclass
class BatchJob:
    """Batch processing job."""

    job_id: str
    items: List[BatchItem] = field(default_factory=list)
    status: BatchStatus = BatchStatus.PENDING
    created_at: datetime = field(default_factory=datetime.utcnow)
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    progress: float = 0.0
    total_items: int = 0
    completed_items: int = 0
    failed_items: int = 0
    error: Optional[str] = None

    def update_progress(self):
        """Update progress based on completed items."""
        if self.total_items > 0:
            self.progress = self.completed_items / self.total_items

    @property
    def duration_seconds(self) -> Optional[float]:
        """Get total job duration in seconds."""
        if self.started_at and self.completed_at:
            return (self.completed_at - self.started_at).total_seconds()
        return None

    @property
    def success_rate(self) -> float:
        """Get success rate as percentage."""
        if self.completed_items > 0:
            return ((self.completed_items - self.failed_items) / self.completed_items) * 100
        return 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Convert job to dictionary for API responses."""
        return {
            "job_id": self.job_id,
            "status": self.status.value,
            "progress": round(self.progress * 100, 2),
            "total_items": self.total_items,
            "completed_items": self.completed_items,
            "failed_items": self.failed_items,
            "success_rate": round(self.success_rate, 2),
            "created_at": self.created_at.isoformat(),
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "duration_seconds": self.duration_seconds,
            "error": self.error,
        }


class BatchProcessor:
    """
    Batch processor for parallel claim scoring.

    Processes multiple claims concurrently with progress tracking,
    error handling, and partial result support.

    Example:
        >>> processor = BatchProcessor(max_workers=4)
        >>> job_id = await processor.submit_batch([claim1, claim2, claim3])
        >>> # Get results
        >>> job = await processor.get_job(job_id)
        >>> # Stream progress
        >>> async for update in processor.stream_progress(job_id):
        ...     print(f"Progress: {update['progress']}%")
    """

    def __init__(
        self,
        max_workers: int = 4,
        batch_size: int = 10,
        timeout_seconds: int = 300,
    ):
        """
        Initialize batch processor.

        Args:
            max_workers: Maximum number of parallel workers
            batch_size: Number of items to process in each batch
            timeout_seconds: Timeout for each item processing
        """
        self.max_workers = max_workers
        self.batch_size = batch_size
        self.timeout_seconds = timeout_seconds
        self.jobs: Dict[str, BatchJob] = {}
        self.executor = ThreadPoolExecutor(max_workers=max_workers)

    def create_job(
        self,
        claims: List[Dict[str, Any]],
    ) -> BatchJob:
        """
        Create a new batch job.

        Args:
            claims: List of claim dictionaries

        Returns:
            Created BatchJob
        """
        job_id = str(uuid.uuid4())

        items = [
            BatchItem(
                claim_id=claim.get("claim_id", f"unknown_{i}"),
                claim_data=claim,
            )
            for i, claim in enumerate(claims)
        ]

        job = BatchJob(
            job_id=job_id,
            items=items,
            total_items=len(items),
        )

        self.jobs[job_id] = job
        return job

    async def process_item(
        self,
        item: BatchItem,
        score_func: Callable,
    ) -> BatchItem:
        """
        Process a single batch item.

        Args:
            item: BatchItem to process
            score_func: Async function to score a claim

        Returns:
            Updated BatchItem with results
        """
        item.status = BatchStatus.RUNNING
        item.started_at = datetime.utcnow()

        try:
            # Run scoring function with timeout
            result = await asyncio.wait_for(
                score_func(item.claim_data),
                timeout=self.timeout_seconds,
            )

            item.result = result
            item.status = BatchStatus.COMPLETED

        except asyncio.TimeoutError:
            item.status = BatchStatus.FAILED
            item.error = f"Processing timeout after {self.timeout_seconds}s"
            logger.warning(f"Timeout processing claim {item.claim_id}")

        except Exception as e:
            item.status = BatchStatus.FAILED
            item.error = str(e)
            logger.error(f"Error processing claim {item.claim_id}: {e}")

        finally:
            item.completed_at = datetime.utcnow()

        return item

    async def process_batch(
        self,
        job: BatchJob,
        score_func: Callable,
    ) -> BatchJob:
        """
        Process all items in a batch job.

        Args:
            job: BatchJob to process
            score_func: Async function to score a claim

        Returns:
            Updated BatchJob with results
        """
        job.status = BatchStatus.RUNNING
        job.started_at = datetime.utcnow()

        try:
            # Process items in batches for better control
            for i in range(0, len(job.items), self.batch_size):
                batch = job.items[i : i + self.batch_size]

                # Process batch items concurrently
                tasks = [
                    self.process_item(item, score_func)
                    for item in batch
                ]

                results = await asyncio.gather(*tasks, return_exceptions=True)

                # Update job statistics
                for j, item in enumerate(batch):
                    if isinstance(results[j], Exception):
                        item.status = BatchStatus.FAILED
                        item.error = str(results[j])
                    else:
                        job.items[i + j] = results[j]

                    job.completed_items += 1
                    if job.items[i + j].status == BatchStatus.FAILED:
                        job.failed_items += 1

                    job.update_progress()

            # Determine final status
            if job.failed_items == 0:
                job.status = BatchStatus.COMPLETED
            elif job.failed_items == job.total_items:
                job.status = BatchStatus.FAILED
            else:
                job.status = BatchStatus.PARTIAL

        except Exception as e:
            job.status = BatchStatus.FAILED
            job.error = str(e)
            logger.error(f"Error processing batch job {job.job_id}: {e}")

        finally:
            job.completed_at = datetime.utcnow()

        return job

    async def submit_batch(
        self,
        claims: List[Dict[str, Any]],
        score_func: Callable,
    ) -> str:
        """
        Submit a batch job for processing.

        Args:
            claims: List of claim dictionaries
            score_func: Async function to score a claim

        Returns:
            Job ID for tracking
        """
        job = self.create_job(claims)

        # Start processing in background
        asyncio.create_task(self.process_batch(job, score_func))

        return job.job_id

    def get_job(self, job_id: str) -> Optional[BatchJob]:
        """
        Get a batch job by ID.

        Args:
            job_id: Job ID

        Returns:
            BatchJob if found, None otherwise
        """
        return self.jobs.get(job_id)

    def get_job_results(self, job_id: str) -> Optional[List[Dict[str, Any]]]:
        """
        Get results from a completed batch job.

        Args:
            job_id: Job ID

        Returns:
            List of results if job is complete, None otherwise
        """
        job = self.get_job(job_id)
        if not job:
            return None

        if job.status not in [BatchStatus.COMPLETED, BatchStatus.PARTIAL]:
            return None

        results = []
        for item in job.items:
            if item.status == BatchStatus.COMPLETED and item.result:
                results.append(item.result)

        return results

    async def stream_progress(
        self,
        job_id: str,
        interval_seconds: float = 0.5,
    ) -> AsyncIterator[Dict[str, Any]]:
        """
        Stream progress updates for a batch job.

        Args:
            job_id: Job ID to stream
            interval_seconds: Update interval

        Yields:
            Progress update dictionaries
        """
        while True:
            job = self.get_job(job_id)

            if not job:
                yield {
                    "error": "Job not found",
                    "job_id": job_id,
                }
                break

            yield job.to_dict()

            # Check if job is complete
            if job.status in [
                BatchStatus.COMPLETED,
                BatchStatus.FAILED,
                BatchStatus.CANCELLED,
                BatchStatus.PARTIAL,
            ]:
                break

            await asyncio.sleep(interval_seconds)

    def cancel_job(self, job_id: str) -> bool:
        """
        Cancel a running batch job.

        Args:
            job_id: Job ID to cancel

        Returns:
            True if cancelled, False if job not found or already complete
        """
        job = self.get_job(job_id)
        if not job:
            return False

        if job.status != BatchStatus.RUNNING:
            return False

        job.status = BatchStatus.CANCELLED
        job.completed_at = datetime.utcnow()

        # Mark pending items as cancelled
        for item in job.items:
            if item.status == BatchStatus.PENDING:
                item.status = BatchStatus.CANCELLED

        return True

    def cleanup_old_jobs(
        self,
        max_age_hours: int = 24,
    ) -> int:
        """
        Clean up old completed jobs.

        Args:
            max_age_hours: Maximum age in hours to keep jobs

        Returns:
            Number of jobs cleaned up
        """
        cutoff = datetime.utcnow().timestamp() - (max_age_hours * 3600)
        to_remove = []

        for job_id, job in self.jobs.items():
            if (
                job.status
                in [BatchStatus.COMPLETED, BatchStatus.FAILED, BatchStatus.CANCELLED]
                and job.completed_at
                and job.completed_at.timestamp() < cutoff
            ):
                to_remove.append(job_id)

        for job_id in to_remove:
            del self.jobs[job_id]

        return len(to_remove)


# Global batch processor instance
_batch_processor: Optional[BatchProcessor] = None


def get_batch_processor() -> BatchProcessor:
    """Get the global batch processor instance."""
    global _batch_processor
    if _batch_processor is None:
        _batch_processor = BatchProcessor()
    return _batch_processor


async def score_claim_async(
    claim_data: Dict[str, Any],
    graph_builder,
    scorer,
) -> Dict[str, Any]:
    """
    Async wrapper for claim scoring.

    Args:
        claim_data: Claim data dictionary
        graph_builder: GraphBuilder instance
        scorer: FraudScorer instance

    Returns:
        Score result dictionary
    """
    loop = asyncio.get_event_loop()

    # Run synchronous scoring in executor
    result = await loop.run_in_executor(
        None,
        lambda: _score_claim_sync(claim_data, graph_builder, scorer),
    )

    return result


def _score_claim_sync(
    claim_data: Dict[str, Any],
    graph_builder,
    scorer,
) -> Dict[str, Any]:
    """
    Synchronous claim scoring logic.

    Args:
        claim_data: Claim data dictionary
        graph_builder: GraphBuilder instance
        scorer: FraudScorer instance

    Returns:
        Score result dictionary
    """
    claim_id = claim_data.get("claim_id")

    # Check cache first
    cached = ClaimCache.get_score(claim_id)
    if cached:
        logger.debug(f"Cache hit for claim {claim_id}")
        return cached

    # Add claim to graph
    graph_builder.add_claim(claim_data)

    # Score the claim
    score_result = scorer.score_claim(claim_id, graph_builder.graph)

    # Cache the result
    ClaimCache.set_score(claim_id, score_result)

    return score_result


class BatchScorer:
    """
    High-level batch scoring interface.

    Provides simple interface for batch scoring claims with
    automatic graph building and caching.

    Example:
        >>> scorer = BatchScorer(graph_builder, fraud_scorer)
        >>> job_id = await scorer.score_batch(claims)
        >>> results = await scorer.get_results(job_id)
    """

    def __init__(
        self,
        graph_builder,
        fraud_scorer,
        max_workers: int = 4,
    ):
        """
        Initialize batch scorer.

        Args:
            graph_builder: GraphBuilder instance
            fraud_scorer: FraudScorer instance
            max_workers: Maximum parallel workers
        """
        self.graph_builder = graph_builder
        self.fraud_scorer = fraud_scorer
        self.processor = BatchProcessor(max_workers=max_workers)

    async def score_batch(
        self,
        claims: List[Dict[str, Any]],
    ) -> str:
        """
        Score a batch of claims.

        Args:
            claims: List of claim dictionaries

        Returns:
            Job ID for tracking progress
        """
        # Create scoring function
        async def score_func(claim_data: Dict[str, Any]) -> Dict[str, Any]:
            return await score_claim_async(
                claim_data,
                self.graph_builder,
                self.fraud_scorer,
            )

        # Submit batch
        return await self.processor.submit_batch(claims, score_func)

    async def get_results(
        self,
        job_id: str,
        wait: bool = True,
        timeout_seconds: int = 300,
    ) -> Optional[List[Dict[str, Any]]]:
        """
        Get results from a batch job.

        Args:
            job_id: Job ID
            wait: Whether to wait for job completion
            timeout_seconds: Maximum time to wait

        Returns:
            List of score results or None if timeout/error
        """
        if not wait:
            return self.processor.get_job_results(job_id)

        # Wait for completion
        start = time.time()
        while time.time() - start < timeout_seconds:
            job = self.processor.get_job(job_id)
            if not job:
                return None

            if job.status in [
                BatchStatus.COMPLETED,
                BatchStatus.PARTIAL,
            ]:
                return self.processor.get_job_results(job_id)

            if job.status == BatchStatus.FAILED:
                return None

            await asyncio.sleep(0.5)

        return None

    def get_job_status(self, job_id: str) -> Optional[Dict[str, Any]]:
        """Get status of a batch job."""
        job = self.processor.get_job(job_id)
        if job:
            return job.to_dict()
        return None
