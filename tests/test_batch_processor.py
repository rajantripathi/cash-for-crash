"""
Unit tests for batch processor module

Tests BatchProcessor, BatchJob, BatchScorer, and related classes.
"""

import pytest
import asyncio
from unittest.mock import Mock, patch, MagicMock, AsyncMock
from datetime import datetime, timedelta

from backend.core.batch_processor import (
    BatchStatus,
    BatchItem,
    BatchJob,
    BatchProcessor,
    BatchScorer,
    score_claim_async,
    _score_claim_sync,
)


@pytest.fixture
def mock_graph_builder():
    """Create a mock GraphBuilder."""
    builder = MagicMock()
    builder.add_claim = MagicMock()
    builder.graph = MagicMock()
    return builder


@pytest.fixture
def mock_fraud_scorer():
    """Create a mock FraudScorer."""
    scorer = MagicMock()
    scorer.score_claim = MagicMock(return_value={
        "fraud_probability": 0.5,
        "risk_level": "MEDIUM",
        "confidence": 0.8,
    })
    return scorer


@pytest.fixture
def sample_claims():
    """Create sample claim data."""
    return [
        {
            "claim_id": "CLM001",
            "policy_number": "POL001",
            "claim_date": "2024-01-15T10:00:00",
            "amount": 5000.0,
        },
        {
            "claim_id": "CLM002",
            "policy_number": "POL002",
            "claim_date": "2024-01-16T11:00:00",
            "amount": 8000.0,
        },
        {
            "claim_id": "CLM003",
            "policy_number": "POL003",
            "claim_date": "2024-01-17T12:00:00",
            "amount": 3000.0,
        },
    ]


class TestBatchItem:
    """Tests for BatchItem class."""

    def test_initialization(self):
        """Test BatchItem initialization."""
        item = BatchItem(
            claim_id="CLM001",
            claim_data={"amount": 5000},
        )
        assert item.claim_id == "CLM001"
        assert item.status == BatchStatus.PENDING
        assert item.result is None
        assert item.error is None

    def test_duration_ms(self):
        """Test duration calculation."""
        item = BatchItem(
            claim_id="CLM001",
            claim_data={"amount": 5000},
        )
        assert item.duration_ms is None

        item.started_at = datetime.utcnow()
        item.completed_at = item.started_at + timedelta(milliseconds=500)
        assert item.duration_ms == 500


class TestBatchJob:
    """Tests for BatchJob class."""

    def test_initialization(self):
        """Test BatchJob initialization."""
        items = [
            BatchItem(claim_id="CLM001", claim_data={}),
            BatchItem(claim_id="CLM002", claim_data={}),
        ]
        job = BatchJob(
            job_id="job-123",
            items=items,
            total_items=2,
        )
        assert job.job_id == "job-123"
        assert job.status == BatchStatus.PENDING
        assert job.progress == 0.0
        assert job.total_items == 2

    def test_update_progress(self):
        """Test progress update."""
        items = [
            BatchItem(claim_id="CLM001", claim_data={}),
            BatchItem(claim_id="CLM002", claim_data={}),
        ]
        job = BatchJob(job_id="job-123", items=items, total_items=2)

        # Complete first item
        items[0].status = BatchStatus.COMPLETED
        job.completed_items = 1
        job.update_progress()

        assert job.progress == 0.5

    def test_duration_seconds(self):
        """Test duration calculation."""
        job = BatchJob(job_id="job-123", items=[], total_items=0)
        assert job.duration_seconds is None

        job.started_at = datetime.utcnow()
        job.completed_at = job.started_at + timedelta(seconds=10)
        assert job.duration_seconds == 10

    def test_success_rate(self):
        """Test success rate calculation."""
        items = [
            BatchItem(claim_id="CLM001", claim_data={}),
            BatchItem(claim_id="CLM002", claim_data={}),
            BatchItem(claim_id="CLM003", claim_data={}),
        ]
        job = BatchJob(job_id="job-123", items=items, total_items=3)

        # 2 completed, 1 failed
        job.completed_items = 3
        job.failed_items = 1

        assert job.success_rate == pytest.approx(66.67, rel=0.1)

    def test_to_dict(self):
        """Test conversion to dictionary."""
        items = [BatchItem(claim_id="CLM001", claim_data={})]
        job = BatchJob(job_id="job-123", items=items, total_items=1)

        job_dict = job.to_dict()
        assert job_dict["job_id"] == "job-123"
        assert job_dict["status"] == "pending"
        assert "progress" in job_dict
        assert "total_items" in job_dict


class TestBatchProcessor:
    """Tests for BatchProcessor class."""

    @pytest.fixture
    def processor(self):
        """Create a BatchProcessor instance."""
        return BatchProcessor(max_workers=2, batch_size=2)

    @pytest.mark.asyncio
    async def test_create_job(self, processor, sample_claims):
        """Test creating a batch job."""
        job = processor.create_job(sample_claims)

        assert job.job_id is not None
        assert job.total_items == 3
        assert len(job.items) == 3
        assert job.status == BatchStatus.PENDING

    @pytest.mark.asyncio
    async def test_process_item_success(self, processor):
        """Test processing a single item successfully."""
        async def score_func(claim_data):
            await asyncio.sleep(0.01)
            return {"fraud_probability": 0.5}

        item = BatchItem(claim_id="CLM001", claim_data={"amount": 5000})
        result = await processor.process_item(item, score_func)

        assert result.status == BatchStatus.COMPLETED
        assert result.result is not None
        assert result.completed_at is not None

    @pytest.mark.asyncio
    async def test_process_item_timeout(self, processor):
        """Test processing item with timeout."""
        async def slow_score_func(claim_data):
            await asyncio.sleep(10)
            return {"fraud_probability": 0.5}

        item = BatchItem(claim_id="CLM001", claim_data={"amount": 5000})
        processor.timeout_seconds = 0.1

        result = await processor.process_item(item, slow_score_func)

        assert result.status == BatchStatus.FAILED
        assert "timeout" in result.error.lower()

    @pytest.mark.asyncio
    async def test_process_item_error(self, processor):
        """Test processing item with error."""
        async def error_score_func(claim_data):
            raise ValueError("Test error")

        item = BatchItem(claim_id="CLM001", claim_data={"amount": 5000})
        result = await processor.process_item(item, error_score_func)

        assert result.status == BatchStatus.FAILED
        assert "Test error" in result.error

    @pytest.mark.asyncio
    async def test_process_batch_all_success(self, processor, sample_claims):
        """Test processing batch with all successful items."""
        async def score_func(claim_data):
            return {"fraud_probability": 0.5}

        job = processor.create_job(sample_claims)
        result = await processor.process_batch(job, score_func)

        assert result.status == BatchStatus.COMPLETED
        assert result.completed_items == 3
        assert result.failed_items == 0
        assert result.progress == 1.0

    @pytest.mark.asyncio
    async def test_process_batch_partial_failure(self, processor, sample_claims):
        """Test processing batch with some failures."""
        call_count = {"value": 0}

        async def score_func(claim_data):
            call_count["value"] += 1
            if call_count["value"] == 2:
                raise ValueError("Simulated error")
            return {"fraud_probability": 0.5}

        job = processor.create_job(sample_claims)
        result = await processor.process_batch(job, score_func)

        assert result.status == BatchStatus.PARTIAL
        assert result.completed_items == 3
        assert result.failed_items == 1

    @pytest.mark.asyncio
    async def test_submit_batch(self, processor, sample_claims):
        """Test submitting batch for processing."""
        async def score_func(claim_data):
            return {"fraud_probability": 0.5}

        job_id = await processor.submit_batch(sample_claims, score_func)

        assert job_id is not None
        assert job_id in processor.jobs

        # Wait a bit for processing
        await asyncio.sleep(0.2)

        job = processor.get_job(job_id)
        assert job.status in [BatchStatus.RUNNING, BatchStatus.COMPLETED]

    def test_get_job(self, processor):
        """Test getting job by ID."""
        job = processor.create_job([{"claim_id": "CLM001"}])
        retrieved = processor.get_job(job.job_id)

        assert retrieved is not None
        assert retrieved.job_id == job.job_id

    def test_get_job_not_found(self, processor):
        """Test getting non-existent job."""
        result = processor.get_job("nonexistent")
        assert result is None

    def test_get_job_results_not_complete(self, processor):
        """Test getting results from incomplete job."""
        job = processor.create_job([{"claim_id": "CLM001"}])
        results = processor.get_job_results(job.job_id)
        assert results is None

    def test_cancel_job(self, processor):
        """Test cancelling a job."""
        job = processor.create_job([{"claim_id": "CLM001"}])
        job.status = BatchStatus.RUNNING

        success = processor.cancel_job(job.job_id)
        assert success is True
        assert job.status == BatchStatus.CANCELLED

    def test_cancel_job_not_found(self, processor):
        """Test cancelling non-existent job."""
        success = processor.cancel_job("nonexistent")
        assert success is False

    def test_cleanup_old_jobs(self, processor):
        """Test cleaning up old jobs."""
        # Create an old completed job
        job = processor.create_job([{"claim_id": "CLM001"}])
        job.status = BatchStatus.COMPLETED
        job.completed_at = datetime.utcnow() - timedelta(hours=25)

        count = processor.cleanup_old_jobs(max_age_hours=24)
        assert count == 1
        assert job.job_id not in processor.jobs


class TestBatchScorer:
    """Tests for BatchScorer class."""

    def test_initialization(self, mock_graph_builder, mock_fraud_scorer):
        """Test BatchScorer initialization."""
        scorer = BatchScorer(
            graph_builder=mock_graph_builder,
            fraud_scorer=mock_fraud_scorer,
            max_workers=4,
        )
        assert scorer.graph_builder == mock_graph_builder
        assert scorer.fraud_scorer == mock_fraud_scorer
        assert scorer.processor.max_workers == 4

    @pytest.mark.asyncio
    async def test_score_batch(self, mock_graph_builder, mock_fraud_scorer, sample_claims):
        """Test scoring a batch of claims."""
        scorer = BatchScorer(
            graph_builder=mock_graph_builder,
            fraud_scorer=mock_fraud_scorer,
        )

        job_id = await scorer.score_batch(sample_claims)

        assert job_id is not None
        await asyncio.sleep(0.1)  # Let processing start

        job = scorer.processor.get_job(job_id)
        assert job is not None

    @pytest.mark.asyncio
    async def test_get_results_wait(self, mock_graph_builder, mock_fraud_scorer, sample_claims):
        """Test getting results with wait."""
        scorer = BatchScorer(
            graph_builder=mock_graph_builder,
            fraud_scorer=mock_fraud_scorer,
        )

        job_id = await scorer.score_batch(sample_claims)
        results = await scorer.get_results(job_id, wait=True, timeout_seconds=5)

        assert results is not None
        assert len(results) == 3

    def test_get_job_status(self, mock_graph_builder, mock_fraud_scorer):
        """Test getting job status."""
        scorer = BatchScorer(
            graph_builder=mock_graph_builder,
            fraud_scorer=mock_fraud_scorer,
        )

        # Create a job directly
        job = scorer.processor.create_job([{"claim_id": "CLM001"}])
        status = scorer.get_job_status(job.job_id)

        assert status is not None
        assert status["job_id"] == job.job_id


class TestScoringFunctions:
    """Tests for scoring helper functions."""

    @pytest.mark.asyncio
    async def test_score_claim_async(self, mock_graph_builder, mock_fraud_scorer):
        """Test async claim scoring wrapper."""
        claim_data = {
            "claim_id": "CLM001",
            "policy_number": "POL001",
            "claim_date": "2024-01-15T10:00:00",
            "amount": 5000.0,
        }

        result = await score_claim_async(
            claim_data,
            mock_graph_builder,
            mock_fraud_scorer,
        )

        assert result["fraud_probability"] == 0.5
        mock_graph_builder.add_claim.assert_called_once()

    def test_score_claim_sync(self, mock_graph_builder, mock_fraud_scorer):
        """Test synchronous claim scoring."""
        claim_data = {
            "claim_id": "CLM001",
            "policy_number": "POL001",
            "claim_date": "2024-01-15T10:00:00",
            "amount": 5000.0,
        }

        result = _score_claim_sync(
            claim_data,
            mock_graph_builder,
            mock_fraud_scorer,
        )

        assert result["fraud_probability"] == 0.5

    @pytest.mark.asyncio
    async def test_score_claim_async_error_handling(self, mock_graph_builder, mock_fraud_scorer):
        """Test error handling in async scoring."""
        mock_fraud_scorer.score_call.side_effect = Exception("Scoring error")

        claim_data = {
            "claim_id": "CLM001",
            "policy_number": "POL001",
            "claim_date": "2024-01-15T10:00:00",
            "amount": 5000.0,
        }

        with pytest.raises(Exception):
            await score_claim_async(
                claim_data,
                mock_graph_builder,
                mock_fraud_scorer,
            )


class TestIntegration:
    """Integration tests for batch processing."""

    @pytest.mark.asyncio
    async def test_full_batch_workflow(self, mock_graph_builder, mock_fraud_scorer, sample_claims):
        """Test complete batch processing workflow."""
        scorer = BatchScorer(
            graph_builder=mock_graph_builder,
            fraud_scorer=mock_fraud_scorer,
            max_workers=2,
        )

        # Submit batch
        job_id = await scorer.score_batch(sample_claims)

        # Wait for completion
        results = await scorer.get_results(job_id, wait=True, timeout_seconds=5)

        # Verify results
        assert results is not None
        assert len(results) == 3

        # Check final job status
        final_status = scorer.get_job_status(job_id)
        assert final_status["status"] in ["completed", "partial"]
        assert final_status["progress"] == 100
