"""GET /workspaces/{workspace_id}/jobs/{job_id} route (Task 3.5, Contract §8)."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path, status
from pydantic import BaseModel

from felops.api.deps import clean_path_id, get_jobs, get_workspace_context
from felops.domain.job import JobStatus
from felops.domain.workspace import WorkspaceContext
from felops.ports.jobs import JobRepository

router = APIRouter()


class JobStatusResponse(BaseModel):
    """Exact response shape for GET /jobs/{job_id} (Contract §8)."""

    status: JobStatus


@router.get(
    "/workspaces/{workspace_id}/jobs/{job_id}",
    response_model=JobStatusResponse,
    summary="Get job status",
)
async def get_job(
    job_id: Annotated[str, Path(description="Job identifier", min_length=1, max_length=255)],
    ctx: Annotated[WorkspaceContext, Depends(get_workspace_context)],
    jobs: Annotated[JobRepository, Depends(get_jobs)],
) -> JobStatusResponse:
    """Return the status of a job scoped to ``ctx.workspace_id``."""
    clean_job_id = clean_path_id(job_id, "job_id")
    job = await jobs.get(ctx, clean_job_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="job_not_found")
    return JobStatusResponse(status=job.status)
