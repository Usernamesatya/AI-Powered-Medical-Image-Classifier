"""
FastAPI Backend Server for Medical Image Classifier
Run: uvicorn src.api:app --reload --port 8000
"""

from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, HttpUrl
from typing import Optional
import uuid
import time
import os
from datetime import datetime

from classifier import MedicalImageClassifier

app = FastAPI(
    title="AI Medical Image Classifier API",
    description="Classify medical images using Claude Vision AI",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

classifier = MedicalImageClassifier()

# In-memory job store (use Redis/DB in production)
jobs: dict = {}


class UrlRequest(BaseModel):
    url: HttpUrl
    notes: Optional[str] = None


class ClassificationResponse(BaseModel):
    job_id: str
    status: str
    timestamp: str
    result: Optional[dict] = None
    error: Optional[str] = None


@app.get("/")
async def root():
    return {
        "service": "AI Medical Image Classifier",
        "version": "1.0.0",
        "status": "healthy",
        "endpoints": ["/classify/upload", "/classify/url", "/jobs/{job_id}", "/health"],
    }


@app.get("/health")
async def health():
    return {"status": "healthy", "timestamp": datetime.utcnow().isoformat()}


@app.post("/classify/upload", response_model=ClassificationResponse)
async def classify_upload(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
):
    """Upload and classify a medical image file."""
    allowed_types = {"image/jpeg", "image/png", "image/gif", "image/webp"}
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {file.content_type}. Allowed: {allowed_types}",
        )

    max_size = 10 * 1024 * 1024  # 10MB
    contents = await file.read()
    if len(contents) > max_size:
        raise HTTPException(status_code=400, detail="File too large. Max size: 10MB")

    job_id = str(uuid.uuid4())
    jobs[job_id] = {
        "status": "processing",
        "timestamp": datetime.utcnow().isoformat(),
        "filename": file.filename,
    }

    background_tasks.add_task(
        _run_classification, job_id, contents, file.content_type
    )

    return ClassificationResponse(
        job_id=job_id,
        status="processing",
        timestamp=jobs[job_id]["timestamp"],
    )


@app.post("/classify/url", response_model=ClassificationResponse)
async def classify_url(body: UrlRequest, background_tasks: BackgroundTasks):
    """Classify a medical image from a URL."""
    job_id = str(uuid.uuid4())
    jobs[job_id] = {
        "status": "processing",
        "timestamp": datetime.utcnow().isoformat(),
        "url": str(body.url),
    }

    background_tasks.add_task(_run_classification_url, job_id, str(body.url))

    return ClassificationResponse(
        job_id=job_id,
        status="processing",
        timestamp=jobs[job_id]["timestamp"],
    )


@app.get("/jobs/{job_id}", response_model=ClassificationResponse)
async def get_job(job_id: str):
    """Get the status and result of a classification job."""
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")

    job = jobs[job_id]
    return ClassificationResponse(
        job_id=job_id,
        status=job["status"],
        timestamp=job["timestamp"],
        result=job.get("result"),
        error=job.get("error"),
    )


@app.get("/jobs")
async def list_jobs():
    """List all classification jobs."""
    return {
        "total": len(jobs),
        "jobs": [
            {"job_id": k, "status": v["status"], "timestamp": v["timestamp"]}
            for k, v in sorted(jobs.items(), key=lambda x: x[1]["timestamp"], reverse=True)
        ],
    }


async def _run_classification(job_id: str, image_bytes: bytes, media_type: str):
    """Background task: classify image from bytes."""
    try:
        result = classifier.classify_from_bytes(image_bytes, media_type)
        jobs[job_id]["status"] = "completed"
        jobs[job_id]["result"] = result
    except Exception as e:
        jobs[job_id]["status"] = "failed"
        jobs[job_id]["error"] = str(e)


async def _run_classification_url(job_id: str, url: str):
    """Background task: classify image from URL."""
    try:
        result = classifier.classify_from_url(url)
        jobs[job_id]["status"] = "completed"
        jobs[job_id]["result"] = result
    except Exception as e:
        jobs[job_id]["status"] = "failed"
        jobs[job_id]["error"] = str(e)
