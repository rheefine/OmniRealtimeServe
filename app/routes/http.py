"""HTTP routes for the Realtime S2S server."""
from fastapi import APIRouter, Request

from ..config import settings

router = APIRouter()


@router.get("/health")
async def health_check(request: Request):
    """Health check endpoint."""
    pipeline = getattr(request.app.state, "pipeline", None)
    return {
        "status": "healthy",
        "pipeline_loaded": pipeline is not None,
    }


@router.get("/")
async def root():
    """Root endpoint with API info."""
    return {
        "name": "Realtime S2S Server",
        "version": "0.1.0",
        "websocket_endpoint": settings.ws_path,
        "documentation": "/docs",
    }
