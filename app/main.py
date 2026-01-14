"""
Realtime S2S WebSocket Server

FastAPI application with WebSocket endpoint for real-time speech-to-speech.
"""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .config import settings
from .inference.pipeline import get_pipeline
from .routes.http import router as http_router
from .routes.ws import router as ws_router

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan - load models on startup."""
    logger.info("=" * 60)
    logger.info("Realtime S2S Server starting...")
    logger.info("=" * 60)

    # Load pipeline (models)
    try:
        logger.info("Loading S2S pipeline...")
        app.state.pipeline = get_pipeline()
        logger.info("Pipeline loaded successfully!")
    except Exception as e:
        logger.error(f"Failed to load pipeline: {e}")
        logger.error("Server startup aborted because the model pipeline failed to load.")
        raise

    yield

    # Cleanup
    logger.info("Shutting down server...")


# Create FastAPI app
app = FastAPI(
    title="Realtime S2S Server",
    description="Real-time Speech-to-Speech WebSocket server using HyperCLOVAX-SEED-Omni",
    version="0.1.0",
    lifespan=lifespan,
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


app.include_router(http_router)
app.include_router(ws_router)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=False,
        log_level="info",
    )
