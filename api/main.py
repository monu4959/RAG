# api/main.py

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger
import time

from api.schemas import HealthResponse, QueryRequest


# ----------------------------------------------------------------
# Global orchestrator instance
# Loaded once at startup, shared across all requests
# ----------------------------------------------------------------
orchestrator_instance = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Runs on startup and shutdown.
    Loads all agents once when the server starts.
    """
    global orchestrator_instance

    logger.info("FastAPI starting up — loading orchestrator...")

    try:
        from orchestrator.graph import FinSightOrchestrator
        orchestrator_instance = FinSightOrchestrator()
        logger.success("Orchestrator loaded — API ready")
    except Exception as e:
        logger.error(f"Failed to load orchestrator: {e}")
        raise

    yield  # Server runs here

    # Shutdown
    logger.info("FastAPI shutting down...")
    if orchestrator_instance:
        orchestrator_instance.close()


# ----------------------------------------------------------------
# FastAPI app
# ----------------------------------------------------------------
app = FastAPI(
    title="FinSight AI",
    description=(
        "Multi-agent RAG system for financial research. "
        "Ask questions about Apple and Microsoft financials "
        "grounded in SEC filings and structured financial data."
    ),
    version="1.0.0",
    lifespan=lifespan
)

# Allow requests from any origin
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ----------------------------------------------------------------
# Middleware — log every request with timing
# ----------------------------------------------------------------
@app.middleware("http")
async def log_requests(request, call_next):
    start = time.time()
    response = await call_next(request)
    elapsed = round(time.time() - start, 2)
    logger.info(
        f"{request.method} {request.url.path} "
        f"→ {response.status_code} ({elapsed}s)"
    )
    return response


# ----------------------------------------------------------------
# Health check
# ----------------------------------------------------------------
@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check"
)
async def health():
    return HealthResponse(
        status="healthy",
        message="FinSight AI is running",
        agents_loaded=orchestrator_instance is not None
    )


# ----------------------------------------------------------------
# Query endpoint — properly typed so Swagger shows input box
# ----------------------------------------------------------------
@app.post(
    "/query",
    summary="Ask a financial research question"
)
async def query_endpoint(request: QueryRequest):
    from api.routes.query import query
    return await query(request, orchestrator=orchestrator_instance)


# ----------------------------------------------------------------
# Root
# ----------------------------------------------------------------
@app.get("/")
async def root():
    return {
        "name": "FinSight AI",
        "version": "1.0.0",
        "status": "running",
        "endpoints": {
            "health": "GET /health",
            "query": "POST /query",
            "docs": "GET /docs"
        }
    }