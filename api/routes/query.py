# api/routes/query.py

from fastapi import APIRouter, HTTPException
from loguru import logger

from api.schemas import QueryRequest, QueryResponse, ScoresModel

router = APIRouter()


@router.post(
    "/query",
    response_model=QueryResponse,
    summary="Ask a financial research question",
    description=(
        "Submit a natural language question about Apple or Microsoft "
        "financials. The system will route it through the multi-agent "
        "pipeline and return a grounded answer."
    )
)
async def query(request: QueryRequest, orchestrator=None):
    """
    Main query endpoint.
    Receives a question, runs the full agent pipeline,
    returns the final answer.
    """
    logger.info(f"API: received question: '{request.question}'")

    try:
        # Run the full pipeline
        result = orchestrator.run(request.question)

        # Build scores model if available
        scores = None
        if result.get("scores"):
            scores = ScoresModel(**result["scores"])

        return QueryResponse(
            question=result["question"],
            answer=result["final_answer"],
            approved=result["approved"],
            category=result.get("category", ""),
            elapsed_seconds=result.get("elapsed_seconds", 0.0),
            scores=scores,
            error=result.get("error")
        )

    except Exception as e:
        logger.error(f"API: pipeline error: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Pipeline error: {str(e)}"
        )