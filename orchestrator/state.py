# orchestrator/state.py

from typing import TypedDict, Optional


class AgentState(TypedDict):
    """
    Shared state object passed between all agents
    in the LangGraph pipeline.

    Each agent reads what it needs and adds its output.
    The orchestrator reads the final state at the end.
    """

    # Input
    question: str

    # Router output
    category: str              # QUALITATIVE, QUANTITATIVE, HYBRID, OUT_OF_SCOPE
    needs_retrieval: bool
    needs_sql: bool
    out_of_scope: bool
    out_of_scope_reason: str

    # Retrieval agent output
    retrieval_result: Optional[dict]

    # SQL agent output
    sql_result: Optional[dict]

    # Reasoning agent output
    reasoning_result: Optional[dict]

    # Synthesis agent output
    synthesis_result: Optional[dict]

    # Guard agent output
    final_result: Optional[dict]

    # Error tracking
    error: Optional[str]