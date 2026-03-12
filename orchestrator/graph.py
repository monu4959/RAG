# orchestrator/graph.py

import time
from pathlib import Path
from loguru import logger

import sys
sys.path.append(str(Path(__file__).parent.parent))

from orchestrator.state import AgentState

from agents.router_agent import RouterAgent
from agents.retrieval_agent import RetrievalAgent
from agents.sql_agent import SQLAgent
from agents.reasoning_agent import ReasoningAgent
from agents.synthesis_agent import SynthesisAgent
from agents.guard_agent import GuardAgent


class FinSightOrchestrator:
    """
    Central orchestrator for the FinSight AI pipeline.

    Loads all agents once at startup and coordinates
    them based on the router's decision.

    Full pipeline:
    question
        → router      (classify + decide which agents to call)
        → retrieval   (if needed — semantic + keyword search)
        → sql         (if needed — structured data query)
        → reasoning   (think step by step over all evidence)
        → synthesis   (write clean final answer)
        → guard       (quality check + approve/reject)
        → final answer
    """

    def __init__(self):
        logger.info("Initializing FinSight Orchestrator...")
        logger.info("Loading all agents — this takes ~10 seconds")

        self.router = RouterAgent()
        self.retrieval = RetrievalAgent()
        self.sql = SQLAgent()
        self.reasoning = ReasoningAgent()
        self.synthesis = SynthesisAgent()
        self.guard = GuardAgent()

        logger.success("All agents loaded — orchestrator ready")

    # ----------------------------------------------------------------
    # Individual node functions
    # Each one updates state and returns it
    # ----------------------------------------------------------------

    def _run_router(self, state: AgentState) -> AgentState:
        logger.info("STEP 1/6 — Router Agent")

        routing = self.router.route(state["question"])

        state["category"] = routing.get("category", "HYBRID")
        state["needs_retrieval"] = routing.get("needs_retrieval", True)
        state["needs_sql"] = routing.get("needs_sql", True)
        state["out_of_scope"] = routing.get("out_of_scope", False)
        state["out_of_scope_reason"] = routing.get("out_of_scope_reason", "")

        return state

    def _run_retrieval(self, state: AgentState) -> AgentState:
        if not state.get("needs_retrieval"):
            logger.info("STEP 2/6 — Retrieval Agent SKIPPED")
            state["retrieval_result"] = None
            return state

        logger.info("STEP 2/6 — Retrieval Agent")
        state["retrieval_result"] = self.retrieval.retrieve(
            state["question"]
        )
        return state

    def _run_sql(self, state: AgentState) -> AgentState:
        if not state.get("needs_sql"):
            logger.info("STEP 3/6 — SQL Agent SKIPPED")
            state["sql_result"] = None
            return state

        logger.info("STEP 3/6 — SQL Agent")
        state["sql_result"] = self.sql.query(state["question"])
        return state

    def _run_reasoning(self, state: AgentState) -> AgentState:
        logger.info("STEP 4/6 — Reasoning Agent")

        state["reasoning_result"] = self.reasoning.reason(
            state["question"],
            retrieval_result=state.get("retrieval_result"),
            sql_result=state.get("sql_result")
        )
        return state

    def _run_synthesis(self, state: AgentState) -> AgentState:
        logger.info("STEP 5/6 — Synthesis Agent")

        state["synthesis_result"] = self.synthesis.synthesize(
            state["reasoning_result"]
        )
        return state

    def _run_guard(self, state: AgentState) -> AgentState:
        logger.info("STEP 6/6 — Guard Agent")

        state["final_result"] = self.guard.evaluate(
            state["synthesis_result"]
        )
        return state

    # ----------------------------------------------------------------
    # Handle out of scope questions immediately
    # No agents need to be called
    # ----------------------------------------------------------------
    def _handle_out_of_scope(self, state: AgentState) -> AgentState:
        reason = state.get("out_of_scope_reason", "")
        state["final_result"] = {
            "question": state["question"],
            "answer": reason,
            "final_answer": reason,
            "approved": False,
            "sources": [],
            "scores": {},
        }
        return state

    # ----------------------------------------------------------------
    # Main run method
    # ----------------------------------------------------------------
    def run(self, question: str) -> dict:
        """
        Main entry point.
        Takes a question string, runs the full pipeline,
        returns the final result dict.

        Returns:
        {
            "question": "...",
            "final_answer": "...",
            "approved": True,
            "sources": [...],
            "scores": {...},
            "category": "HYBRID",
            "pipeline_steps": [...]
        }
        """
        start_time = time.time()

        logger.info("\n" + "="*60)
        logger.info(f"FinSight AI — Processing Question")
        logger.info(f"Q: {question}")
        logger.info("="*60)

        # Initialize state
        state: AgentState = {
            "question": question,
            "category": "",
            "needs_retrieval": True,
            "needs_sql": True,
            "out_of_scope": False,
            "out_of_scope_reason": "",
            "retrieval_result": None,
            "sql_result": None,
            "reasoning_result": None,
            "synthesis_result": None,
            "final_result": None,
            "error": None,
        }

        try:
            # Step 1 — Route
            state = self._run_router(state)

            # If out of scope stop immediately
            if state["out_of_scope"]:
                logger.warning("Question is out of scope — stopping pipeline")
                state = self._handle_out_of_scope(state)

            else:
                # Step 2 — Retrieval (if needed)
                state = self._run_retrieval(state)

                # Step 3 — SQL (if needed)
                state = self._run_sql(state)

                # Step 4 — Reasoning
                state = self._run_reasoning(state)

                # Step 5 — Synthesis
                state = self._run_synthesis(state)

                # Step 6 — Guard
                state = self._run_guard(state)

        except Exception as e:
            logger.error(f"Pipeline error: {e}")
            state["error"] = str(e)
            state["final_result"] = {
                "question": question,
                "final_answer": (
                    "An error occurred while processing your question. "
                    "Please try again."
                ),
                "approved": False,
                "sources": [],
                "scores": {},
            }

        elapsed = time.time() - start_time
        logger.info(f"Pipeline completed in {elapsed:.2f}s")

        # Build clean response
        final = state.get("final_result", {})
        return {
            "question": question,
            "final_answer": final.get("final_answer", "No answer generated"),
            "approved": final.get("approved", False),
            "scores": final.get("scores", {}),
            "category": state.get("category", ""),
            "elapsed_seconds": round(elapsed, 2),
            "error": state.get("error")
        }

    def close(self):
        self.sql.close()


# ----------------------------------------------------------------
# Test the full pipeline end to end
# ----------------------------------------------------------------
if __name__ == "__main__":
    orchestrator = FinSightOrchestrator()

    question = "What was Apple's revenue in 2024 and how did it compare to 2023?"

    print("\n" + "="*60)
    result = orchestrator.run(question)
    print(f"Q        : {result['question']}")
    print(f"Category : {result['category']}")
    print(f"Approved : {result['approved']}")
    print(f"Time     : {result['elapsed_seconds']}s")
    print(f"\nAnswer:\n{result['final_answer']}")

    orchestrator.close()