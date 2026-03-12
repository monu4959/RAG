# agents/synthesis_agent.py

from pathlib import Path
from loguru import logger

import sys
sys.path.append(str(Path(__file__).parent.parent))

from config.settings import (
    GOOGLE_API_KEY,
    GEMINI_MODEL,
    AVAILABLE_COMPANIES
)
from config.prompts import SYNTHESIS_PROMPT


class SynthesisAgent:
    """
    Takes the reasoning agent's step by step analysis
    and writes a clean, well cited, professional final answer.

    This agent does NOT do any new thinking — it only
    transforms the reasoning into a readable response.
    All facts must already exist in the reasoning.
    """

    def __init__(self):
        self._load_gemini()

    def _load_gemini(self):
        import google.generativeai as genai
        genai.configure(api_key=GOOGLE_API_KEY)
        self.model = genai.GenerativeModel(GEMINI_MODEL)
        logger.success("SynthesisAgent: Gemini loaded")

    def synthesize(self, reasoning_result: dict) -> dict:
        """
        Main entry point for the orchestrator.

        Takes reasoning agent output and produces
        a clean final answer with citations.

        Returns:
        {
            "question": "...",
            "answer": "clean final answer with citations...",
            "sources": [...],
            "success": True
        }
        """
        question = reasoning_result.get("question", "")
        reasoning = reasoning_result.get("reasoning", "")
        sources = reasoning_result.get("sources", [])

        logger.info(f"SynthesisAgent: synthesizing answer for: '{question}'")

        # If reasoning failed upstream, pass the failure through
        if not reasoning_result.get("success"):
            logger.warning("SynthesisAgent: reasoning failed — passing through")
            return {
                "question": question,
                "answer": reasoning,
                "sources": sources,
                "success": False
            }

        # Build prompt
        prompt = SYNTHESIS_PROMPT.format(
            question=question,
            reasoning=reasoning
        )

        # Call Gemini
        logger.info("SynthesisAgent: calling Gemini...")
        response = self.model.generate_content(prompt)
        answer = response.text.strip()

        logger.success("SynthesisAgent: answer synthesized")

        return {
            "question": question,
            "answer": answer,
            "sources": sources,
            "success": True
        }


if __name__ == "__main__":
    from agents.retrieval_agent import RetrievalAgent
    from agents.sql_agent import SQLAgent
    from agents.reasoning_agent import ReasoningAgent

    retrieval_agent = RetrievalAgent()
    sql_agent = SQLAgent()
    reasoning_agent = ReasoningAgent()
    synthesis_agent = SynthesisAgent()

    question = "What was Apple's revenue in 2024 and how did it compare to 2023?"

    print("="*60)
    print(f"Question: {question}")
    print("="*60)

    retrieval_result = retrieval_agent.retrieve(question)
    sql_result = sql_agent.query(question)

    reasoning_result = reasoning_agent.reason(
        question,
        retrieval_result=retrieval_result,
        sql_result=sql_result
    )

    final = synthesis_agent.synthesize(reasoning_result)

    print(f"Success : {final['success']}")
    print(f"Sources : {final['sources']}")
    print(f"\nFinal Answer:\n{final['answer']}")

    sql_agent.close()