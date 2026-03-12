# agents/reasoning_agent.py

from pathlib import Path
from loguru import logger

import sys
sys.path.append(str(Path(__file__).parent.parent))

from config.settings import (
    GOOGLE_API_KEY,
    GEMINI_MODEL,
    AVAILABLE_COMPANIES
)
from config.prompts import REASONING_PROMPT


class ReasoningAgent:
    """
    Core thinking agent of the pipeline.
    Receives text chunks and SQL results, reasons step by step
    over all evidence, passes analysis to synthesis agent.
    """

    def __init__(self):
        self._load_gemini()

    def _load_gemini(self):
        import google.generativeai as genai
        genai.configure(api_key=GOOGLE_API_KEY)
        self.model = genai.GenerativeModel(GEMINI_MODEL)
        logger.success("ReasoningAgent: Gemini loaded")

    def _build_text_context(self, retrieval_result: dict | None) -> str:
        if retrieval_result is None:
            return "No text context retrieved — question is purely quantitative."
        context = retrieval_result.get("context_string", "")
        if not context.strip():
            return "No relevant text chunks found in the knowledge base."
        return context

    def _build_sql_context(self, sql_result: dict | None) -> str:
        if sql_result is None:
            return "No structured data retrieved — question is purely qualitative."
        if sql_result.get("out_of_scope"):
            return sql_result.get("formatted", "Data not available.")
        formatted = sql_result.get("formatted", "")
        if not formatted.strip():
            return "No matching records found in the financial database."
        return formatted

    def _has_sufficient_context(
        self,
        text_context: str,
        sql_context: str
    ) -> bool:
        no_text = any([
            "No text context" in text_context,
            "No relevant text" in text_context,
        ])
        no_sql = any([
            "No structured data" in sql_context,
            "No matching records" in sql_context,
            "Data not available" in sql_context,
        ])
        return not (no_text and no_sql)

    def reason(
        self,
        question: str,
        retrieval_result: dict | None = None,
        sql_result: dict | None = None
    ) -> dict:
        """
        Main entry point for the orchestrator.

        Returns:
        {
            "question": "...",
            "reasoning": "step by step analysis...",
            "text_context": "...",
            "sql_context": "...",
            "sources": [...],
            "success": True
        }
        """
        logger.info(f"ReasoningAgent: reasoning over: '{question}'")

        text_context = self._build_text_context(retrieval_result)
        sql_context = self._build_sql_context(sql_result)

        if not self._has_sufficient_context(text_context, sql_context):
            logger.warning("ReasoningAgent: insufficient context")
            return {
                "question": question,
                "reasoning": (
                    f"The requested information is not available "
                    f"in the current knowledge base. "
                    f"Available companies: {AVAILABLE_COMPANIES}."
                ),
                "text_context": text_context,
                "sql_context": sql_context,
                "sources": [],
                "success": False
            }

        prompt = REASONING_PROMPT.format(
            question=question,
            text_context=text_context,
            sql_context=sql_context,
            available_companies=AVAILABLE_COMPANIES
        )

        logger.info("ReasoningAgent: calling Gemini...")
        response = self.model.generate_content(prompt)
        reasoning = response.text.strip()

        sources = []
        if retrieval_result and "chunks" in retrieval_result:
            sources = list(set([
                chunk["metadata"]["source"]
                for chunk in retrieval_result["chunks"]
            ]))

        logger.success("ReasoningAgent: reasoning complete")

        return {
            "question": question,
            "reasoning": reasoning,
            "text_context": text_context,
            "sql_context": sql_context,
            "sources": sources,
            "success": True
        }


if __name__ == "__main__":
    from agents.retrieval_agent import RetrievalAgent
    from agents.sql_agent import SQLAgent

    retrieval_agent = RetrievalAgent()
    sql_agent = SQLAgent()
    reasoning_agent = ReasoningAgent()

    # One hybrid question to verify everything works together
    question = "What was Apple's revenue in 2024 and how did it compare to 2023?"

    print("="*60)
    print(f"Question: {question}")
    print("="*60)

    retrieval_result = retrieval_agent.retrieve(question)
    sql_result = sql_agent.query(question)

    result = reasoning_agent.reason(
        question,
        retrieval_result=retrieval_result,
        sql_result=sql_result
    )

    print(f"Success : {result['success']}")
    print(f"Sources : {result['sources']}")
    print(f"\nReasoning:\n{result['reasoning']}")

    sql_agent.close()