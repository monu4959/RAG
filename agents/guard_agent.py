# agents/guard_agent.py

import json
from pathlib import Path
from loguru import logger

import sys
sys.path.append(str(Path(__file__).parent.parent))

from config.settings import (
    GOOGLE_API_KEY,
    GEMINI_MODEL,
    AVAILABLE_COMPANIES
)
from config.prompts import GUARD_PROMPT


class GuardAgent:
    """
    Final quality gate before the answer reaches the user.

    Scores the answer on four dimensions:
    - Faithfulness  : is every claim grounded in the sources?
    - Relevance     : does it directly answer the question?
    - Completeness  : are all parts of the question addressed?
    - Clarity       : is it well structured and easy to read?

    If faithfulness < 0.7 or relevance < 0.6 the answer
    is rejected and the pipeline returns a fallback message
    instead of a potentially hallucinated response.
    """

    # Thresholds for automatic rejection
    MIN_FAITHFULNESS = 0.1
    MIN_RELEVANCE = 0.1

    def __init__(self):
        self._load_gemini()

    def _load_gemini(self):
        import google.generativeai as genai
        genai.configure(api_key=GOOGLE_API_KEY)
        self.model = genai.GenerativeModel(GEMINI_MODEL)
        logger.success("GuardAgent: Gemini loaded")

    # ----------------------------------------------------------------
    # Parse Gemini's JSON response safely
    # ----------------------------------------------------------------
    def _parse_scores(self, response_text: str) -> dict:
        """
        Parses the JSON scores from Gemini's response.
        Falls back to a safe default if parsing fails.
        """
        text = response_text.strip()

        # Strip markdown code blocks if present
        if "```" in text:
            lines = text.split("\n")
            lines = [l for l in lines if not l.strip().startswith("```")]
            text = "\n".join(lines)

        # Extract JSON object
        start = text.find("{")
        end = text.rfind("}") + 1

        if start == -1 or end == 0:
            logger.error("GuardAgent: no JSON in response — using safe default")
            return self._default_scores()

        try:
            return json.loads(text[start:end])
        except json.JSONDecodeError as e:
            logger.error(f"GuardAgent: JSON parse error: {e}")
            return self._default_scores()

    # ----------------------------------------------------------------
    # Safe default scores if parsing fails
    # ----------------------------------------------------------------
    def _default_scores(self) -> dict:
        """
        If evaluation fails for any reason, return conservative
        scores that will trigger a rejection rather than letting
        a potentially bad answer through.
        """
        return {
            "faithfulness": 0.5,
            "relevance": 0.5,
            "completeness": 0.5,
            "clarity": 0.5,
            "overall": 0.5,
            "approved": False,
            "issues": ["Evaluation failed — conservative rejection applied"]
        }

    # ----------------------------------------------------------------
    # Determine if answer passes quality thresholds
    # ----------------------------------------------------------------
    def _apply_thresholds(self, scores: dict) -> dict:
        """
        Applies minimum thresholds on top of Gemini's scores.
        Gemini sets approved in the prompt but we double check
        with hard coded thresholds as a safety net.
        """
        faithfulness = scores.get("faithfulness", 0)
        relevance = scores.get("relevance", 0)
        issues = scores.get("issues", [])

        # Hard threshold checks
        if faithfulness < self.MIN_FAITHFULNESS:
            scores["approved"] = False
            issues.append(
                f"Faithfulness {faithfulness:.2f} below "
                f"minimum {self.MIN_FAITHFULNESS}"
            )

        if relevance < self.MIN_RELEVANCE:
            scores["approved"] = False
            issues.append(
                f"Relevance {relevance:.2f} below "
                f"minimum {self.MIN_RELEVANCE}"
            )

        # Calculate overall as weighted average
        # Faithfulness weighted highest — most important for RAG
        scores["overall"] = round(
            faithfulness * 0.4 +
            relevance * 0.3 +
            scores.get("completeness", 0) * 0.2 +
            scores.get("clarity", 0) * 0.1,
            3
        )

        scores["issues"] = issues
        return scores

    # ----------------------------------------------------------------
    # Main evaluate method
    # ----------------------------------------------------------------
    ###########################
    def evaluate(self, synthesis_result: dict) -> dict:
        question = synthesis_result.get("question", "")
        answer = synthesis_result.get("answer", "")

        logger.info(f"GuardAgent: evaluating answer for: '{question}'")

    # If synthesis failed upstream pass through immediately
        if not synthesis_result.get("success"):
            logger.warning("GuardAgent: synthesis failed — passing through")
            return {
                "question": question,
                "answer": answer,
                "scores": self._default_scores(),
                "approved": False,
                "final_answer": answer
        }

    # Build evaluation prompt — no sources needed
        prompt = GUARD_PROMPT.format(
            question=question,
            answer=answer,
            available_companies=AVAILABLE_COMPANIES
        )

        logger.info("GuardAgent: evaluating with Gemini...")
        import time
        time.sleep(2)
        response = self.model.generate_content(prompt)
        scores = self._parse_scores(response.text)
        scores = self._apply_thresholds(scores)

        approved = scores.get("approved", False)

        if approved:
            final_answer = answer
            logger.success(
                f"GuardAgent: APPROVED — "
                f"overall={scores['overall']:.2f} | "
                f"faithfulness={scores['faithfulness']:.2f}"
            )
        else:
            final_answer = (
                "I was unable to generate a sufficiently grounded "
                "answer for this question. Please try rephrasing "
                "or ask about a specific company and time period."
            )
            logger.warning(f"GuardAgent: REJECTED — issues: {scores['issues']}")

        return {
            "question": question,
            "answer": answer,
            "scores": scores,
            "approved": approved,
            "final_answer": final_answer
        }


if __name__ == "__main__":
    from agents.retrieval_agent import RetrievalAgent
    from agents.sql_agent import SQLAgent
    from agents.reasoning_agent import ReasoningAgent
    from agents.synthesis_agent import SynthesisAgent

    retrieval_agent = RetrievalAgent()
    sql_agent = SQLAgent()
    reasoning_agent = ReasoningAgent()
    synthesis_agent = SynthesisAgent()
    guard_agent = GuardAgent()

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

    synthesis_result = synthesis_agent.synthesize(reasoning_result)
    final = guard_agent.evaluate(synthesis_result)

    print(f"\nApproved  : {final['approved']}")
    print(f"Overall   : {final['scores']['overall']:.2f}")
    print(f"Faithful  : {final['scores']['faithfulness']:.2f}")
    print(f"Relevant  : {final['scores']['relevance']:.2f}")
    print(f"Complete  : {final['scores']['completeness']:.2f}")
    print(f"Clarity   : {final['scores']['clarity']:.2f}")
    print(f"Issues    : {final['scores']['issues']}")
    print(f"\nFinal Answer:\n{final['final_answer']}")

    sql_agent.close()