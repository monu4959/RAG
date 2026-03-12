# agents/router_agent.py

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
from config.prompts import ROUTER_PROMPT


class RouterAgent:
    """
    First agent in the pipeline.
    Classifies the user question and decides which
    downstream agents to invoke.

    Possible routing decisions:
    - QUALITATIVE  → retrieval agent only
    - QUANTITATIVE → SQL agent only
    - HYBRID       → both agents
    - OUT_OF_SCOPE → neither, return error immediately

    This prevents unnecessary API calls and keeps
    irrelevant context out of the reasoning agent.
    """

    def __init__(self):
        self._load_gemini()

    # ----------------------------------------------------------------
    # Load Gemini
    # ----------------------------------------------------------------
    def _load_gemini(self):
        import google.generativeai as genai

        genai.configure(api_key=GOOGLE_API_KEY)
        self.model = genai.GenerativeModel(GEMINI_MODEL)
        logger.success("RouterAgent: Gemini loaded")

    # ----------------------------------------------------------------
    # Parse Gemini's JSON response safely
    # ----------------------------------------------------------------
    def _parse_response(self, response_text: str) -> dict:
        """
        Gemini should return a JSON object but sometimes
        wraps it in markdown or adds extra text.
        This handles all those cases safely.
        """
        text = response_text.strip()

        # Remove markdown code blocks if present
        if "```" in text:
            lines = text.split("\n")
            lines = [l for l in lines if not l.strip().startswith("```")]
            text = "\n".join(lines)

        # Find JSON object in the response
        # Sometimes Gemini adds text before or after the JSON
        start = text.find("{")
        end = text.rfind("}") + 1

        if start == -1 or end == 0:
            logger.error("RouterAgent: no JSON found in response")
            # Return safe default
            return self._default_routing()

        json_str = text[start:end]

        try:
            return json.loads(json_str)
        except json.JSONDecodeError as e:
            logger.error(f"RouterAgent: JSON parse error: {e}")
            return self._default_routing()

    # ----------------------------------------------------------------
    # Safe default if parsing fails
    # ----------------------------------------------------------------
    def _default_routing(self) -> dict:
        """
        If the router fails for any reason, default to HYBRID.
        Better to call both agents unnecessarily than to miss
        relevant context.
        """
        return {
            "category": "HYBRID",
            "needs_retrieval": True,
            "needs_sql": True,
            "out_of_scope": False,
            "out_of_scope_reason": "",
            "reasoning": "Default routing due to classification failure"
        }

    # ----------------------------------------------------------------
    # Quick keyword check before calling Gemini
    # Catches obvious out of scope questions instantly
    # without wasting an API call
    # ----------------------------------------------------------------
    def _quick_scope_check(self, question: str) -> tuple[bool, str]:
        """
        Fast pre-check before calling Gemini.
        Catches obviously out of scope questions immediately.
        Returns (is_out_of_scope, reason)
        """
        question_lower = question.lower()

        # Companies we have data for
        available_keywords = [
            "apple", "aapl", "microsoft", "msft"
        ]

        # Companies we definitely don't have
        out_of_scope_companies = {
            "tesla": "Tesla",
            "google": "Google/Alphabet",
            "alphabet": "Google/Alphabet",
            "amazon": "Amazon",
            "amzn": "Amazon",
            "meta": "Meta",
            "nvidia": "NVIDIA",
            "nvda": "NVIDIA",
            "netflix": "Netflix",
            "nflx": "Netflix",
            "uber": "Uber",
            "airbnb": "Airbnb",
            "shopify": "Shopify",
            "salesforce": "Salesforce",
            "oracle": "Oracle",
        }

        for keyword, company_name in out_of_scope_companies.items():
            if keyword in question_lower:
                # Make sure it's not also mentioning an available company
                mentions_available = any(
                    a in question_lower for a in available_keywords
                )
                if not mentions_available:
                    return (
                        True,
                        f"{company_name} is not in the knowledge base. "
                        f"Available companies: {AVAILABLE_COMPANIES}"
                    )

        return False, ""

    # ----------------------------------------------------------------
    # Main route method
    # ----------------------------------------------------------------
    def route(self, question: str) -> dict:
        """
        Main entry point for the orchestrator.

        Returns:
        {
            "question": "What was Apple's revenue in 2024?",
            "category": "QUANTITATIVE",
            "needs_retrieval": False,
            "needs_sql": True,
            "out_of_scope": False,
            "out_of_scope_reason": "",
            "reasoning": "Question asks for specific numbers..."
        }
        """
        logger.info(f"RouterAgent: routing question: '{question}'")

        # Step 1: Quick keyword check first (no API call needed)
        is_oos, oos_reason = self._quick_scope_check(question)
        if is_oos:
            logger.warning(f"RouterAgent: out of scope — {oos_reason}")
            return {
                "question": question,
                "category": "OUT_OF_SCOPE",
                "needs_retrieval": False,
                "needs_sql": False,
                "out_of_scope": True,
                "out_of_scope_reason": oos_reason,
                "reasoning": oos_reason
            }

        # Step 2: Ask Gemini to classify the question
        prompt = ROUTER_PROMPT.format(
            question=question,
            available_companies=AVAILABLE_COMPANIES,
            available_data=(
                "SEC Filings 10-K and 10-Q from 2020 to 2025, "
                "structured financials, stock prices, key ratios"
            )
        )

        logger.info("RouterAgent: classifying with Gemini...")
        response = self.model.generate_content(prompt)
        routing = self._parse_response(response.text)

        # Step 3: Add original question to result
        routing["question"] = question

        logger.success(
            f"RouterAgent: classified as {routing.get('category')} "
            f"| retrieval={routing.get('needs_retrieval')} "
            f"| sql={routing.get('needs_sql')} "
            f"| oos={routing.get('out_of_scope')}"
        )

        return routing


# ----------------------------------------------------------------
# Test the agent directly
# ----------------------------------------------------------------
if __name__ == "__main__":
    agent = RouterAgent()

    test_questions = [
        # Should be QUALITATIVE (retrieval only)
        "What are Apple's main risk factors?",
        "How does Microsoft describe its cloud strategy?",

        # Should be QUANTITATIVE (SQL only)
        "What was Apple's revenue for the last 4 quarters?",
        "What is Microsoft's current P/E ratio?",

        # Should be HYBRID (both)
        "Was Apple's 2024 revenue growth good given their risk factors?",
        "How did Microsoft's cloud revenue growth compare to "
        "their stated strategy?",

        # Should be OUT_OF_SCOPE
        "What was Tesla's revenue in 2024?",
        "Compare Apple and Amazon profit margins",
    ]

    for question in test_questions:
        print("\n" + "="*50)
        result = agent.route(question)
        print(f"Question  : {result['question']}")
        print(f"Category  : {result['category']}")
        print(f"Retrieval : {result['needs_retrieval']}")
        print(f"SQL       : {result['needs_sql']}")
        print(f"OOS       : {result['out_of_scope']}")
        print(f"Reasoning : {result['reasoning']}")