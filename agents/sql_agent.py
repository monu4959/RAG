# agents/sql_agent.py

import sqlite3
import json
from pathlib import Path
from loguru import logger

import sys
sys.path.append(str(Path(__file__).parent.parent))

from config.settings import (
    DATABASE_URL,
    SQL_RESULT_LIMIT,
    GOOGLE_API_KEY,
    GEMINI_MODEL,
    AVAILABLE_COMPANIES
)
from config.prompts import SQL_PROMPT


class SQLAgent:
    """
    Converts natural language questions into SQL queries,
    executes them against the financial database, and returns
    structured results.

    This agent answers the question:
    "What exact numbers from our structured database
    are relevant to this user question?"

    Flow:
    Question → Gemini generates SQL → validate → execute → format results
    """

    def __init__(self):
        self._load_gemini()
        self._load_database()

    # ----------------------------------------------------------------
    # Load Gemini
    # ----------------------------------------------------------------
    def _load_gemini(self):
        import google.generativeai as genai

        genai.configure(api_key=GOOGLE_API_KEY)
        self.model = genai.GenerativeModel(GEMINI_MODEL)
        logger.success("SQLAgent: Gemini loaded")

    # ----------------------------------------------------------------
    # Load database connection
    # ----------------------------------------------------------------
    def _load_database(self):
        db_path = DATABASE_URL.replace("sqlite:///", "")

        if not Path(db_path).exists():
            logger.error(f"Database not found: {db_path}")
            logger.error("Run yfinance_loader.py first")
            raise FileNotFoundError(f"Database not found: {db_path}")

        self.conn = sqlite3.connect(db_path)

        # row_factory makes rows behave like dicts
        # so you can do row["ticker"] instead of row[0]
        self.conn.row_factory = sqlite3.Row

        logger.success(f"SQLAgent: database connected")

    # ----------------------------------------------------------------
    # Step 1: Generate SQL from natural language using Gemini
    # ----------------------------------------------------------------
    def _generate_sql(self, question: str) -> str:
        """
        Sends the question to Gemini with the database schema
        and asks it to write a SQL query.

        The prompt includes:
        - The full database schema (all table and column names)
        - The available companies
        - Rules for writing safe, correct SQL
        """
        prompt = SQL_PROMPT.format(
            question=question,
            available_companies=AVAILABLE_COMPANIES
        )

        logger.info(f"SQLAgent: generating SQL for: '{question}'")
        response = self.model.generate_content(prompt)
        sql = response.text.strip()

        # Gemini sometimes wraps SQL in markdown code blocks
        # like ```sql ... ``` — strip those out
        if "```" in sql:
            lines = sql.split("\n")
            lines = [l for l in lines if not l.strip().startswith("```")]
            sql = "\n".join(lines)

        sql = sql.strip().rstrip(";").strip()
        logger.info(f"SQLAgent: generated SQL:\n{sql}")
        return sql

    # ----------------------------------------------------------------
    # Step 2: Validate SQL is safe to execute
    # ----------------------------------------------------------------
    def _validate_sql(self, sql: str) -> tuple[bool, str]:
        """
        Safety check before executing any SQL.
        We only allow SELECT statements — never anything
        that could modify or delete data.

        Returns (is_valid, reason)
        """
        sql_upper = sql.upper().strip()

        # Must start with SELECT
        if not sql_upper.startswith("SELECT"):
            return False, "Only SELECT queries are allowed"

        # Block any data modification keywords
        dangerous_keywords = [
            "DROP", "DELETE", "INSERT",
            "UPDATE", "ALTER", "CREATE",
            "TRUNCATE", "REPLACE"
        ]
        for keyword in dangerous_keywords:
            if keyword in sql_upper:
                return False, f"Keyword '{keyword}' is not allowed"

        return True, "Valid"

    # ----------------------------------------------------------------
    # Step 3: Execute SQL against the database
    # ----------------------------------------------------------------
    def _execute_sql(self, sql: str) -> list[dict]:
        """
        Runs the SQL query and returns results as a list of dicts.
        Automatically adds LIMIT if not present to prevent
        accidentally returning thousands of rows.
        """
        # Add limit if not already there
        if "LIMIT" not in sql.upper():
            sql = f"{sql} LIMIT {SQL_RESULT_LIMIT}"

        try:
            cursor = self.conn.cursor()
            cursor.execute(sql)
            rows = cursor.fetchall()

            # Convert sqlite3.Row objects to plain Python dicts
            results = [dict(row) for row in rows]
            logger.success(
                f"SQLAgent: query returned {len(results)} rows"
            )
            return results

        except sqlite3.Error as e:
            logger.error(f"SQLAgent: SQL execution error: {e}")
            return []

    # ----------------------------------------------------------------
    # Step 4: Format results into readable string for reasoning agent
    # ----------------------------------------------------------------
    def _format_results(self, results: list[dict], sql: str) -> str:
        """
        Converts raw SQL results into a clean readable string.
        This string gets injected into the reasoning agent's prompt
        as the "Structured Financial Data" section.

        Example output:
        SQL Query: SELECT ticker, period, revenue FROM financials...
        Results:
          Row 1: ticker: AAPL | period: 2024-06-29 | revenue: 85777000000
          Row 2: ticker: AAPL | period: 2024-03-30 | revenue: 90753000000
        """
        if not results:
            return (
                "No data found in the database for this query.\n"
                f"SQL attempted: {sql}"
            )

        # Format large numbers to be human readable
        def format_value(v):
            if isinstance(v, float) and abs(v) > 1_000_000:
                return f"${v:,.0f}"
            if isinstance(v, float):
                return f"{v:.4f}"
            return str(v) if v is not None else "N/A"

        lines = [
            f"SQL Query: {sql}",
            f"Rows returned: {len(results)}",
            "Results:"
        ]

        for i, row in enumerate(results):
            row_str = " | ".join(
                f"{k}: {format_value(v)}"
                for k, v in row.items()
                if v is not None
            )
            lines.append(f"  Row {i+1}: {row_str}")

        return "\n".join(lines)

    # ----------------------------------------------------------------
    # Step 5: Handle out of scope questions gracefully
    # ----------------------------------------------------------------
    def _is_out_of_scope(self, question: str) -> bool:
        """
        Quick check if the question is obviously about a company
        we don't have data for.
        We do a simple keyword check here — the router agent
        does a more thorough classification upstream.
        """
        question_lower = question.lower()

        # Companies we DO have
        available = ["apple", "aapl", "microsoft", "msft"]

        # Known companies we DON'T have
        out_of_scope_companies = [
            "tesla", "google", "alphabet", "amazon", "meta",
            "nvidia", "netflix", "uber", "airbnb", "shopify"
        ]

        for company in out_of_scope_companies:
            if company in question_lower:
                # Double check it's not also mentioning
                # an available company
                mentions_available = any(
                    a in question_lower for a in available
                )
                if not mentions_available:
                    return True

        return False

    # ----------------------------------------------------------------
    # Main query method — called by the orchestrator
    # ----------------------------------------------------------------
    def query(self, question: str) -> dict:
        """
        Main entry point for the orchestrator.

        Returns:
        {
            "question": "What was Apple's net income last 4 quarters?",
            "sql": "SELECT period, net_income FROM financials...",
            "results": [{"period": "2024-06-29", "net_income": ...}],
            "formatted": "SQL Query: ...\nResults:\n  Row 1: ...",
            "success": True,
            "out_of_scope": False
        }
        """
        logger.info(f"SQLAgent: processing: '{question}'")

        # Check if obviously out of scope
        if self._is_out_of_scope(question):
            msg = (
                f"Data not available. This system only contains "
                f"data for {AVAILABLE_COMPANIES}."
            )
            logger.warning(f"SQLAgent: out of scope question")
            return {
                "question": question,
                "sql": None,
                "results": [],
                "formatted": msg,
                "success": False,
                "out_of_scope": True
            }

        # Generate SQL
        sql = self._generate_sql(question)

        # Validate
        is_valid, reason = self._validate_sql(sql)
        if not is_valid:
            logger.warning(f"SQLAgent: invalid SQL — {reason}")
            return {
                "question": question,
                "sql": sql,
                "results": [],
                "formatted": f"Could not generate a safe query: {reason}",
                "success": False,
                "out_of_scope": False
            }

        # Execute
        results = self._execute_sql(sql)

        # Format
        formatted = self._format_results(results, sql)

        return {
            "question": question,
            "sql": sql,
            "results": results,
            "formatted": formatted,
            "success": len(results) > 0,
            "out_of_scope": False
        }

    def close(self):
        self.conn.close()


# ----------------------------------------------------------------
# Test the agent directly
# ----------------------------------------------------------------
if __name__ == "__main__":
    agent = SQLAgent()

    test_questions = [
        # In scope — quantitative
        "What was Apple's revenue for the last 4 quarters?",
        "Compare Apple and Microsoft net income for 2024?",
        "What is Apple's current P/E ratio and profit margin?",
        "What was Microsoft's free cash flow in the last 2 quarters?",

        # Out of scope — should be declined gracefully
        "What was Apple's revenue in 2024?",
    ]

    for question in test_questions:
        print("\n" + "="*50)
        result = agent.query(question)
        print(f"Question : {result['question']}")
        print(f"Success  : {result['success']}")
        print(f"OOS      : {result['out_of_scope']}")
        print(f"SQL      : {result['sql']}")
        print(f"Results  :\n{result['formatted']}")

    agent.close()