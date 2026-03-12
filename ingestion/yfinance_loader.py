# ingestion/yfinance_loader.py

import sqlite3
import yfinance as yf
import pandas as pd
from pathlib import Path
from loguru import logger
from tqdm import tqdm
from datetime import datetime

import sys
sys.path.append(str(Path(__file__).parent.parent))

from config.settings import TARGET_COMPANIES, DATABASE_URL


class YFinanceLoader:

    def __init__(self):
        db_path = DATABASE_URL.replace("sqlite:///", "")
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.db_path = db_path
        self.conn = sqlite3.connect(self.db_path)
        self._create_tables()
        logger.info(f"Database initialized: {self.db_path}")

    # ----------------------------------------------------------------
    # STEP 1: Create all tables
    # ----------------------------------------------------------------
    def _create_tables(self):
        """
        Creates all tables if they don't exist.
        Using IF NOT EXISTS means it's safe to run multiple times.
        """
        cursor = self.conn.cursor()

        cursor.executescript("""

            CREATE TABLE IF NOT EXISTS financials (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticker TEXT NOT NULL,
                company TEXT NOT NULL,
                period TEXT NOT NULL,
                fiscal_year INTEGER,
                fiscal_quarter INTEGER,
                filing_type TEXT,
                revenue REAL,
                gross_profit REAL,
                operating_income REAL,
                net_income REAL,
                ebitda REAL,
                eps_basic REAL,
                eps_diluted REAL,
                research_development REAL,
                selling_general_admin REAL,
                UNIQUE(ticker, period, filing_type)
            );

            CREATE TABLE IF NOT EXISTS balance_sheet (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticker TEXT NOT NULL,
                period TEXT NOT NULL,
                total_assets REAL,
                total_liabilities REAL,
                stockholders_equity REAL,
                total_debt REAL,
                cash_and_equivalents REAL,
                current_assets REAL,
                current_liabilities REAL,
                UNIQUE(ticker, period)
            );

            CREATE TABLE IF NOT EXISTS cash_flow (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticker TEXT NOT NULL,
                period TEXT NOT NULL,
                operating_cash_flow REAL,
                capital_expenditure REAL,
                free_cash_flow REAL,
                dividends_paid REAL,
                stock_buybacks REAL,
                UNIQUE(ticker, period)
            );

            CREATE TABLE IF NOT EXISTS key_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticker TEXT NOT NULL,
                fetched_at TEXT NOT NULL,
                market_cap REAL,
                pe_ratio REAL,
                forward_pe REAL,
                price_to_book REAL,
                price_to_sales REAL,
                ev_to_ebitda REAL,
                profit_margin REAL,
                operating_margin REAL,
                return_on_equity REAL,
                return_on_assets REAL,
                debt_to_equity REAL,
                current_ratio REAL,
                dividend_yield REAL
            );

            CREATE TABLE IF NOT EXISTS stock_prices (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticker TEXT NOT NULL,
                date TEXT NOT NULL,
                open_price REAL,
                high_price REAL,
                low_price REAL,
                close_price REAL,
                volume INTEGER,
                UNIQUE(ticker, date)
            );

        """)

        self.conn.commit()
        logger.success("All tables ready")

    # ----------------------------------------------------------------
    # Helper: safely convert any value to float
    # ----------------------------------------------------------------
    def _safe_float(self, value):
        try:
            if pd.isna(value):
                return None
            return float(value)
        except (TypeError, ValueError):
            return None

    # ----------------------------------------------------------------
    # Helper: get a metric trying multiple possible column names
    # yfinance column names can vary slightly between companies
    # ----------------------------------------------------------------
    def _get_metric(self, row, *possible_names):
        for name in possible_names:
            if name in row.index:
                val = self._safe_float(row[name])
                if val is not None:
                    return val
        return None

    # ----------------------------------------------------------------
    # STEP 2: Load income statement
    # ----------------------------------------------------------------
    def load_income_statement(self, ticker: str, company_name: str):
        logger.info(f"Loading income statement: {ticker}")

        try:
            stock = yf.Ticker(ticker)

            for filing_type, df in [
                ("quarterly", stock.quarterly_financials),
                ("annual", stock.financials)
            ]:
                if df is None or df.empty:
                    logger.warning(f"No {filing_type} financials for {ticker}")
                    continue

                df = df.T
                df.index = pd.to_datetime(df.index)
                cursor = self.conn.cursor()

                for period_date, row in df.iterrows():
                    period_str = period_date.strftime("%Y-%m-%d")
                    fiscal_year = period_date.year
                    fiscal_quarter = (
                        period_date.quarter
                        if filing_type == "quarterly"
                        else None
                    )

                    cursor.execute("""
                        INSERT OR REPLACE INTO financials
                        (ticker, company, period, fiscal_year, fiscal_quarter,
                         filing_type, revenue, gross_profit, operating_income,
                         net_income, ebitda, eps_basic, eps_diluted,
                         research_development, selling_general_admin)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        ticker, company_name, period_str,
                        fiscal_year, fiscal_quarter, filing_type,
                        self._get_metric(row, "Total Revenue", "Revenue"),
                        self._get_metric(row, "Gross Profit"),
                        self._get_metric(row, "Operating Income", "EBIT"),
                        self._get_metric(row, "Net Income"),
                        self._get_metric(row, "EBITDA", "Normalized EBITDA"),
                        self._get_metric(row, "Basic EPS"),
                        self._get_metric(row, "Diluted EPS"),
                        self._get_metric(row, "Research And Development"),
                        self._get_metric(
                            row,
                            "Selling General And Administration",
                            "Selling General Administrative"
                        ),
                    ))

                self.conn.commit()
                logger.success(f"{ticker} {filing_type} income statement loaded")

        except Exception as e:
            logger.error(f"Income statement error for {ticker}: {e}")

    # ----------------------------------------------------------------
    # STEP 3: Load balance sheet
    # ----------------------------------------------------------------
    def load_balance_sheet(self, ticker: str):
        logger.info(f"Loading balance sheet: {ticker}")

        try:
            stock = yf.Ticker(ticker)
            df = stock.quarterly_balance_sheet

            if df is None or df.empty:
                logger.warning(f"No balance sheet for {ticker}")
                return

            df = df.T
            df.index = pd.to_datetime(df.index)
            cursor = self.conn.cursor()

            for period_date, row in df.iterrows():
                period_str = period_date.strftime("%Y-%m-%d")

                cursor.execute("""
                    INSERT OR REPLACE INTO balance_sheet
                    (ticker, period, total_assets, total_liabilities,
                     stockholders_equity, total_debt, cash_and_equivalents,
                     current_assets, current_liabilities)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    ticker, period_str,
                    self._get_metric(row, "Total Assets"),
                    self._get_metric(
                        row,
                        "Total Liabilities Net Minority Interest",
                        "Total Liabilities"
                    ),
                    self._get_metric(
                        row,
                        "Stockholders Equity",
                        "Common Stock Equity"
                    ),
                    self._get_metric(row, "Total Debt", "Net Debt"),
                    self._get_metric(
                        row,
                        "Cash And Cash Equivalents",
                        "Cash Cash Equivalents And Short Term Investments"
                    ),
                    self._get_metric(row, "Current Assets"),
                    self._get_metric(row, "Current Liabilities"),
                ))

            self.conn.commit()
            logger.success(f"{ticker} balance sheet loaded")

        except Exception as e:
            logger.error(f"Balance sheet error for {ticker}: {e}")

    # ----------------------------------------------------------------
    # STEP 4: Load cash flow
    # ----------------------------------------------------------------
    def load_cash_flow(self, ticker: str):
        logger.info(f"Loading cash flow: {ticker}")

        try:
            stock = yf.Ticker(ticker)
            df = stock.quarterly_cashflow

            if df is None or df.empty:
                logger.warning(f"No cash flow for {ticker}")
                return

            df = df.T
            df.index = pd.to_datetime(df.index)
            cursor = self.conn.cursor()

            for period_date, row in df.iterrows():
                period_str = period_date.strftime("%Y-%m-%d")

                operating = self._get_metric(
                    row,
                    "Operating Cash Flow",
                    "Cash Flow From Continuing Operating Activities"
                )
                capex = self._get_metric(
                    row,
                    "Capital Expenditure",
                    "Purchase Of Property Plant And Equipment"
                )

                # Free cash flow = operating cash flow + capex
                # capex is negative in yfinance so we add it
                free_cf = None
                if operating is not None and capex is not None:
                    free_cf = operating + capex

                cursor.execute("""
                    INSERT OR REPLACE INTO cash_flow
                    (ticker, period, operating_cash_flow,
                     capital_expenditure, free_cash_flow,
                     dividends_paid, stock_buybacks)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (
                    ticker, period_str,
                    operating, capex, free_cf,
                    self._get_metric(
                        row,
                        "Payment Of Dividends",
                        "Common Stock Dividend Paid"
                    ),
                    self._get_metric(
                        row,
                        "Repurchase Of Capital Stock",
                        "Purchase Of Business"
                    ),
                ))

            self.conn.commit()
            logger.success(f"{ticker} cash flow loaded")

        except Exception as e:
            logger.error(f"Cash flow error for {ticker}: {e}")

    # ----------------------------------------------------------------
    # STEP 5: Load key metrics / ratios
    # ----------------------------------------------------------------
    def load_key_metrics(self, ticker: str):
        logger.info(f"Loading key metrics: {ticker}")

        try:
            stock = yf.Ticker(ticker)
            info = stock.info

            if not info:
                logger.warning(f"No info for {ticker}")
                return

            cursor = self.conn.cursor()
            cursor.execute("""
                INSERT INTO key_metrics
                (ticker, fetched_at, market_cap, pe_ratio, forward_pe,
                 price_to_book, price_to_sales, ev_to_ebitda,
                 profit_margin, operating_margin, return_on_equity,
                 return_on_assets, debt_to_equity, current_ratio,
                 dividend_yield)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                ticker,
                datetime.now().isoformat(),
                self._safe_float(info.get("marketCap")),
                self._safe_float(info.get("trailingPE")),
                self._safe_float(info.get("forwardPE")),
                self._safe_float(info.get("priceToBook")),
                self._safe_float(info.get("priceToSalesTrailing12Months")),
                self._safe_float(info.get("enterpriseToEbitda")),
                self._safe_float(info.get("profitMargins")),
                self._safe_float(info.get("operatingMargins")),
                self._safe_float(info.get("returnOnEquity")),
                self._safe_float(info.get("returnOnAssets")),
                self._safe_float(info.get("debtToEquity")),
                self._safe_float(info.get("currentRatio")),
                self._safe_float(info.get("dividendYield")),
            ))

            self.conn.commit()
            logger.success(f"{ticker} key metrics loaded")

        except Exception as e:
            logger.error(f"Key metrics error for {ticker}: {e}")

    # ----------------------------------------------------------------
    # STEP 6: Load stock prices
    # ----------------------------------------------------------------
    def load_stock_prices(self, ticker: str, period: str = "2y"):
        logger.info(f"Loading stock prices: {ticker} ({period})")

        try:
            stock = yf.Ticker(ticker)
            hist = stock.history(period=period)

            if hist.empty:
                logger.warning(f"No price history for {ticker}")
                return

            cursor = self.conn.cursor()

            for date, row in hist.iterrows():
                date_str = date.strftime("%Y-%m-%d")
                cursor.execute("""
                    INSERT OR IGNORE INTO stock_prices
                    (ticker, date, open_price, high_price,
                     low_price, close_price, volume)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (
                    ticker, date_str,
                    self._safe_float(row.get("Open")),
                    self._safe_float(row.get("High")),
                    self._safe_float(row.get("Low")),
                    self._safe_float(row.get("Close")),
                    int(row.get("Volume", 0))
                    if pd.notna(row.get("Volume")) else None,
                ))

            self.conn.commit()
            logger.success(f"{ticker} stock prices loaded: {len(hist)} days")

        except Exception as e:
            logger.error(f"Stock prices error for {ticker}: {e}")

    # ----------------------------------------------------------------
    # STEP 7: Load everything for one company
    # ----------------------------------------------------------------
    def load_company(self, ticker: str):
        logger.info(f"\n{'='*40}")
        logger.info(f"Loading all data: {ticker}")
        logger.info(f"{'='*40}")

        # Get company name
        try:
            stock = yf.Ticker(ticker)
            company_name = stock.info.get("longName", ticker)
        except Exception:
            company_name = ticker

        self.load_income_statement(ticker, company_name)
        self.load_balance_sheet(ticker)
        self.load_cash_flow(ticker)
        self.load_key_metrics(ticker)
        self.load_stock_prices(ticker)

    # ----------------------------------------------------------------
    # STEP 8: Print database summary
    # ----------------------------------------------------------------
    def print_summary(self):
        cursor = self.conn.cursor()

        print("\n" + "="*40)
        print("DATABASE SUMMARY")
        print("="*40)

        tables = [
            "financials",
            "balance_sheet",
            "cash_flow",
            "key_metrics",
            "stock_prices"
        ]

        for table in tables:
            try:
                cursor.execute(f"SELECT COUNT(*) FROM {table}")
                count = cursor.fetchone()[0]

                cursor.execute(
                    f"SELECT DISTINCT ticker FROM {table}"
                )
                tickers = [r[0] for r in cursor.fetchall()]

                print(f"{table}: {count} rows | {tickers}")
            except Exception as e:
                logger.error(f"Error querying {table}: {e}")

    def close(self):
        self.conn.close()


if __name__ == "__main__":
    loader = YFinanceLoader()

    # Start with AAPL and MSFT
    for ticker in ["AAPL", "MSFT"]:
        loader.load_company(ticker)

    loader.print_summary()
    loader.close()