
from pydantic import BaseModel, Field
from typing import List, Optional

class MetricDataPoint(BaseModel):
    metric_name: str = Field(description="Name of the financial metric or line item (e.g., Revenue, Free Cash Flow, R&D Expenses).")
    value: str = Field(description="The numeric value or percentage as stated in the text. Include currency symbols or suffixes (e.g., $14.2B, 12.5%).")
    context: str = Field(description="Direct textual nuance or qualification surrounding this exact metric figure.")

# --- Valuation Schema ---
class ValuationAnalysisSchema(BaseModel):
    ticker: str = Field(description="Company stock ticker symbol.")
    fiscal_period: str = Field(description="Target reporting year/quarter evaluated.")
    capital_allocation_summary: str = Field(description="Synthesized summary of management's capital allocation strategy (capex, buybacks, debt service).")
    key_valuation_metrics: List[MetricDataPoint] = Field(description="Granular financial figures relevant to intrinsic worth models extracted from the documents.")
    moat_and_growth_drivers: List[str] = Field(description="Identified structural competitive advantages or catalysts driving multi-year compounding.")
    analyst_valuation_conclusion: str = Field(description="Final objective valuation synthesis based strictly on the retrieved financial text.")

# --- Risk Schema ---
class RiskFactor(BaseModel):
    category: str = Field(description="Risk categorization (e.g., Macroeconomic, Operational, Regulatory, Supply Chain, Competitive).")
    description: str = Field(description="Comprehensive articulation of the specific threat vector facing the firm.")
    mitigation_indicators: Optional[str] = Field(description="Any proactive countermeasures or hedging strategies highlighted by management.")

class RiskAssessmentSchema(BaseModel):
    ticker: str = Field(description="Company stock ticker symbol.")
    systemic_risks: List[RiskFactor] = Field(description="Collection of primary vulnerabilities extracted from Item 1A or Item 7.")
    black_swan_exposure_rating: str = Field(description="Qualitative risk tier assessment (LOW, MEDIUM, HIGH) backed by textual evidence.")
    risk_synthesis: str = Field(description="Unified narrative breakdown explaining the risk environment of the company.")

# --- Trend Schema ---
class TrajectoryTrend(BaseModel):
    subject: str = Field(description="The financial metric, product segment, or strategic vector showing a clear direction.")
    direction: str = Field(description="Direction of change (INCREASING, DECREASING, FLAT, VOLATILE).")
    percentage_or_basis_change: Optional[str] = Field(description="Quantified magnitude of change if explicitly detailed in the text.")
    underlying_drivers: str = Field(description="Operational reasons behind this structural shift.")

class TrendAnalysisSchema(BaseModel):
    ticker: str = Field(description="Company stock ticker symbol.")
    core_trajectories: List[TrajectoryTrend] = Field(description="Identified structural transformations across segments or performance lines over time.")
    operational_headwinds: List[str] = Field(description="Frictional elements causing drag on structural operations.")
    forward_looking_guidance_summary: str = Field(description="Management's explicitly stated guidance, macro outlook, or forward run-rate expectations.")

# --- Comparison Schema ---
class ComparativeMatrixRow(BaseModel):
    dimension: str = Field(description="The operational vector or performance benchmark being compared (e.g., Gross Margin, AI Infrastructure Capex).")
    company_a_metric: str = Field(description="Data point/state for Company A.")
    company_b_metric: str = Field(description="Data point/state for Company B.")
    strategic_variance_analysis: str = Field(description="Expert evaluation explaining *why* the metrics diverge and what it implies competitively.")

class PeerComparisonSchema(BaseModel):
    company_a_ticker: str = Field(description="Ticker symbol for Company A.")
    company_b_ticker: str = Field(description="Ticker symbol for Company B.")
    comparative_analysis_matrix: List[ComparativeMatrixRow] = Field(description="Cross-company evaluation mapping across shared operating metrics.")
    relative_competitive_winner: str = Field(description="Objective determination of which peer demonstrates superior structural strength along with a technical rationale summary.")

class ExtractedFinancials(BaseModel):
    """Raw financial data extracted from a single period's text/tables."""
    ticker: str = Field(description="Company ticker symbol")
    year: int = Field(description="Fiscal year")
    quarter: Optional[str] = Field(None, description="Fiscal quarter, e.g., Q1, Q2, or FY for full year")
    revenue: Optional[float] = Field(None, description="Total revenue in millions")
    cost_of_goods_sold: Optional[float] = Field(None, description="Cost of goods sold (COGS) in millions")
    operating_income: Optional[float] = Field(None, description="Operating income in millions")
    net_income: Optional[float] = Field(None, description="Net income in millions")
    operating_cash_flow: Optional[float] = Field(None, description="Net cash provided by operating activities in millions")
    capital_expenditures: Optional[float] = Field(None, description="Capital expenditures (CapEx) in millions")
    total_assets: Optional[float] = Field(None, description="Total assets in millions")
    total_equity: Optional[float] = Field(None, description="Total shareholders' equity in millions")


