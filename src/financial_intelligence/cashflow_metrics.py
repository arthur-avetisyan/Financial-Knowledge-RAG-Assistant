
from typing import Dict, Optional
from src.llm.output_schemas import ExtractedFinancials

class CashFlowCalculator:

    @staticmethod
    def calculate_free_cash_flow(data: ExtractedFinancials) -> Optional[float]:
        """FCF = Operating Cash Flow - Capital Expenditures"""
        if data.operating_cash_flow is not None and data.capital_expenditures is not None:
            # Note: CapEx is sometimes reported as a negative number in filings.
            # We assume abs() handles it safely if extracted as absolute.
            return round(data.operating_cash_flow - abs(data.capital_expenditures), 2)
        return None

    @staticmethod
    def calculate_ocf_to_sales(data: ExtractedFinancials) -> Optional[float]:
        """Operating Cash Flow to Sales Ratio"""
        if data.operating_cash_flow and data.revenue and data.revenue != 0:
            return round((data.operating_cash_flow / data.revenue) * 100, 2)
        return None

    @staticmethod
    def generate_report(data: ExtractedFinancials) -> Dict[str, float]:
        return {
            "free_cash_flow_millions": CashFlowCalculator.calculate_free_cash_flow(data),
            "ocf_to_sales_pct": CashFlowCalculator.calculate_ocf_to_sales(data)
        }



