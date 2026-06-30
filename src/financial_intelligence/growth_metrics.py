
from typing import Dict, Optional
from src.llm.output_schemas import ExtractedFinancials

class GrowthCalculator:

    @staticmethod
    def calculate_growth(current: Optional[float], prior: Optional[float]) -> Optional[float]:
        """Generic growth calculation: (Current - Prior) / ABS(Prior)"""
        if current is not None and prior is not None and prior != 0:
            return round(((current - prior) / abs(prior)) * 100, 2)
        return None

    @staticmethod
    def calculate_yoy_growth(current_year: ExtractedFinancials, prior_year: ExtractedFinancials) -> Dict[str, float]:
        """Compares two ExtractedFinancials objects to generate a growth report."""
        return {
            "revenue_growth_pct": GrowthCalculator.calculate_growth(current_year.revenue, prior_year.revenue),
            "net_income_growth_pct": GrowthCalculator.calculate_growth(current_year.net_income, prior_year.net_income),
            "operating_income_growth_pct": GrowthCalculator.calculate_growth(current_year.operating_income,
                                                                             prior_year.operating_income)
        }


