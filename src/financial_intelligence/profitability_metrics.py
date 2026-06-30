
from typing import Dict, Optional
from src.llm.output_schemas import ExtractedFinancials

class ProfitabilityCalculator:

    @staticmethod
    def calculate_gross_margin(data: ExtractedFinancials) -> Optional[float]:
        if data.revenue and data.cost_of_goods_sold and data.revenue != 0:
            gross_profit = data.revenue - data.cost_of_goods_sold
            return round((gross_profit / data.revenue) * 100, 2)
        return None

    @staticmethod
    def calculate_operating_margin(data: ExtractedFinancials) -> Optional[float]:
        if data.operating_income and data.revenue and data.revenue != 0:
            return round((data.operating_income / data.revenue) * 100, 2)
        return None

    @staticmethod
    def calculate_net_margin(data: ExtractedFinancials) -> Optional[float]:
        if data.net_income and data.revenue and data.revenue != 0:
            return round((data.net_income / data.revenue) * 100, 2)
        return None

    @staticmethod
    def generate_report(data: ExtractedFinancials) -> Dict[str, float]:
        """Returns a dictionary of calculated profitability metrics."""
        return {
            "gross_margin_pct": ProfitabilityCalculator.calculate_gross_margin(data),
            "operating_margin_pct": ProfitabilityCalculator.calculate_operating_margin(data),
            "net_margin_pct": ProfitabilityCalculator.calculate_net_margin(data)
        }



