
from typing import List, Dict, Any, Optional
from src.llm.output_schemas import ExtractedFinancials
from src.llm.gemini_client import GeminiFinancialClient

#import time

class MetricExtractor:
    def __init__(self, llm_client: GeminiFinancialClient):
        self.llm = llm_client
        self.extraction_prompt = """
        You are a highly precise financial extraction AI. Your job is to extract exact financial 
        metrics from the provided SEC filing excerpts. 

        Rules:
        1. Extract the values EXACTLY as they appear, but convert them to MILLIONS. 
        2. If a value is missing or cannot be confidently found in the text, return null.
        3. DO NOT calculate values yourself; only extract what is explicitly stated.

        Context Data:
        {context}
        """

    def extract_from_chunks(self, retrieved_chunks: List[Dict[str, Any]]) -> List[ExtractedFinancials]:
        """
        Takes retrieved chunks, groups them by temporal context, and extracts metrics.
        """
        extracted_data = []

        for chunk in retrieved_chunks:
            context_text = chunk.get("page_content", "")
            metadata = chunk.get("metadata", {})

            prompt = self.extraction_prompt.format(context=context_text)

            try:
                # Updated parameter name to 'response_schema' to match the aligned client interface
                result: ExtractedFinancials = self.llm.extract_structured_data(
                    prompt=prompt,
                    response_schema=ExtractedFinancials
                )

                # Overlay metadata just in case the LLM missed it
                result.ticker = result.ticker or metadata.get("ticker", "UNKNOWN")
                result.year = result.year or metadata.get("year", 0)

                extracted_data.append(result)
                #time.sleep(1.5)  # Pauses for 1.5 seconds between API calls
            except Exception as e:
                print(f"Failed to extract metrics from chunk: {e}")

        return self._deduplicate_and_merge(extracted_data)

    def _deduplicate_and_merge(self, data: List[ExtractedFinancials]) -> List[ExtractedFinancials]:
        """Merge partial extractions for the same year/quarter into single complete records."""
        merged = {}
        for item in data:
            key = f"{item.ticker}_{item.year}_{item.quarter}"
            if key not in merged:
                merged[key] = item
            else:
                # Upgraded to Pydantic V2 syntax (model_dump) to match gemini_client's validate_json
                for field, value in item.model_dump(exclude_none=True).items():
                    setattr(merged[key], field, value)
        return list(merged.values())


