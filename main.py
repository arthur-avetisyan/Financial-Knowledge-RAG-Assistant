
import os
import sys
import json
import argparse
import logging
from pathlib import Path
from typing import List, Dict, Any

# 1. Hydrate environment variables from your root directory .env file
from dotenv import load_dotenv

# Core Application Imports
from src.retrieval.retrieval_pipeline import FinancialRetrievalPipeline
from src.llm.gemini_client import GeminiFinancialClient
from src.financial_intelligence.metric_extractor import MetricExtractor
from src.llm.output_schemas import (
    ValuationAnalysisSchema,
    RiskAssessmentSchema,
    TrendAnalysisSchema,
    PeerComparisonSchema,
    ExtractedFinancials
)

# Citation Layer Integration
from src.citation.source_grounding import SourceGroundingManager
from src.citation.citation_validator import CitationValidator

# Setup Production Logging Configuration
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("financial_rag_orchestrator")

def parse_command_line_arguments() -> argparse.Namespace:
    """Configures systemic CLI argument requirements for financial evaluations."""
    parser = argparse.ArgumentParser(
        description="Enterprise Financial Intelligence Engine — End-to-End Execution Entry Point."
    )

    # Structural System Paths
    parser.add_argument(
        "--index_dir",
        type=str,
        required=True,
        help="Path to the directory containing FAISS indices and indexed document artifacts."
    )
    parser.add_argument(
        "--config_path",
        type=str,
        default=None,
        help="Optional path to custom retrieval_config.yaml. System defaults if unassigned."
    )

    # Execution Task Specifications
    parser.add_argument(
        "--task",
        type=str,
        required=True,
        choices=["valuation", "risk", "trend", "compare", "metrics"],
        help="Target processing task pipeline to invoke."
    )

    # Query Constraints and Filters
    parser.add_argument(
        "--query",
        type=str,
        required=True,
        help="The analytical query or investigative research prompt to evaluate."
    )
    parser.add_argument(
        "--ticker",
        type=str,
        default=None,
        help="Target equity ticker symbol for strict hard metadata filtering (e.g., NVDA)."
    )
    parser.add_argument(
        "--year",
        type=int,
        default=None,
        help="Target calendar/fiscal year for strict hard metadata filtering (e.g., 2024)."
    )
    parser.add_argument(
        "--top_n",
        type=int,
        default=5,
        help="Maximum compressed chunk payloads to route through to the inference prompt."
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional file path destination to serialize the finalized verified JSON analysis output."
    )

    return parser.parse_args()


def execute_analytical_rag_flow(
        retrieval_pipeline: FinancialRetrievalPipeline,
        gemini_client: GeminiFinancialClient,
        args: argparse.Namespace
) -> Dict[str, Any]:
    """
    Orchestrates the entire multi-channel semantic search, inline grounding injection,
    structured Gemini response synthesis, and automated citation validation sequence.
    """
    task_registry = {
        "valuation": {"prompt_file": "valuation_prompt", "schema": ValuationAnalysisSchema},
        "risk": {"prompt_file": "risk_prompt", "schema": RiskAssessmentSchema},
        "trend": {"prompt_file": "trend_prompt", "schema": TrendAnalysisSchema},
        "compare": {"prompt_file": "comparison_prompt", "schema": PeerComparisonSchema},
    }

    cfg = task_registry[args.task]
    target_schema = cfg["schema"]

    logger.info(f"[*] Dispatching contextual retrieval requests for ticker: {args.ticker}...")
    retrieved_chunks = retrieval_pipeline.execute_pipeline(
        query=args.query,
        ticker=args.ticker,
        year=args.year,
        top_n_final=args.top_n
    )

    if not retrieved_chunks:
        logger.warning("[!] The retrieval engine returned 0 document blocks for the filter criteria specified.")
        return {"status": "NO_CONTEXT_RETRIEVED", "data": {}, "citations": {}}

    normalized_chunks = []
    for chunk in retrieved_chunks:
        normalized_chunks.append({
            "text": chunk.get("page_content", chunk.get("text", "")),
            "metadata": chunk.get("metadata", {})
        })

    grounding_manager = SourceGroundingManager()
    xml_context_tree = grounding_manager.register_retrieved_chunks(normalized_chunks)

    base_template = gemini_client._load_prompt_template(cfg["prompt_file"])

    try:
        formatted_base_prompt = base_template.format(query=args.query, ticker=args.ticker or "Selected Firm")
    except KeyError:
        formatted_base_prompt = base_template

    augmented_prompt = (
        f"{formatted_base_prompt}\n\n"
        f"=== MANDATORY GROUNDING CONSTRAINTS ===\n"
        f"1. Every factual assertion, financial data point, or management narrative statement "
        f"you write in the JSON properties MUST be explicitly tied to its source block via inline tags.\n"
        f"2. Append the target token marker (e.g., [DOC-001]) directly inside the text properties.\n"
        f"3. Do not formulate any metrics or assumptions missing from the blocks below.\n\n"
        f"=== AVAILABLE FILING CONTEXT DATABASE ===\n"
        f"{xml_context_tree}\n"
        f"=========================================\n"
        f"FINAL TARGET USER QUERY: {args.query}\n"
    )

    structured_pydantic_response = gemini_client.extract_structured_data(
        prompt=augmented_prompt,
        response_schema=target_schema,
        temperature=0.0
    )

    logger.info("[*] Running generated structural outputs through Citation Verification layer...")
    validator = CitationValidator(grounding_manager)
    final_payload = validator.validate_and_enrich(structured_pydantic_response)

    return final_payload


def execute_raw_metrics_extraction(
        retrieval_pipeline: FinancialRetrievalPipeline,
        gemini_client: GeminiFinancialClient,
        args: argparse.Namespace
) -> Dict[str, Any]:
    """Runs high-density metric table groupings using the programmatic MetricExtractor framework."""
    logger.info("[*] Initializing programmatic metric extraction routine...")

    retrieved_chunks = retrieval_pipeline.execute_pipeline(
        query=args.query,
        ticker=args.ticker,
        year=args.year,
        top_n_final=args.top_n
    )

    extractor_compatible_chunks = []
    for chunk in retrieved_chunks:
        extractor_compatible_chunks.append({
            "page_content": chunk.get("page_content", chunk.get("text", "")),
            "metadata": chunk.get("metadata", {})
        })

    extractor = MetricExtractor(llm_client=gemini_client)
    extracted_financials_list: List[ExtractedFinancials] = extractor.extract_from_chunks(extractor_compatible_chunks)

    serialized_records = [record.model_dump() for record in extracted_financials_list]

    return {
        "status": "EXTRACTED",
        "data": {
            "ticker_context": args.ticker,
            "records_compiled": len(serialized_records),
            "financial_statements": serialized_records
        },
        "citations": {
            "note": "Metrics extracted directly from specific targeted structural filing periods."
        }
    }


def main():
    """Main execution orchestrator initialization loop."""
    # Instantly pull in .env variables at runtime start
    load_dotenv()

    args = parse_command_line_arguments()

    if not os.path.exists(args.index_dir):
        logger.error(f"[✘] Index Directory target destination could not be located: {args.index_dir}")
        sys.exit(1)

    try:
        logger.info("[*] Initializing operational client orchestration pipelines...")
        retrieval_pipeline = FinancialRetrievalPipeline(
            index_directory=args.index_dir,
            config_path=args.config_path
        )
        gemini_client = GeminiFinancialClient()

        if args.task == "metrics":
            output_payload = execute_raw_metrics_extraction(retrieval_pipeline, gemini_client, args)
        else:
            output_payload = execute_analytical_rag_flow(retrieval_pipeline, gemini_client, args)

        print("\n" + "=" * 60 + "\n ENGINE OPERATION ANALYSIS RUN SUMMARY \n" + "=" * 60)
        print(json.dumps(output_payload, indent=2))
        print("=" * 60 + "\n")

        if args.output:
            output_file = Path(args.output)
            output_file.parent.mkdir(parents=True, exist_ok=True)
            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(output_payload, f, indent=2, ensure_ascii=False)
            logger.info(f"[✓] Finalized verification payload successfully serialized to target: {args.output}")

    except Exception as e:
        logger.critical(f"[✘] Execution thread failed during main orchestration run sequence: {str(e)}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()



