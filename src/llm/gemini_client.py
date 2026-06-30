
import os
import logging
from pathlib import Path
from typing import Type
from pydantic import BaseModel
from google import genai
from google.genai import types

logger = logging.getLogger(__name__)

class GeminiFinancialClient:
    def __init__(self, api_key: str = None):
        """
        Production execution client wrapper for Gemini interactions.
        Uses the official google-genai SDK architecture framework.
        """
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError(
                "[✘] Gemini API Key missing. Inject via parameters or export GEMINI_API_KEY environment variable.")

        self.client = genai.Client(api_key=self.api_key)
        self.model_name = "gemini-2.5-flash"
        self.prompts_dir = Path(__file__).resolve().parent / "prompts"

    def _load_prompt_template(self, template_name: str) -> str:
        """Reads a specific instruction template text file from storage."""
        template_path = self.prompts_dir / f"{template_name}.txt"
        if not template_path.exists():
            raise FileNotFoundError(f"[✘] Prompt template asset missing at: {template_path}")
        with open(template_path, "r", encoding="utf-8") as f:
            return f.read()

    def generate_structured_analysis(
            self,
            template_name: str,
            template_kwargs: dict,
            response_schema: Type[BaseModel],
            temperature: float = 0.0
    ) -> BaseModel:
        """Executes an inference run over a prompt template on disk."""
        raw_template = self._load_prompt_template(template_name)
        formatted_prompt = raw_template.format(**template_kwargs)
        return self.extract_structured_data(formatted_prompt, response_schema, temperature)

    def extract_structured_data(
            self,
            prompt: str,
            response_schema: Type[BaseModel],
            temperature: float = 0.0
    ) -> BaseModel:
        """
        Executes an inference run using a dynamically generated raw prompt string.
        Ideal for RAG pipelines where the context size and content vary per chunk.
        """
        config = types.GenerateContentConfig(
            temperature=temperature,
            response_mime_type="application/json",
            response_schema=response_schema,
            system_instruction=(
                "You are an elite, objective financial analysis AI. "
                "Your evaluations must rely exclusively on the text blocks provided. "
                "Never assume or extrapolate numbers unless they are explicit in the source text blocks. "
                "Output your response as a single, perfectly structured JSON object conforming precisely to the requested schema."
            )
        )

        try:
            logger.info(f"[*] Dispatching structured inference request to Gemini via model: '{self.model_name}'...")

            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=config
            )

            raw_text_output = response.text
            structured_pydantic_object = response_schema.model_validate_json(raw_text_output)

            logger.info("[✓] Successfully received structured validation object from Gemini.")
            return structured_pydantic_object

        except Exception as e:
            logger.error(f"[✘] Critical generation exception hit during Gemini structured tracking pipeline: {str(e)}")
            raise e


