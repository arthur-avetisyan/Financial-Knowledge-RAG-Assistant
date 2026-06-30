
import logging
import re

logger = logging.getLogger(__name__)

class FinancialContextCompressor:
    def __init__(self, max_tokens_per_chunk: int = 250):
        # Slashes document payload overheads by extracting highly targeted sentence contexts.
        self.max_tokens_per_chunk = max_tokens_per_chunk

    def compress_context(self, query: str, reranked_documents: list[dict]) -> list[dict]:
        # Filters out non-essential filler text inside matching chunks, returning highly localized snippets.
        query_terms = set(re.findall(r'\w+', query.lower()))
        compressed_docs = []

        for doc in reranked_documents:
            text = doc["text"]
            # Split paragraph into localized sentence strings safely
            sentences = re.split(r'(?<=[.!?])\s+', text)

            scored_sentences = []
            for sent in sentences:
                sent_lower = sent.lower()
                # Compute simple lexical intersection proxy weight mapping
                matches = sum(1 for term in query_terms if term in sent_lower)
                # Financial anchor bias (boost sentences that carry numerical markers)
                if any(char.isdigit() for char in sent):
                    matches += 1
                scored_sentences.append((sent, matches))

            # Sort sentences by keyword/numerical alignment density
            scored_sentences.sort(key=lambda x: x[1], reverse=True)

            # Pack highly aligned sentences back into a continuous block until our budget is exhausted
            selected_sentences = []
            current_word_count = 0

            # Always ensure the structural context metadata template headers are preserved
            # (Matches headers appended via TableChunker)
            header_lines = [line for line in text.split('\n') if
                            "Company / Ticker:" in line or "Fiscal Reporting Year:" in line]
            if header_lines:
                selected_sentences.append(header_lines[0])

            for sent, score in scored_sentences:
                sent_words = len(sent.split())
                if current_word_count + sent_words > self.max_tokens_per_chunk:
                    break
                if score > 0 or len(selected_sentences) < 3:  # Keep initial sentences if no keyword matches hit
                    selected_sentences.append(sent)
                    current_word_count += sent_words

            compressed_text = " ".join(selected_sentences)

            compressed_doc = doc.copy()
            compressed_doc["text"] = compressed_text
            compressed_doc["metadata"]["is_compressed"] = True
            compressed_docs.append(compressed_doc)

        return compressed_docs



