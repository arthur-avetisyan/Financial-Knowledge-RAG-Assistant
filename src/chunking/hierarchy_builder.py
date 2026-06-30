
import logging

logger = logging.getLogger(__name__)

class HierarchyBuilder:
    def __init__(self):
        pass

    def construct_relationships(self, text_chunks: list[dict], table_chunks: list[dict]) -> list[dict]:
        # Map out table anchor lookups
        table_map = {tc["metadata"].get("table_anchor_id"): tc["chunk_id"] for tc in table_chunks if
                     "table_anchor_id" in tc["metadata"]}

        all_final_chunks = []

        # Process and link text chunks
        for t_chunk in text_chunks:
            chunk_text = t_chunk.get("text", "")
            found_children = []

            # Discover if this text chunk mentions any table anchor tags
            for anchor_id, t_chunk_id in table_map.items():
                if anchor_id in chunk_text or f"Reference Link: {anchor_id}" in chunk_text:
                    found_children.append(t_chunk_id)

            if found_children:
                t_chunk["metadata"]["child_table_chunks"] = found_children

            t_chunk["metadata"]["hierarchy_level"] = "parent_narrative"
            all_final_chunks.append(t_chunk)

        # Process and link table chunks back to their parents
        for table_chunk in table_chunks:
            anchor_id = table_chunk["metadata"].get("table_anchor_id")
            parent_ids = []

            for t_chunk in text_chunks:
                if anchor_id in t_chunk.get("text", ""):
                    parent_ids.append(t_chunk["chunk_id"])

            if parent_ids:
                table_chunk["metadata"]["parent_narrative_chunks"] = parent_ids

            table_chunk["metadata"]["hierarchy_level"] = "child_data_leaf"
            all_final_chunks.append(table_chunk)

        return all_final_chunks



