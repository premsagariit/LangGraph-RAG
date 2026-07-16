import glob
import os
from pathlib import Path

from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

import config


class HierarchicalChunker:
    """Splits a markdown document on H1/H2/H3 headers, then further splits each
    section into paragraph-sized chunks. Every chunk keeps its header path
    (h1/h2/h3) plus the source filename as metadata — that header path is what
    gives the LLM citation-worthy structure without a separate parent-document
    store.
    """

    def __init__(self):
        if not 0 <= config.CHUNK_OVERLAP < config.CHUNK_SIZE:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE.")

        self.__header_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=config.HEADERS_TO_SPLIT_ON,
            strip_headers=False,
        )
        self.__paragraph_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP,
        )

    def create_chunks_single(self, md_path, source_name=None):
        doc_path = Path(md_path)
        source_name = source_name or f"{doc_path.stem}.pdf"

        with open(doc_path, "r", encoding="utf-8") as f:
            header_sections = self.__header_splitter.split_text(f.read())

        chunks = []
        for section in header_sections:
            for i, chunk in enumerate(self.__paragraph_splitter.split_documents([section])):
                chunk.metadata.update({
                    "source": source_name,
                    "h1": section.metadata.get("H1", ""),
                    "h2": section.metadata.get("H2", ""),
                    "h3": section.metadata.get("H3", ""),
                })
                chunks.append(chunk)

        return chunks

    def create_chunks(self, path_dir=config.MARKDOWN_DIR):
        all_chunks = []
        for doc_path_str in sorted(glob.glob(os.path.join(path_dir, "*.md"))):
            all_chunks.extend(self.create_chunks_single(Path(doc_path_str)))
        return all_chunks
