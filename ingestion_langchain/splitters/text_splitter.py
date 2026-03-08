"""
Text splitting stage: hierarchical chunking with child and parent levels.
Child chunks use child_chunk_size / child_chunk_overlap; parent chunks group
children with parent_chunk_size / parent_chunk_overlap. All params from config.
"""

import logging
from typing import Any, Tuple
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)

def create_splitters(chunking_config: dict[str, Any]) -> Tuple[RecursiveCharacterTextSplitter, RecursiveCharacterTextSplitter]:
    """ Create parent and child text splitters based on chunking configuration. """
    
    parent_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunking_config["parent_chunk_size"],
        chunk_overlap=chunking_config["parent_chunk_overlap"],
        separators=chunking_config["separators"]
    )
    
    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunking_config["child_chunk_size"],
        chunk_overlap=chunking_config["child_chunk_overlap"],
        separators=chunking_config["separators"]
    )
    
    return parent_splitter, child_splitter