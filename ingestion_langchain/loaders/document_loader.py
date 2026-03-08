import logging
import concurrent.futures
import multiprocessing
from pathlib import Path
from typing import List, Optional, Tuple

from tqdm import tqdm
from langchain_core.documents import Document

logger = logging.getLogger(__name__)

# Keep mappings unchanged
REGION_MAPPING = {
    "Comunidad de Madrid": "Madrid",
    "Comunidad Foral de Navarra": "Navarra",
    "Comunidad Valenciana": "Valencia",
    "Principado de Asturias": "Asturias",
    "Islas Baleares": "Baleares",
    "Castilla y León": "Castilla y León",
    "Castilla-La Mancha": "Castilla-La Mancha",
    "País Vasco": "País Vasco",
}

CATEGORY_MAPPING = {
    "General": "Administrativo General",
    "Educacion": "Educación",
    "Salud": "Salud",
}

def _get_loaders():
    """Lazy load document loaders inside the process for efficiency."""
    try:
        # PyMuPDFLoader (fitz) is significantly faster than the standard PyPDF loader
        from langchain_community.document_loaders import PyMuPDFLoader, TextLoader
        return PyMuPDFLoader, TextLoader
    except ImportError:
        raise ImportError(
            "Missing dependencies. Install: pip install langchain-community pymupdf"
        )

def _normalize_region(folder_name: str) -> str:
    """Normalize folder names to standard region names."""
    if folder_name.lower() in ("educacion_general", "sanidad_general", "general", "estado"):
        return "Estado"
    return REGION_MAPPING.get(folder_name, folder_name)

def _process_single_file(args: Tuple[Path, str, str]) -> Optional[Document]:
    """
    Process a single file.
    Note: 'args' is a tuple because ProcessPoolExecutor works better with single arguments.
    """
    file_path, category_name, region_name = args
    PyMuPDFLoaderCls, TextLoaderCls = _get_loaders()
    path_str = str(file_path.resolve())
    
    try:
        if file_path.suffix.lower() == ".pdf":
            loader = PyMuPDFLoaderCls(path_str)
            raw_docs = loader.load()
        else:
            loader = TextLoaderCls(path_str, encoding="utf-8")
            raw_docs = loader.load()

        if not raw_docs:
            return None

        # Clean and assemble the text
        full_text = "\n\n".join(
            doc.page_content.strip() for doc in raw_docs if doc.page_content.strip()
        )
        
        metadata = {
            "source": file_path.name,
            "file_path": path_str,
            "region": region_name,
            "category": category_name,
            "total_pages": len(raw_docs) if file_path.suffix.lower() == ".pdf" else 1
        }
        
        # Transfer metadata from the original (if present)
        if raw_docs and raw_docs[0].metadata:
            for key in ['author', 'subject', 'creationdate']:
                if key in raw_docs[0].metadata:
                    metadata[key] = raw_docs[0].metadata[key]

        return Document(page_content=full_text, metadata=metadata)

    except Exception as e:
        logger.error(f"Error processing {file_path.name}: {e}")
        return None

def load_documents_from_path(
    datos_path: Path,
    supported_extensions: List[str] = [".pdf", ".txt"]
) -> List[Document]:
    """
    Optimized Multi-process document loader for Apple Silicon (M4).
    """
    datos_path = Path(datos_path)
    if not datos_path.exists():
        logger.error(f"Data path not found: {datos_path}")
        return []

    # 1. Collect the task list
    tasks = []
    for category_folder in sorted(datos_path.iterdir()):
        if not category_folder.is_dir(): continue
        base_cat_name = CATEGORY_MAPPING.get(category_folder.name, category_folder.name)

        # Process files directly inside the category folder (e.g. data/Educacion/file.pdf)
        for file_path in category_folder.iterdir():
            if file_path.is_file() and file_path.suffix.lower() in supported_extensions:
                tasks.append((file_path, base_cat_name, "Estado"))

        for subfolder in sorted(category_folder.iterdir()):
            if not subfolder.is_dir(): continue
            
            # Special case for Educacion subcategories
            if category_folder.name.lower() == "educacion" and subfolder.name.lower() in ["universitaria", "no_universitaria"]:
                subcat_name = "Educación Universitaria" if subfolder.name.lower() == "universitaria" else "Educación Escolar"
                
                # Navigate nested regions
                for region_folder in sorted(subfolder.iterdir()):
                    if not region_folder.is_dir(): continue
                    reg_name = _normalize_region(region_folder.name)
                    
                    for file_path in region_folder.iterdir():
                        if file_path.is_file() and file_path.suffix.lower() in supported_extensions:
                            tasks.append((file_path, subcat_name, reg_name))
                            
                # Process files directly in the subcategory folder
                for file_path in subfolder.iterdir():
                    if file_path.is_file() and file_path.suffix.lower() in supported_extensions:
                        tasks.append((file_path, subcat_name, "Estado"))
            else:
                # Normal region folders
                reg_name = _normalize_region(subfolder.name)
                for file_path in subfolder.iterdir():
                    if file_path.is_file() and file_path.suffix.lower() in supported_extensions:
                        tasks.append((file_path, base_cat_name, reg_name))

    if not tasks:
        logger.warning("No files found to process.")
        return []

    # 2. Parallel processing (processes bypass the GIL)
    documents = []
    num_cores = multiprocessing.cpu_count()
    logger.info(f"Processing {len(tasks)} files using {num_cores} cores...")

    with concurrent.futures.ProcessPoolExecutor(max_workers=num_cores) as executor:
        futures = [executor.submit(_process_single_file, t) for t in tasks]
        for future in tqdm(concurrent.futures.as_completed(futures), total=len(tasks), desc="Loading"):
            doc = future.result()
            if doc:
                documents.append(doc)

    logger.info(f"Successfully loaded {len(documents)} documents.")
    return documents