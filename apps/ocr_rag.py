"""
OCR RAG example using the unified interface.
Supports PDF indexing using OCR tools like MinerU or Vision-Language Models (DeepSeek-VL, GPT-4o).
"""

import sys
from pathlib import Path
from typing import Any

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from base_rag_example import BaseRAGExample, resolve_openai_api_key, resolve_openai_base_url
from chunking import create_text_chunks
from ocr_data.ocr_engine import get_ocr_processor


class OcrRAG(BaseRAGExample):
    """RAG example for OCR processing (PDF -> Text via MinerU or VLM)."""

    def __init__(self):
        super().__init__(
            name="OCR Document",
            description="Process and query PDFs using OCR (MinerU or VLM) with LEANN",
            default_index_name="ocr_docs",
        )

    def _add_specific_arguments(self, parser):
        """Add OCR-specific arguments."""
        ocr_group = parser.add_argument_group("OCR Parameters")
        ocr_group.add_argument(
            "--data-dir",
            type=str,
            required=True,
            help="Directory containing PDF documents to index",
        )
        ocr_group.add_argument(
            "--ocr-backend",
            type=str,
            default="vlm",
            choices=["mineru", "vlm"],
            help="OCR backend to use: 'mineru' (requires MinerU/magic-pdf installed) or 'vlm' (Vision-Language Model)",
        )
        ocr_group.add_argument(
            "--ocr-model",
            type=str,
            default=None,
            help="Model name for VLM backend (default: gpt-4o, or deepseek-chat if using DeepSeek)",
        )
        ocr_group.add_argument(
            "--ocr-api-key",
            type=str,
            default=None,
            help="API key for VLM backend (optional, uses env vars by default)",
        )
        ocr_group.add_argument(
            "--ocr-api-base",
            type=str,
            default=None,
            help="Base URL for VLM backend (optional, uses env vars by default)",
        )

        # Chunking params
        ocr_group.add_argument(
            "--chunk-size", type=int, default=1000, help="Text chunk size (default: 1000)"
        )
        ocr_group.add_argument(
            "--chunk-overlap", type=int, default=200, help="Text chunk overlap (default: 200)"
        )

    async def load_data(self, args) -> list[dict[str, Any]]:
        """Load PDFs, run OCR, and convert to text chunks."""
        data_dir = Path(args.data_dir)
        if not data_dir.exists():
            raise ValueError(f"Data directory not found: {args.data_dir}")

        pdfs = list(data_dir.glob("*.pdf"))
        if not pdfs:
            print(f"No PDF files found in {args.data_dir}")
            return []

        print(f"Found {len(pdfs)} PDFs in {args.data_dir}")

        # Initialize OCR Processor
        try:
            processor = get_ocr_processor(
                backend=args.ocr_backend,
                api_key=resolve_openai_api_key(args.ocr_api_key),
                base_url=resolve_openai_base_url(args.ocr_api_base),
                model=args.ocr_model
            )
        except ImportError as e:
            print(f"\n❌ Setup Error: {e}")
            print("Please install the required dependencies for your chosen backend.\n")
            return []

        all_texts = []

        for pdf_path in pdfs:
            print(f"\nProcessing {pdf_path.name}...")
            try:
                text = processor.process_pdf(str(pdf_path))
                if text:
                    # Create a mock document object similar to what create_text_chunks expects
                    # or just handle raw text splitting here.
                    # Since create_text_chunks expects LlamaIndex Document objects or similar,
                    # we can create a simple object.

                    # But create_text_chunks also supports list of dicts or just text if we adapt it?
                    # Looking at chunking/__init__.py, it seems to take `documents`.
                    # Let's create a simple object.

                    class SimpleDocument:
                        def __init__(self, text, metadata):
                            self.text = text
                            self.metadata = metadata

                    doc = SimpleDocument(
                        text=text,
                        metadata={"source": str(pdf_path), "filename": pdf_path.name}
                    )

                    chunks = create_text_chunks(
                        [doc],
                        chunk_size=args.chunk_size,
                        chunk_overlap=args.chunk_overlap,
                    )
                    all_texts.extend(chunks)
                    print(f"Extracted {len(chunks)} chunks from {pdf_path.name}")
                else:
                    print(f"Warning: No text extracted from {pdf_path.name}")
            except Exception as e:
                print(f"Error processing {pdf_path.name}: {e}")

        # Apply max_items limit if specified
        if args.max_items > 0 and len(all_texts) > args.max_items:
            print(f"Limiting to {args.max_items} chunks (from {len(all_texts)})")
            all_texts = all_texts[: args.max_items]

        return all_texts


if __name__ == "__main__":
    import asyncio

    print("\n👁️ OCR RAG Example")
    print("=" * 50)
    print("Index PDFs using state-of-the-art OCR tools.")
    print("\nSupported Backends:")
    print("1. VLM (Vision-Language Model): Uses GPT-4o, DeepSeek-VL, etc. to transcribe pages.")
    print("   Requires: `pip install pdf2image openai` and Poppler.")
    print("2. MinerU (Magic-PDF): Uses MinerU for high-quality extraction.")
    print("   Requires: `pip install mineru` (or magic-pdf) and proper setup.")
    print("\nExample usage:")
    print("  python -m apps.ocr_rag --data-dir ./my_pdfs --ocr-backend vlm")
    print("  python -m apps.ocr_rag --data-dir ./my_pdfs --ocr-backend mineru\n")

    rag = OcrRAG()
    asyncio.run(rag.run())
