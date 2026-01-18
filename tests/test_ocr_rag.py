import sys
import os
import unittest
from unittest.mock import MagicMock, patch

# Add repo root to path
sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), 'apps'))

class TestOcrRAG(unittest.TestCase):
    def setUp(self):
        # Patch sys.modules to mock dependencies that might be missing
        self.modules_patcher = patch.dict(sys.modules, {
            'dotenv': MagicMock(),
            'leann': MagicMock(),
            'leann.api': MagicMock(),
            'leann.registry': MagicMock(),
            'chunking': MagicMock(),
            'tqdm': MagicMock(),
        })
        self.modules_patcher.start()

        # Clean imports to ensure mocks are used
        for module in ['apps.ocr_rag', 'apps.base_rag_example']:
            if module in sys.modules:
                del sys.modules[module]

    def tearDown(self):
        self.modules_patcher.stop()

    def test_load_data(self):
        # Deferred imports to ensure mocks are active
        from apps.ocr_rag import OcrRAG
        from apps.ocr_data.ocr_engine import BaseOCRProcessor

        # Define MockProcessor here
        class MockProcessor(BaseOCRProcessor):
            def process_pdf(self, pdf_path):
                return "This is some extracted text from the PDF.\nWith multiple lines."

        # We need to patch get_ocr_processor and create_text_chunks inside apps.ocr_rag
        with patch('apps.ocr_rag.get_ocr_processor') as mock_get_processor, \
             patch('apps.ocr_rag.create_text_chunks') as mock_create_chunks:

            mock_get_processor.return_value = MockProcessor()

            # Mock create_text_chunks to return a list of dicts
            mock_create_chunks.return_value = [
                {"text": "chunk1", "metadata": {"source": "test.pdf"}},
                {"text": "chunk2", "metadata": {"source": "test.pdf"}}
            ]

            rag = OcrRAG()
            args = MagicMock()
            args.data_dir = "data"
            args.ocr_backend = "vlm"
            args.ocr_api_key = None
            args.ocr_api_base = None
            args.ocr_model = None
            args.chunk_size = 100
            args.chunk_overlap = 20
            args.max_items = -1

            import asyncio
            import tempfile
            import shutil

            # Use temporary directory
            with tempfile.TemporaryDirectory() as temp_dir:
                args.data_dir = temp_dir

                # Create a dummy pdf
                with open(os.path.join(temp_dir, "test.pdf"), "w") as f:
                    f.write("dummy pdf content")

                texts = asyncio.run(rag.load_data(args))

                # Verify that we got chunks back
                self.assertEqual(len(texts), 2)
                # print(f"Extracted {len(texts)} chunks")
                self.assertEqual(texts[0]['text'], "chunk1")

if __name__ == '__main__':
    unittest.main()
