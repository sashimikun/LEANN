"""
OCR Engine module for LEANN.
Supports multiple OCR backends including MinerU and VLM (Vision-Language Model) based extraction.
"""

import base64
import io
import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, List, Optional

from tqdm import tqdm

# Optional dependencies
try:
    from pdf2image import convert_from_path
except ImportError:
    convert_from_path = None

try:
    import openai
except ImportError:
    openai = None


class BaseOCRProcessor(ABC):
    """Base class for OCR processors."""

    @abstractmethod
    def process_pdf(self, pdf_path: str) -> str:
        """Process a PDF file and return extracted text."""
        pass


class VLMProcessor(BaseOCRProcessor):
    """
    OCR processor using Vision-Language Models (e.g., GPT-4o, DeepSeek-VL).
    Converts PDF to images and uses VLM to transcribe.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: str = "gpt-4o",
        prompt: str = "Transcribe the text in this image strictly. Output in Markdown format. If there are tables, represent them as Markdown tables. Do not add any conversational filler.",
    ):
        if convert_from_path is None:
            raise ImportError(
                "pdf2image is required for VLMProcessor. Install it with `pip install pdf2image` and ensure poppler is installed."
            )
        if openai is None:
            raise ImportError("openai is required for VLMProcessor. Install it with `pip install openai`.")

        self.client = openai.Client(api_key=api_key, base_url=base_url)
        self.model = model
        self.prompt = prompt

    def _encode_image(self, image):
        buffered = io.BytesIO()
        image.save(buffered, format="JPEG")
        return base64.b64encode(buffered.getvalue()).decode("utf-8")

    def process_pdf(self, pdf_path: str) -> str:
        print(f"Converting PDF to images: {pdf_path}")
        try:
            images = convert_from_path(pdf_path)
        except Exception as e:
            print(f"Error converting PDF {pdf_path}: {e}")
            return ""

        full_text = []
        print(f"Processing {len(images)} pages with {self.model}...")

        for i, img in enumerate(tqdm(images, desc="OCR Pages")):
            base64_image = self._encode_image(img)

            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": self.prompt},
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:image/jpeg;base64,{base64_image}"
                                    },
                                },
                            ],
                        }
                    ],
                    max_tokens=4096,
                )
                content = response.choices[0].message.content
                full_text.append(f"--- Page {i+1} ---\n{content}")
            except Exception as e:
                print(f"Error processing page {i+1}: {e}")
                full_text.append(f"--- Page {i+1} ---\n[Error processing page]")

        return "\n\n".join(full_text)


class MinerUProcessor(BaseOCRProcessor):
    """
    OCR processor using MinerU (magic-pdf).
    """

    def __init__(self):
        # We check for imports here to avoid hard dependency at module level
        try:
            # Try importing magic_pdf (MinerU)
            # Note: The API for magic-pdf/mineru can vary by version.
            # This is a best-effort implementation based on common usage.
            import magic_pdf
            self.magic_pdf = magic_pdf
        except ImportError:
             raise ImportError(
                "MinerU (magic-pdf) is required for MinerUProcessor. "
                "Install it following instructions at https://github.com/myhloli/Magic-PDF"
            )

    def process_pdf(self, pdf_path: str) -> str:
        # Placeholder for MinerU integration.
        # Since MinerU setup is complex and involves model downloads,
        # we provide a wrapper that calls the CLI or uses the API if available.

        # NOTE: This is a simplified integration. Actual MinerU API usage requires initialization
        # of models and config.

        print(f"Processing with MinerU: {pdf_path}")

        try:
            # subprocess approach is often safer for complex tools like MinerU
            # if the python API is unstable or complex to configure dynamically.
            import subprocess
            import tempfile
            import shutil

            with tempfile.TemporaryDirectory() as temp_dir:
                # mineru command: mineru -p <pdf_path> -o <output_dir> -m auto
                # Check if 'mineru' or 'magic-pdf' command exists
                cmd = "mineru"
                if not shutil.which(cmd):
                    cmd = "magic-pdf"
                    if not shutil.which(cmd):
                        raise RuntimeError("Neither 'mineru' nor 'magic-pdf' command found in PATH.")

                output_dir = Path(temp_dir)
                subprocess.run(
                    [cmd, "-p", pdf_path, "-o", str(output_dir), "-m", "auto"],
                    check=True,
                    capture_output=True
                )

                # MinerU typically outputs a directory structure.
                # We need to find the .md file.
                # Structure: output_dir / <pdf_name> / auto / <pdf_name>.md

                pdf_name = Path(pdf_path).stem
                # Try to find any .md file recursively
                md_files = list(output_dir.rglob("*.md"))

                if not md_files:
                    print(f"Warning: No Markdown output found for {pdf_path}")
                    return ""

                # Prefer the one that matches the pdf name
                target_md = None
                for md in md_files:
                    if md.stem == pdf_name:
                        target_md = md
                        break

                if not target_md:
                    target_md = md_files[0]

                return target_md.read_text(encoding="utf-8")

        except Exception as e:
            print(f"Error running MinerU on {pdf_path}: {e}")
            return ""

def get_ocr_processor(
    backend: str,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    model: Optional[str] = None
) -> BaseOCRProcessor:
    """Factory function to get the appropriate OCR processor."""
    if backend == "vlm":
        return VLMProcessor(
            api_key=api_key,
            base_url=base_url,
            model=model or "gpt-4o"
        )
    elif backend == "mineru":
        return MinerUProcessor()
    else:
        raise ValueError(f"Unknown OCR backend: {backend}")
