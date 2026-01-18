"""
Image RAG example using CLIP embeddings.
Supports searching images using text queries.
"""

import sys
import os
from pathlib import Path
from typing import Any

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from base_rag_example import BaseRAGExample
from leann.api import LeannBuilder
from leann.registry import register_project_directory

class ImageRAG(BaseRAGExample):
    """RAG example for image search using CLIP."""

    def __init__(self):
        super().__init__(
            name="Image",
            description="Index and search images with text queries using CLIP",
            default_index_name="test_image_files",
        )
        # Default to CLIP model
        self.embedding_model_default = "clip-ViT-B-32"

    def _add_specific_arguments(self, parser):
        """Add image-specific arguments."""
        img_group = parser.add_argument_group("Image Parameters")
        img_group.add_argument(
            "--data-dir",
            type=str,
            default="data/images",
            help="Directory containing images to index",
        )
        img_group.add_argument(
            "--image-extensions",
            nargs="+",
            default=[".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"],
            help="Image file extensions to process",
        )

    async def load_data(self, args) -> list[dict[str, Any]]:
        """Load image paths."""
        print(f"Scanning for images in: {args.data_dir}")
        data_path = Path(args.data_dir)
        if not data_path.exists():
            print(f"Warning: Data directory {args.data_dir} not found.")
            return []

        image_files = []
        extensions = [ext.lower() for ext in args.image_extensions]

        for root, _, files in os.walk(data_path):
            for file in files:
                if any(file.lower().endswith(ext) for ext in extensions):
                    full_path = str(Path(root) / file)
                    image_files.append({
                        "text": full_path, # We store path in text field for compatibility but add_image handles it
                        "image_path": full_path,
                        "metadata": {"filename": file, "path": full_path}
                    })

        print(f"Found {len(image_files)} images")

        # Apply max_items limit if specified
        if args.max_items > 0 and len(image_files) > args.max_items:
            print(f"Limiting to {args.max_items} images (from {len(image_files)})")
            image_files = image_files[: args.max_items]

        return image_files

    async def build_index(self, args, items: list[dict[str, Any]]) -> str:
        """Build LEANN index from image items."""
        index_path = str(Path(args.index_dir) / f"{self.default_index_name}.leann")

        print(f"\n[Building Image Index] Creating {self.name} index...")
        print(f"Total images: {len(items)}")

        # Use clip mode if model name contains clip (heuristic)
        embedding_mode = args.embedding_mode
        if "clip" in args.embedding_model.lower() and embedding_mode == "sentence-transformers":
             embedding_mode = "clip"
             print(f"Auto-switching embedding mode to '{embedding_mode}' for CLIP model")

        builder = LeannBuilder(
            backend_name=args.backend_name,
            embedding_model=args.embedding_model,
            embedding_mode=embedding_mode,
            embedding_options=None,
            graph_degree=args.graph_degree,
            complexity=args.build_complexity,
            is_compact=not args.no_compact,
            is_recompute=not args.no_recompute,
            num_threads=1,
        )

        # Add images
        for item in items:
            image_path = item.get("image_path") or item.get("text")
            metadata = item.get("metadata")
            builder.add_image(image_path, metadata)

        print("Building index structure...")
        builder.build_index(index_path)
        print(f"Index saved to: {index_path}")

        register_project_directory(Path.cwd())

        return index_path

if __name__ == "__main__":
    import asyncio

    print("\n🖼️ Image RAG Example")
    print("=" * 50)
    print("\nIndex images and search them with text queries!")
    print("\nExample queries you can try:")
    print("- 'A picture of a dog'")
    print("- 'Sunset over the mountains'")
    print("- 'Screenshot of code'")

    rag = ImageRAG()
    asyncio.run(rag.run())
