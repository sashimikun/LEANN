import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set
from collections import defaultdict

class ObsidianReader:
    def __init__(self, input_dir: str):
        self.input_dir = Path(input_dir)
        if not self.input_dir.exists():
            raise ValueError(f"Directory not found: {input_dir}")

        self.file_map: Dict[str, Path] = {} # filename (without ext) -> full path
        self.documents: List[Dict[str, Any]] = []
        self.forward_links: Dict[str, Set[str]] = defaultdict(set) # source -> targets
        self.backlinks: Dict[str, Set[str]] = defaultdict(set) # target -> sources

    def _index_files(self):
        """Walk directory and build file map."""
        for root, _, files in os.walk(self.input_dir):
            for file in files:
                if file.endswith(".md"):
                    path = Path(root) / file
                    # Obsidian uses filename as ID mostly.
                    # Handle duplicate filenames? Obsidian warns about them.
                    # We will just use the last one found or maybe relative path?
                    # Standard Obsidian linking uses shortest unique path.
                    # For simplicity, we assume unique filenames for now or just map filename to path.
                    name = file[:-3] # remove .md
                    self.file_map[name] = path

    def _parse_links(self, text: str) -> List[str]:
        """Parse wikilinks [[link]] from text."""
        # Regex for [[link]] or [[link|alias]]
        # We capture the link part.
        link_pattern = re.compile(r"\[\[([^|\]]+)(?:\|[^\]]+)?\]\]")
        matches = link_pattern.findall(text)
        links = []
        for match in matches:
            # Handle headers/blocks: [[Note#Header]]
            link = match.split('#')[0].strip()
            if link:
                links.append(link)
        return links

    def read_vault(self) -> List[Dict[str, Any]]:
        self._index_files()

        raw_docs = []

        # First pass: read files and parse forward links
        for name, path in self.file_map.items():
            try:
                with open(path, "r", encoding="utf-8") as f:
                    text = f.read()

                links = self._parse_links(text)

                # Resolve links to actual filenames/IDs
                # In Obsidian [[Note A]] links to Note A.md
                resolved_links = []
                for link in links:
                    if link in self.file_map:
                        resolved_links.append(link)
                        self.forward_links[name].add(link)
                        self.backlinks[link].add(name)
                    else:
                        # Link to non-existent note or attachment
                        pass

                # Get stats
                stat = path.stat()

                raw_docs.append({
                    "id": name,
                    "text": text,
                    "metadata": {
                        "file_name": name,
                        "file_path": str(path.relative_to(self.input_dir)),
                        "creation_date": stat.st_ctime,
                        "last_modified_date": stat.st_mtime,
                        "wikilinks": resolved_links,
                        # backlinks will be populated after processing all files
                    }
                })

            except Exception as e:
                print(f"Error reading {path}: {e}")

        # Second pass: populate backlinks
        final_docs = []
        for doc in raw_docs:
            name = doc["id"]
            doc["metadata"]["backlinks"] = list(self.backlinks[name])
            final_docs.append(doc)

        self.documents = final_docs
        return final_docs

def read_obsidian_vault(input_dir: str) -> List[Dict[str, Any]]:
    reader = ObsidianReader(input_dir)
    return reader.read_vault()
