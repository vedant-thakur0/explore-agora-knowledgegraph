"""Document ingestion pipeline.

Aligns the metadata CSV, segment CSV, and plaintext files into a unified document
registry, and parses plaintext into hierarchical sections. Logic preserved from the
monolith's ``FastDocumentLoader`` and ``SectionParser``.
"""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from typing import Dict, List

import pandas as pd

from .config import UltraConfig


class FastDocumentLoader:
    """Aligns metadata CSV, segment CSV, and plaintext files with schema redesign"""

    def __init__(self, config: UltraConfig):
        self.config = config
        self.metadata_df = None
        self.segments_df = None
        self.document_map = {}

    def _wide_application_columns(self) -> List[str]:
        """Column names for per-domain application flags (AGORA export format)."""
        return [c for c in self.segments_df.columns if c.startswith("Applications:")]

    def load_data(self):
        """Load all input data sources with schema redesign filtering"""
        print("Loading metadata CSV")
        self.metadata_df = pd.read_csv(self.config.metadata_csv)

        print("Loading segments CSV")
        self.segments_df = pd.read_csv(self.config.segment_csv)

        # Keep segments that have at least one application: either legacy text column or any Applications: flag True
        initial_count = len(self.segments_df)
        app_single = self.config.applications_col
        wide_apps = self._wide_application_columns()

        if app_single in self.segments_df.columns:
            mask = self.segments_df[app_single].notna() & (
                self.segments_df[app_single].astype(str).str.strip() != ""
            )
        elif wide_apps:
            mask = self.segments_df[wide_apps].any(axis=1)
        else:
            raise KeyError(
                f"segments CSV has neither '{app_single}' nor any 'Applications:' columns; "
                f"got columns: {list(self.segments_df.columns)[:20]}..."
            )

        self.segments_df = self.segments_df[mask]
        filtered_count = len(self.segments_df)
        print(f"Filtered segments: {initial_count} → {filtered_count} (removed {initial_count - filtered_count} without Application)")

        print(f"Loaded {len(self.metadata_df)} documents")
        print(f"Filtered segments: {filtered_count} (filtered)")

    def create_document_id(self, row) -> str:
        """Generate canonical document ID"""
        if pd.notna(row.get('AGORA ID')):
            agora_id = str(row['AGORA ID']).replace(' ', '_')
            return f"doc_{agora_id}"
        else:
            name = str(row.get('Official name', 'unknown'))
            hash_val = hashlib.md5(name.encode()).hexdigest()[:8]
            return f"doc_{hash_val}"

    def align_documents(self) -> Dict[str, Dict]:
        """Create unified document registry"""
        print("\nAligning documents across data sources...")

        documents = {}

        for idx, row in self.metadata_df.iterrows():
            doc_id = self.create_document_id(row)

            documents[doc_id] = {
                'id': doc_id,
                'agora_id': row.get('AGORA ID'),
                'official_name': row.get('Official name'),
                'casual_name': row.get('Casual name'),
                'jurisdiction': row.get('Jurisdiction'),
                'authority': row.get('Authority'),
                'status': row.get('Annotated?'),
                'applies_to_government': row.get('Primarily applies to the government'),
                'applies_to_private': row.get('Primarily applies to the private sector'),
                'short_summary': row.get('Short summary'),
                'long_summary': row.get('Long summary'),
                'tags': self._parse_tags(row),
                'metadata_row': idx,
                'segments': [],
                'plaintext_path': None
            }

        # Align segments
        print("Aligning segments...")
        for idx, seg_row in self.segments_df.iterrows():
            seg_doc_id = f"doc_{seg_row['Document ID']}"
            if seg_doc_id in documents:
                # Parse application tags
                application_tags = self._parse_application_tags(seg_row)
                # Parse risk factors from segment-level columns
                risk_factors = self._parse_segment_tags(seg_row, 'Risk factors:')
                # Parse strategies from segment-level columns
                strategies = self._parse_segment_tags(seg_row, 'Strategies:')

                documents[seg_doc_id]['segments'].append({
                    'position': seg_row['Segment position'],
                    'text': seg_row['Text'],
                    'tags': seg_row.get('Tags', ''),
                    'summary': seg_row.get('Summary', ''),
                    'non_operative': seg_row.get('Non-operative', False),
                    'not_ai_related': seg_row.get('Not AI-related', False),
                    'segment_id': f"{seg_doc_id}_seg_{seg_row['Segment position']}",
                    'application_tags': application_tags,
                    'risk_factors': risk_factors,
                    'strategies': strategies
                })

        # Align plaintext files
        if os.path.exists(self.config.plaintext_dir):
            print("Aligning plaintext files...")
            plaintext_files = list(Path(self.config.plaintext_dir).glob("*.txt"))

            for doc_id in documents:
                for file_path in plaintext_files:
                    if str(documents[doc_id]['agora_id']) in file_path.name:
                        documents[doc_id]['plaintext_path'] = str(file_path)
                        break

        print(f"✓ Aligned {len(documents)} documents")
        print(f"✓ Found plaintext for {sum(1 for d in documents.values() if d['plaintext_path'])} documents")

        return documents

    def _parse_tags(self, row) -> Dict[str, List[str]]:
        """Parse tags from metadata columns"""
        tags = {
            'applications': [],
            'harms': [],
            'incentives': [],
            'risk_factors': [],
            'strategies': []
        }

        for col in row.index:
            if col.startswith('Applications:') and row[col]:
                tags['applications'].append(col.replace('Applications:', '').strip())
            elif col.startswith('Harms:') and row[col]:
                tags['harms'].append(col.replace('Harms:', '').strip())
            elif col.startswith('Incentives:') and row[col]:
                tags['incentives'].append(col.replace('Incentives:', '').strip())
            elif col.startswith('Risk factors:') and row[col]:
                tags['risk_factors'].append(col.replace('Risk factors:', '').strip())
            elif col.startswith('Strategies:') and row[col]:
                tags['strategies'].append(col.replace('Strategies:', '').strip())

        return tags

    def _parse_application_tags(self, seg_row) -> List[str]:
        """Parse application tags from legacy text column and/or wide Applications: boolean columns."""
        tags: List[str] = []

        if self.config.applications_col in seg_row.index:
            app_value = seg_row.get(self.config.applications_col, "")
            if app_value is not None and not (isinstance(app_value, float) and pd.isna(app_value)):
                s = str(app_value).strip()
                if s:
                    for part in s.split("|"):
                        for tag in part.split(","):
                            tag = tag.strip()
                            if tag:
                                tags.append(tag)

        prefix = "Applications:"
        for col in seg_row.index:
            if not col.startswith(prefix):
                continue
            val = seg_row[col]
            if pd.isna(val) or val is False:
                continue
            if val is True or (isinstance(val, (int, float)) and val == 1):
                tags.append(col.replace(prefix, "", 1).strip())
            elif str(val).strip().lower() in ("true", "1", "yes"):
                tags.append(col.replace(prefix, "", 1).strip())

        return list(dict.fromkeys(tags))

    def _parse_segment_tags(self, seg_row, prefix: str) -> List[str]:
        """Parse segment-level risk/strategy tags from wide boolean columns (or legacy string cells)."""
        tags: List[str] = []
        for col in seg_row.index:
            if not col.startswith(prefix):
                continue
            val = seg_row[col]
            if pd.isna(val) or val is False:
                continue
            if val is True:
                tags.append(col.replace(prefix, "", 1).strip())
                continue
            if isinstance(val, (int, float)) and val == 1:
                tags.append(col.replace(prefix, "", 1).strip())
                continue
            s = str(val).strip()
            if not s or s.lower() in ("false", "0", "no"):
                continue
            if s.lower() in ("true", "1", "yes"):
                tags.append(col.replace(prefix, "", 1).strip())
            else:
                tags.append(s)
        return tags


class SectionParser:
    """Parse plaintext documents into hierarchical sections"""

    def __init__(self):
        self.patterns = {
            'section': re.compile(r'^(SEC\.|SECTION|Article|§)\s*(\d+[A-Z]?\.?\d*)', re.IGNORECASE),
            'subsection': re.compile(r'^\(([a-z]|\d+)\)\s*', re.IGNORECASE),
            'paragraph': re.compile(r'^\((\d+)\)\s*'),
        }

    def parse_document(self, text: str, doc_id: str) -> List[Dict]:
        """Parse document into hierarchical sections"""
        lines = text.split('\n')
        sections = []
        current_section = None
        current_subsection = None
        char_offset = 0

        for line_num, line in enumerate(lines):
            line_stripped = line.strip()

            if not line_stripped:
                char_offset += len(line) + 1
                continue

            # Check for section - working (check for more questions)
            section_match = self.patterns['section'].match(line_stripped)
            if section_match:
                if current_section:
                    sections.append(current_section)

                section_num = section_match.group(2)
                current_section = {
                    'id': f"{doc_id}_sec_{section_num}",
                    'type': 'section',
                    'number': section_num,
                    'title': line_stripped,
                    'text': '',
                    'start_offset': char_offset,
                    'subsections': [],
                    'line_start': line_num
                }
                current_subsection = None

            # Check for subsection
            elif current_section and self.patterns['subsection'].match(line_stripped):
                subsec_match = self.patterns['subsection'].match(line_stripped)
                subsec_id = subsec_match.group(1)

                current_subsection = {
                    'id': f"{current_section['id']}_sub_{subsec_id}",
                    'type': 'subsection',
                    'identifier': subsec_id,
                    'text': line_stripped,
                    'start_offset': char_offset,
                    'line_start': line_num
                }
                current_section['subsections'].append(current_subsection)

            # Add text to current section/subsection
            else:
                if current_subsection:
                    current_subsection['text'] += line_stripped + ' '
                elif current_section:
                    current_section['text'] += line_stripped + ' '

            char_offset += len(line) + 1

        if current_section:
            sections.append(current_section)

        return sections
