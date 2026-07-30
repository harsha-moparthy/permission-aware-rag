"""pare — permission-aware retrieval engine.

A RAG deployment where the access decision happens inside retrieval, before any
text reaches a generator, and where the delay between a permission or content
change and the index reflecting it is measured rather than hoped about.
"""

from __future__ import annotations

__version__ = "0.1.0"

DEFAULT_DB = "data/corpus.db"
DEFAULT_REPORT = "results/report.json"
