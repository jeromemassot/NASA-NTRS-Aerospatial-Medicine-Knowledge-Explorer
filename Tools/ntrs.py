"""Shared NASA NTRS paths, URL cleaners, and related-document helpers."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE_DIR = ROOT / 'Knowledge Base' / 'NASA'
CSV_DIR = BASE_DIR / 'csv'
PDF_DIR = BASE_DIR / 'pdf'
DOCUMENTS_PATH = BASE_DIR / 'json' / 'documents.jsonl'
INDEX_PATH = BASE_DIR / 'index' / 'abstracts.npz'
MAIN_CSV_PATH = CSV_DIR / 'space-medicine-ntrs-clean.csv'
PDF_URLS_PATH = CSV_DIR / 'space-medicine-ntrs-pdf-urls.csv'
EXT_CSV_PATH = CSV_DIR / 'external-documents.csv'
EXT_PDF_URLS_PATH = CSV_DIR / 'external-documents-pdf-urls.csv'
ERROR_LOG = BASE_DIR / 'parsing-errors.log'

EVENT_RE = re.compile(
    r'proceedings|conference|symposium|meeting|workshop|congress|colloquium|convention|seminar|forum'
    r'|abstract volume|abstracts of|annual .*(review|session)|science review|investigators', re.I)


def clean_pdf_url(url: str | None) -> str:
    """Return the URL, or '' if missing or broken (some NTRS links end in 'undefined')."""
    return url if url and not url.endswith('undefined') else ''


def clean_related(value: str | None, own_id: str) -> dict[str, str]:
    """Parse a 'Related Documents' JSON cell into {doc_id: title}.

    Drops empty objects, entries without a numeric id (e.g. a meeting object
    stored in this column), self-references and duplicates.
    """
    if not value:
        return {}
    try:
        items = json.loads(value)
    except (TypeError, ValueError):
        return {}
    out = {}
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict):
            continue
        rid = item.get('id')
        if isinstance(rid, bool):
            continue
        if isinstance(rid, int):
            rid = str(rid)
        elif isinstance(rid, str) and rid.strip().isdigit():
            rid = rid.strip()
        else:
            continue
        if rid != own_id and rid not in out:
            title = item.get('title')
            out[rid] = title.strip() if isinstance(title, str) else ''
    return out


def classify_external_role(ref_count: int, all_small_refs: bool, title: str = '') -> str:
    """Classify an external NTRS document as 'event', 'volume', or 'part of volume'.

    A parent volume ("container") is listed by several collection documents, or by
    documents that list only 1-2 related documents (a paper pointing to its volume).
    Otherwise it is a paper inside a volume that is in the collection.
    """
    container = ref_count >= 2 or all_small_refs
    if not container:
        return 'part of volume'
    return 'event' if EVENT_RE.search(title or '') else 'volume'
