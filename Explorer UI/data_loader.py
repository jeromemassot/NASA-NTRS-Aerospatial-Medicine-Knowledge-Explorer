"""Load and prepare NASA NTRS documents, features, and external links for the Explorer UI."""
import csv
import json
import logging
import os
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from ntrs import (
    DOCUMENTS_PATH,
    EXT_PDF_URLS_PATH,
    PDF_DIR,
    PDF_URLS_PATH,
    classify_external_role,
    clean_pdf_url,
    clean_related,
)

logger = logging.getLogger(__name__)

# NTRS metadata fields, shown in the detail panel and written by 'Export CSV'.
FIELDS = ['Document ID', 'Document Type', 'Title', 'Author Names', 'Abstract', 'Publications', 'Meetings',
          'Distribution Limits', 'Funding Numbers', 'Identifiers', 'Subject Categories', 'Related Documents',
          'Record URL']

# Embedding vectors are ~95% of documents.jsonl and are not displayed: cut them before parsing.
EMBEDDING_RE = re.compile(r'("(?:embedding|abstract_embeddings)": )\[[^\]]*\]')


def parse_json(value: str | None, default: Any) -> Any:
    if not value:
        return default
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return default


def classify_external(external: dict[str, str], records: list[dict[str, Any]]) -> dict[str, str]:
    """Return {doc_id: 'event'} for related documents (not in the collection) that are events."""
    referrers: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        for rid in r['related']:
            if rid in external:
                referrers.setdefault(rid, []).append(r)
    kinds = {}
    for rid, refs in referrers.items():
        all_small = all(len(r['related']) <= 2 for r in refs)
        if classify_external_role(len(refs), all_small, external[rid]) == 'event':
            kinds[rid] = 'event'
    return kinds


def _iter_document_lines(
    lines: Iterator[str],
    source_name: str,
) -> Iterator[dict[str, Any]]:
    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            # parse_constant: missing abstracts are NaN, which browsers reject in JSON.
            yield json.loads(EMBEDDING_RE.sub(r'\1null', line), parse_constant=lambda _: None)
        except ValueError as e:
            logger.warning('%s line %d skipped (%s).', source_name, n, e)


def read_documents(documents_path: Path = DOCUMENTS_PATH) -> Iterator[dict[str, Any]]:
    """Yield the documents of documents.jsonl (from DOCUMENTS_GCS_URI or local disk), without embeddings."""
    gcs_uri = os.environ.get('DOCUMENTS_GCS_URI', '').strip()
    if gcs_uri and documents_path == DOCUMENTS_PATH:
        if not gcs_uri.startswith('gs://') or '/' not in gcs_uri[5:]:
            raise ValueError(f'Invalid GCS URI: {gcs_uri}')
        bucket_name, blob_name = gcs_uri[5:].split('/', 1)
        from google.cloud import storage
        blob = storage.Client().bucket(bucket_name).blob(blob_name)
        with blob.open('rt', encoding='utf-8') as f:
            yield from _iter_document_lines(f, gcs_uri)
        return
    with documents_path.open(encoding='utf-8') as f:
        yield from _iter_document_lines(f, documents_path.name)


def extract_features(doc: dict[str, Any]) -> dict[str, Any]:
    """Return the generated features of a document: keywords, atomic facts and Q&As."""
    def dicts(value: Any) -> list[dict[str, Any]]:
        return [v for v in value or [] if isinstance(v, dict)]

    return {
        'keywords': doc.get('Keywords') or [],
        'facts': [{'text': a.get('atomic_fact') or '', 'topics': a.get('topics') or '',
                   'elements': a.get('key_elements') or []} for a in dicts(doc.get('atomic_facts'))],
        'qas': [{'q': q.get('question') or '', 'a': q.get('answer') or ''} for q in dicts(doc.get('qas'))],
    }


def load_documents(
    documents_path: Path = DOCUMENTS_PATH,
    pdf_urls_path: Path = PDF_URLS_PATH,
    pdf_dir: Path = PDF_DIR,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Return (records, {doc_id: features}) from documents.jsonl."""
    pdf_urls = {}
    if pdf_urls_path.exists():
        with pdf_urls_path.open(encoding='utf-8', newline='') as f:
            for row in csv.DictReader(f):
                pdf_urls[row['record_url']] = row.get('pdf_url')
    local_pdfs = {p.stem for p in pdf_dir.glob('*.pdf')} if pdf_dir.exists() else set()

    records, features = [], {}
    for doc in read_documents(documents_path):
        row = {k: '' if doc.get(k) is None else str(doc[k]) for k in FIELDS}
        pubs = parse_json(row['Publications'], [])
        meets = parse_json(row['Meetings'], [])
        pubs = pubs if isinstance(pubs, list) else []
        meets = meets if isinstance(meets, list) else []
        date = (
            next((p.get('publicationDate') for p in pubs if isinstance(p, dict) and p.get('publicationDate')), None)
            or next((m.get('startDate') for m in meets if isinstance(m, dict) and m.get('startDate')), None)
            or ''
        )
        year = int(date[:4]) if re.match(r'\d{4}', date) else None
        authors = parse_json(row['Author Names'], [])
        subjects = parse_json(row['Subject Categories'], [])
        doc_id = row['Document ID']
        record_url = row['Record URL']
        related = clean_related(row['Related Documents'], doc_id)
        records.append({
            'id': doc_id,
            'type': row['Document Type'],
            'title': row['Title'],
            'authors': authors if isinstance(authors, list) else [str(authors)],
            'abstract': row['Abstract'],
            'year': year,
            'date': date[:10],
            'publication': next(
                (p.get('publicationName') for p in pubs if isinstance(p, dict) and p.get('publicationName')), ''
            ),
            'meeting': next((m.get('name') for m in meets if isinstance(m, dict) and m.get('name')), ''),
            'subjects': subjects if isinstance(subjects, list) else [str(subjects)],
            'recordUrl': record_url,
            'pdfUrl': clean_pdf_url(doc.get('PDF URL') or pdf_urls.get(record_url)),
            'localPdf': doc_id in local_pdfs,
            'related': list(related),
            '_related_titles': related,
            'raw': row,
        })
        features[doc_id] = extract_features(doc)
    return records, features


def load_data(
    documents_path: Path = DOCUMENTS_PATH,
    pdf_urls_path: Path = PDF_URLS_PATH,
    ext_pdf_urls_path: Path = EXT_PDF_URLS_PATH,
    pdf_dir: Path = PDF_DIR,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Return (data for the page, full features by document for /features/).

    In the page data, 'features' only holds keywords and counts, and 'external' holds
    related documents that are referenced but not in the collection.
    """
    records, features = load_documents(documents_path, pdf_urls_path, pdf_dir)
    ids = {r['id'] for r in records}
    external: dict[str, str] = {}
    for r in records:
        for rid, title in r.pop('_related_titles').items():
            if rid not in ids and (rid not in external or not external[rid]):
                external[rid] = title
    ext_urls = {}
    if ext_pdf_urls_path.exists():
        with ext_pdf_urls_path.open(encoding='utf-8', newline='') as f:
            for row in csv.DictReader(f):
                url = clean_pdf_url(row.get('pdf_url'))
                if url:
                    ext_urls[row['record_url'].rsplit('/', 1)[-1]] = url
    local_pdfs = {p.stem for p in pdf_dir.glob('*.pdf')} if pdf_dir.exists() else set()
    external_pdf = {rid: {'local': rid in local_pdfs, 'url': ext_urls.get(rid, '')}
                    for rid in external if rid in local_pdfs or rid in ext_urls}
    summary = {i: {'keywords': f['keywords'], 'facts': len(f['facts']), 'qas': len(f['qas'])}
               for i, f in features.items()}
    return {'records': records, 'external': external,
            'externalKind': classify_external(external, records),
            'externalPdf': external_pdf,
            'features': summary}, features
