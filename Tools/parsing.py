"""Read the NTRS CSV export, fetch each citation page (last column, Record URL),
extract the PDF link from <meta name="citation_pdf_url">, and download the PDF
as <Document ID>.pdf (first column).

With --external, does the same for external-documents.csv (related documents
that are not in the main CSV, see Tools/external_documents.py); their PDF links
are kept in external-documents-pdf-urls.csv.

Usage:
    uv run Tools/parsing.py
    uv run Tools/parsing.py --external
"""
import argparse
import csv
import logging
import re
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from html.parser import HTMLParser
from pathlib import Path

from tqdm import tqdm

from ntrs import ERROR_LOG, EXT_CSV_PATH, PDF_DIR, clean_pdf_url
from ntrs import EXT_PDF_URLS_PATH as EXT_OUT_CSV
from ntrs import MAIN_CSV_PATH as CSV_PATH
from ntrs import PDF_URLS_PATH as OUT_CSV

HEADERS = {'User-Agent': 'Mozilla/5.0 (ntrs-pdf-parser)'}
DELAY = 0.5  # seconds between requests, to be polite to the server
RETRIES = 3
BACKOFF = 1.0
RETRYABLE_HTTP_CODES = frozenset({429, 500, 502, 503, 504})
logger = logging.getLogger(__name__)


class PdfMetaParser(HTMLParser):
    """Captures the content of <meta name="citation_pdf_url" content="...">."""

    def __init__(self) -> None:
        super().__init__()
        self.pdf_url: str | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag != 'meta' or self.pdf_url:
            return
        attr_map = dict(attrs)
        if attr_map.get('name') == 'citation_pdf_url' and attr_map.get('content'):
            self.pdf_url = attr_map['content']


def fetch(url: str, timeout: int = 30, retries: int = RETRIES, backoff: float | None = None) -> bytes:
    """Fetch URL bytes, retrying transient network and HTTP 429/5xx errors with exponential backoff."""
    delay_base = (0.0 if DELAY == 0 else BACKOFF) if backoff is None else backoff
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, headers=HEADERS)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            if e.code not in RETRYABLE_HTTP_CODES or attempt == retries:
                raise
            retry_after = e.headers.get('Retry-After') if e.headers else None
            if retry_after and retry_after.isdigit() and delay_base > 0:
                wait = float(retry_after)
            else:
                wait = delay_base * (2 ** attempt)
            logger.warning(
                'HTTP %s for %s (attempt %d/%d); retrying in %.1fs', e.code, url, attempt + 1, retries, wait
            )
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt == retries:
                raise
            wait = delay_base * (2 ** attempt)
            logger.warning(
                'Fetch failed for %s (%s, attempt %d/%d); retrying in %.1fs', url, e, attempt + 1, retries, wait
            )
        if wait > 0:
            time.sleep(wait)
    raise AssertionError('unreachable')


def get_pdf_url(page_url: str) -> str | None:
    html = fetch(page_url).decode('utf-8', errors='replace')
    parser = PdfMetaParser()
    parser.feed(html)
    return parser.pdf_url


def read_records(csv_path: Path) -> Iterator[tuple[str, str]]:
    """Yield (document_id, record_url) from the first and last columns."""
    with open(csv_path, encoding='utf-8', newline='') as fp:
        reader = csv.reader(fp)
        next(reader)  # skip header
        for row in reader:
            if row and row[-1].startswith('http'):
                yield row[0].strip(), row[-1].strip()


def safe_name(doc_id: str) -> str:
    return re.sub(r'[^\w.-]', '_', doc_id)


def download_pdf(pdf_url: str, target: Path) -> None:
    """Download to a temp file first, so an interrupted run leaves no broken PDF."""
    data = fetch(pdf_url, timeout=120)
    if not data.startswith(b'%PDF'):
        raise ValueError('response is not a PDF')
    tmp = target.with_suffix('.part')
    tmp.write_bytes(data)
    tmp.replace(target)


def load_known_urls(out_csv: Path) -> dict[str, str]:
    """PDF links found by earlier runs: {record_url: pdf_url or ''}."""
    if not out_csv.exists():
        return {}
    with open(out_csv, encoding='utf-8', newline='') as fp:
        return {row[0]: row[1] for row in csv.reader(fp) if len(row) >= 2}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--external', action='store_true',
                    help='download PDFs of the documents listed in external-documents.csv')
    args = ap.parse_args()
    csv_path, out_csv = (EXT_CSV_PATH, EXT_OUT_CSV) if args.external else (CSV_PATH, OUT_CSV)

    PDF_DIR.mkdir(exist_ok=True)
    known = load_known_urls(out_csv)
    records = list(read_records(csv_path))
    stats = {'downloaded': 0, 'existing': 0, 'no_pdf': 0, 'errors': 0}

    with open(out_csv, 'a', encoding='utf-8', newline='') as out, \
            open(ERROR_LOG, 'a', encoding='utf-8') as errlog:
        writer = csv.writer(out)
        if not known:
            writer.writerow(['record_url', 'pdf_url'])

        def log_error(doc_id, step, e):
            stats['errors'] += 1
            errlog.write(f'{time.strftime("%Y-%m-%d %H:%M:%S")}\t{doc_id}\t{step}\t{e}\n')
            errlog.flush()

        bar = tqdm(total=len(records), desc='NTRS PDFs', unit='doc')
        for doc_id, page_url in records:
            bar.set_postfix(stats, refresh=False)
            bar.update(1)
            target = PDF_DIR / f'{safe_name(doc_id)}.pdf'
            if target.exists():
                stats['existing'] += 1
                continue

            # 1. Find the PDF link (reuse the one saved by an earlier run).
            if page_url in known:
                pdf_url = known[page_url]
            else:
                try:
                    pdf_url = get_pdf_url(page_url) or ''
                except Exception as e:
                    log_error(doc_id, 'page', e)
                    continue  # not saved, so it is retried on the next run
                writer.writerow([page_url, pdf_url])
                out.flush()
                time.sleep(DELAY)

            # NTRS sometimes publishes a broken link ('https://ntrs.nasa.govundefined'): no PDF.
            if not clean_pdf_url(pdf_url):
                stats['no_pdf'] += 1
                continue

            # 2. Download it as <Document ID>.pdf.
            try:
                download_pdf(pdf_url, target)
                stats['downloaded'] += 1
            except Exception as e:
                log_error(doc_id, 'download', e)
            time.sleep(DELAY)
        bar.set_postfix(stats)  # final counts
        bar.close()

    if stats['errors']:
        print(f'{stats["errors"]} error(s), see {ERROR_LOG}')


if __name__ == '__main__':
    main()
