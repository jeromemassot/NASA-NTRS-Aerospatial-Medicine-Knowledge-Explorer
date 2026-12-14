"""List the related documents that are referenced in the 'Related Documents'
column of space-medicine-ntrs-clean.csv but are not themselves in that CSV,
and write them to external-documents.csv (same csv/ folder).

Cleaning rules (same as the Explorer UI): empty objects, entries without a
numeric id (e.g. a meeting object stored in this column), self-references and
duplicates are dropped.

Output columns:
    Document ID      NTRS id of the related document
    Title            title as given in the Related Documents entry
    Role             event          proceedings / conference / symposium / workshop...
                                    volume that CSV documents belong to
                     volume         other parent volume (mission report, Tech Briefs...)
                     part of volume a paper/chapter inside a volume that is in the CSV
    Reference Count  number of CSV documents that list it
    Referenced By    their Document IDs, separated by ';'
    Record URL       NTRS citation page

Usage:
    uv run Tools/external_documents.py
"""
import csv
import sys
from typing import Any

from ntrs import (
    EVENT_RE,  # noqa: F401
    classify_external_role,
    clean_related,
)
from ntrs import EXT_CSV_PATH as OUT_CSV
from ntrs import MAIN_CSV_PATH as CSV_PATH

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))


def main() -> None:
    with open(CSV_PATH, encoding='utf-8', newline='') as fp:
        rows = [(r['Document ID'], clean_related(r.get('Related Documents'), r['Document ID']))
                for r in csv.DictReader(fp)]
    ids = {doc_id for doc_id, _ in rows}
    n_related = {doc_id: len(rel) for doc_id, rel in rows}

    external: dict[str, dict[str, Any]] = {}  # id -> {'title': str, 'refs': [csv doc ids]}
    for doc_id, rel in rows:
        for rid, title in rel.items():
            if rid in ids:
                continue
            e = external.setdefault(rid, {'title': '', 'refs': []})
            e['title'] = e['title'] or title
            e['refs'].append(doc_id)

    def role(e: dict[str, Any]) -> str:
        return classify_external_role(len(e['refs']), all(n_related[d] <= 2 for d in e['refs']), e['title'])

    with open(OUT_CSV, 'w', encoding='utf-8', newline='') as fp:
        w = csv.writer(fp)
        w.writerow(['Document ID', 'Title', 'Role', 'Reference Count', 'Referenced By', 'Record URL'])
        for rid in sorted(external):
            e = external[rid]
            w.writerow([rid, e['title'], role(e), len(e['refs']), ';'.join(sorted(e['refs'])),
                        f'https://ntrs.nasa.gov/citations/{rid}'])

    roles: dict[str, int] = {}
    for e in external.values():
        roles[role(e)] = roles.get(role(e), 0) + 1
    print(f'{len(external)} external documents written to {OUT_CSV}')
    print('  ' + ', '.join(f'{k}: {v}' for k, v in sorted(roles.items())))


if __name__ == '__main__':
    main()
