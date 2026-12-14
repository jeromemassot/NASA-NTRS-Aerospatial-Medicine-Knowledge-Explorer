import csv
import json

import pytest

import explorer
import external_documents
from conftest import related


# explorer.py and external_documents.py each have a copy of these rules: both must behave the same.
@pytest.mark.parametrize('module', [external_documents, explorer])
@pytest.mark.parametrize('value, expected', [
    (json.dumps([{'id': 2, 'title': ' A '}, {'id': ' 3 ', 'title': 'B'}]), {'2': 'A', '3': 'B'}),
    (json.dumps([{'id': '2', 'title': 'first'}, {'id': 2, 'title': 'second'}]), {'2': 'first'}),  # duplicate
    (json.dumps([{'id': '1'}, {'id': 1}]), {}),  # the document itself
    (json.dumps([{}, 'text', None, {'id': True}, {'id': None}, {'id': 1.5}, {'id': 'abc'}, {'id': ''}]), {}),
    (json.dumps([{'id': '2', 'title': None}, {'id': '3'}]), {'2': '', '3': ''}),
    ('{"id": "2"}', {}), ('not json', {}), ('', {}), (None, {}), ('null', {}),
])
def test_clean_related(module, value, expected):
    assert module.clean_related(value, '1') == expected


def test_event_rule_is_the_same_in_the_explorer():
    assert external_documents.EVENT_RE.pattern == explorer.EVENT_RE.pattern
    assert external_documents.EVENT_RE.flags == explorer.EVENT_RE.flags


@pytest.fixture
def run(isolated):
    """Run main() on rows of (id, related documents); return the output rows by id."""
    def run(rows):
        with isolated.main_csv.open('w', encoding='utf-8', newline='') as f:
            csv.writer(f).writerows([['Document ID', 'Related Documents'], *rows])
        external_documents.main()
        with isolated.ext_csv.open(encoding='utf-8', newline='') as f:
            return {r['Document ID']: r for r in csv.DictReader(f)}
    return run


def test_main_lists_only_documents_outside_the_collection(run, capsys):
    out = run([['2', related(('1', 'in the CSV'), ('90', ''))], ['1', related(('90', 'Annual Symposium'))], ['3', '']])
    assert out == {'90': {'Document ID': '90', 'Title': 'Annual Symposium', 'Role': 'event', 'Reference Count': '2',
                          'Referenced By': '1;2', 'Record URL': 'https://ntrs.nasa.gov/citations/90'}}
    assert '1 external documents written' in capsys.readouterr().out


def test_main_roles(run):
    out = run([
        ['1', related(('10', 'WORKSHOP on bone'), ('11', 'Mission report'))],   # a paper pointing to its volumes
        ['2', related(('20', 'Symposium paper'), ('21', 'b'), ('22', 'c'))],    # a volume listing its papers
        ['3', related(('30', 'Tech Briefs'), ('31', 'd'), ('32', 'e'))],
        ['4', related(('30', 'Tech Briefs'), ('41', 'f'), ('42', 'g'))]])       # 30 has several referrers
    assert {i: out[i]['Role'] for i in ('10', '11', '20', '30')} == {
        '10': 'event', '11': 'volume', '20': 'part of volume', '30': 'volume'}
    assert list(out) == sorted(out)


def test_main_without_external_documents(run):
    assert run([['1', '[]']]) == {}


def test_main_accepts_very_long_cells(run):
    assert run([['1', related(('2', 'x' * 200_000))]])['2']['Role'] == 'volume'
