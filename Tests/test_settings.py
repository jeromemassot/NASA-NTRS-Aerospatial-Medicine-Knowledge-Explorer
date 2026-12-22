import pytest

import settings


def test_get_prefers_the_file_then_the_environment(monkeypatch):
    monkeypatch.setenv('GOOGLE_CLOUD_PROJECT', 'from-env')
    monkeypatch.setenv('ONLY_IN_ENV', 'yes')
    assert settings.get('GOOGLE_CLOUD_PROJECT') == 'test-project'
    assert settings.get('ONLY_IN_ENV') == 'yes'


def test_get_reads_the_file_at_each_call(isolated):
    assert settings.get('GOOGLE_CLOUD_PROJECT') == 'test-project'
    isolated.env.write_text('GOOGLE_CLOUD_PROJECT=other\n')
    assert settings.get('GOOGLE_CLOUD_PROJECT') == 'other'


@pytest.mark.parametrize('text', ['', 'UNSET_NAME=\n', 'UNSET_NAME\n'])
def test_get_missing_or_empty(isolated, text):
    isolated.env.write_text(text)
    with pytest.raises(ValueError, match='UNSET_NAME is not set'):
        settings.get('UNSET_NAME')


@pytest.mark.parametrize('value, expected', [('1', 1), ('50', 50), (7, 7), ('007', 7)])
def test_parse_top_k_valid(value, expected):
    assert settings.parse_top_k(value) == expected


@pytest.mark.parametrize('value', ['0', '51', '-1', '1.5', '', ' 3', 'abc', None, '10000000'])
def test_parse_top_k_invalid(value):
    with pytest.raises(ValueError, match='whole number from 1 to 50'):
        settings.parse_top_k(value)


def test_top_k_comes_from_the_file():
    assert settings.top_k() == 2


def test_describe_never_exposes_secrets():
    items = {i['name']: i for i in settings.describe()}
    assert items['API_KEY'] == {'name': 'API_KEY', 'secret': True, 'isSet': True, 'value': ''}
    assert items['GOOGLE_CLOUD_PROJECT'] == {
        'name': 'GOOGLE_CLOUD_PROJECT', 'secret': False, 'isSet': True, 'value': 'test-project'}
    assert (items['SEMANTIC_TOP_K']['min'], items['SEMANTIC_TOP_K']['max']) == (1, 50)
    assert 'hunter2' not in str(items)


@pytest.mark.parametrize('name', ['API_KEY', 'client_secret', 'TOKEN', 'DB_PASSWORD', 'X_PASSWD',
                                  'GOOGLE_APPLICATION_CREDENTIALS', 'PRIVATE_ID'])
def test_secret_names(isolated, name):
    isolated.env.write_text(f'{name}=hidden\n')
    assert settings.describe() == [{'name': name, 'secret': True, 'isSet': True, 'value': ''}]


def test_update_only_changes_the_named_lines(isolated):
    before = isolated.env.read_text()
    settings.update({'GOOGLE_CLOUD_PROJECT': 'new', 'SEMANTIC_TOP_K': ' 08 '})
    assert isolated.env.read_text() == before.replace('=test-project', '=new').replace('TOP_K=2', 'TOP_K=8')
    assert not isolated.env.with_name('.env.tmp').exists()


@pytest.mark.parametrize('value', ['a b', "it's", 'say "hi"', 'c:\\dir\\new', 'a #b', "\\'", '$HOME', 'é', 'a=b', ''])
def test_update_round_trip(value):
    settings.update({'GOOGLE_CLOUD_PROJECT': value})
    assert {i['name']: i['value'] for i in settings.describe()}['GOOGLE_CLOUD_PROJECT'] == value


def test_update_keeps_line_endings_export_and_similar_names(isolated):
    isolated.env.write_bytes(b'A_B=1\r\nexport A=2\r\nA=3\r\nEMPTY\r\n#A=4\r\nAB=5')
    settings.update({'A': 'x', 'EMPTY': 'y', 'AB': 'z'})
    assert isolated.env.read_bytes() == b'A_B=1\r\nexport A=x\r\nA=x\r\nEMPTY=y\r\n#A=4\r\nAB=z'


@pytest.mark.parametrize('changes, message', [
    ({'NEW': 'x'}, 'Unknown parameter: NEW'),
    ({'API_KEY': 'a\nEVIL=1'}, 'single-line'),
    ({'API_KEY': 'a\x00'}, 'single-line'),
    ({'API_KEY': 3}, 'single-line'),
    ({'API_KEY': None}, 'single-line'),
    ({'SEMANTIC_TOP_K': '99'}, 'whole number'),
    ({'GOOGLE_CLOUD_PROJECT': 'valid', 'SEMANTIC_TOP_K': '99'}, 'whole number'),  # all or nothing
])
def test_update_rejects_and_leaves_the_file_unchanged(isolated, changes, message):
    before = isolated.env.read_bytes()
    with pytest.raises(ValueError, match=message):
        settings.update(changes)
    assert isolated.env.read_bytes() == before


def test_update_refuses_multi_line_values(isolated):
    isolated.env.write_text('CERT="a\nb"\n')
    with pytest.raises(ValueError, match='single-line'):
        settings.update({'CERT': 'x'})


def test_update_name_that_cannot_be_located(isolated):
    isolated.env.write_text("'QUOTED'=1\n")
    with pytest.raises(ValueError, match='line not found'):
        settings.update({'QUOTED': 'x'})


def test_update_round_trip_of_a_variable_reference(monkeypatch):
    monkeypatch.setenv('OTHER', 'expanded')
    settings.update({'API_KEY': 'p${OTHER}w'})
    assert settings.get('API_KEY') == 'p${OTHER}w'


def test_update_keeps_a_comment_on_the_same_line(isolated):
    isolated.env.write_text('A=old # why\n')
    settings.update({'A': 'new'})
    assert isolated.env.read_text() == 'A=new # why\n'


def test_update_ignores_hash_inside_quotes_when_keeping_comment(isolated):
    isolated.env.write_text('A="old # \\"hash\\"" # real comment\nB=old#literal\n')
    settings.update({'A': 'new', 'B': 'updated'})
    assert isolated.env.read_text() == 'A=new # real comment\nB=updated\n'


def test_get_optional_and_local_model_url_validation(isolated):
    assert settings.get_optional('LOCAL_MODEL_URL') == ''
    assert settings.get_optional('LOCAL_MODEL_NAME', 'llama3.2') == 'llama3.2'
    isolated.env.write_text('LOCAL_MODEL_URL=\nLOCAL_MODEL_NAME=\n')
    settings.update({'LOCAL_MODEL_URL': 'http://localhost:11434/v1', 'LOCAL_MODEL_NAME': 'qwen2.5'})
    assert settings.get_optional('LOCAL_MODEL_URL') == 'http://localhost:11434/v1'
    assert settings.get_optional('LOCAL_MODEL_NAME') == 'qwen2.5'
    settings.update({'LOCAL_MODEL_URL': ''})
    assert settings.get_optional('LOCAL_MODEL_URL') == ''
    with pytest.raises(ValueError, match='valid http:// or https:// URL'):
        settings.update({'LOCAL_MODEL_URL': 'ftp://localhost:11434'})


def test_force_gemini_setting(isolated):
    assert settings.force_gemini() is False
    isolated.env.write_text('FORCE_GEMINI=false\n')
    items = {i['name']: i for i in settings.describe()}
    assert items['FORCE_GEMINI'] == {
        'name': 'FORCE_GEMINI', 'secret': False, 'isSet': True, 'type': 'bool', 'value': 'false',
    }
    settings.update({'FORCE_GEMINI': 'true'})
    assert settings.force_gemini() is True
    settings.update({'FORCE_GEMINI': '0'})
    assert settings.force_gemini() is False
    with pytest.raises(ValueError, match='FORCE_GEMINI must be true or false'):
        settings.update({'FORCE_GEMINI': 'maybe'})
