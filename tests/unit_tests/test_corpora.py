from pathlib import Path

import pytest

from silnlp.common.environment import SilNlpEnv
from silnlp.nmt.corpora import parse_corpus_pairs, read_parallel_text_pairs


def _write_lines(path: Path, lines: list) -> None:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_read_parallel_text_pairs_returns_aligned_rows(tmp_path):
    src_path = tmp_path / "train.src.txt"
    trg_path = tmp_path / "train.trg.txt"
    _write_lines(src_path, ["hello", "world"])
    _write_lines(trg_path, ["bonjour", "monde"])

    pairs = read_parallel_text_pairs(src_path, trg_path)

    assert pairs == (["hello", "world"], ["bonjour", "monde"])


def test_read_parallel_text_pairs_returns_none_when_file_missing(tmp_path):
    assert read_parallel_text_pairs(tmp_path / "missing.src.txt", tmp_path / "missing.trg.txt") is None


def _environment_with_basic_corpora(tmp_path: Path) -> SilNlpEnv:
    corpora_dir = tmp_path / "MT" / "corpora"
    corpora_dir.mkdir(parents=True)
    _write_lines(corpora_dir / "en-AAA.txt", ["source"])
    _write_lines(corpora_dir / "es-BBB.txt", ["objetivo"])
    return SilNlpEnv.create_environment_with_mt_dir(tmp_path / "MT")


def _environment_with_scripture_corpora(tmp_path: Path) -> SilNlpEnv:
    scripture_dir = tmp_path / "MT" / "scripture"
    scripture_dir.mkdir(parents=True)
    _write_lines(scripture_dir / "en-AAA.txt", ["In the beginning"])
    _write_lines(scripture_dir / "es-BBB.txt", ["En el principio"])
    return SilNlpEnv.create_environment_with_mt_dir(tmp_path / "MT")


def test_corpus_pairs_without_a_value_is_reported(tmp_path):
    environment = _environment_with_basic_corpora(tmp_path)

    with pytest.raises(RuntimeError, match="corpus_pairs setting has no value"):
        parse_corpus_pairs(None, environment)


def test_an_empty_corpus_pairs_list_is_still_allowed(tmp_path):
    environment = _environment_with_basic_corpora(tmp_path)

    assert parse_corpus_pairs([], environment) == []


def test_a_corpus_pair_without_a_src_value_is_reported(tmp_path):
    environment = _environment_with_basic_corpora(tmp_path)

    with pytest.raises(RuntimeError, match="Corpus pair 1 needs at least one corpus in its src setting"):
        parse_corpus_pairs([{"src": None, "trg": "es-BBB"}], environment)


def test_a_corpus_pair_with_an_empty_src_list_is_reported(tmp_path):
    environment = _environment_with_basic_corpora(tmp_path)

    with pytest.raises(RuntimeError, match="Corpus pair 1 needs at least one corpus in its src setting"):
        parse_corpus_pairs([{"src": [], "trg": "es-BBB"}], environment)


def test_a_corpus_pair_with_a_blank_src_string_is_reported(tmp_path):
    environment = _environment_with_basic_corpora(tmp_path)

    with pytest.raises(RuntimeError, match="Corpus pair 1 needs at least one corpus in its src setting"):
        parse_corpus_pairs([{"src": " ", "trg": "es-BBB"}], environment)


def test_a_corpus_pair_missing_its_trg_setting_is_reported(tmp_path):
    environment = _environment_with_basic_corpora(tmp_path)

    with pytest.raises(RuntimeError, match="Corpus pair 1 needs at least one corpus in its trg setting"):
        parse_corpus_pairs([{"src": "en-AAA"}], environment)


def test_the_error_names_the_corpus_pair_that_is_invalid(tmp_path):
    environment = _environment_with_basic_corpora(tmp_path)

    with pytest.raises(RuntimeError, match="Corpus pair 2 needs at least one corpus in its trg setting"):
        parse_corpus_pairs([{"src": "en-AAA", "trg": "es-BBB"}, {"src": "en-AAA", "trg": None}], environment)


def test_corpus_books_without_a_value_is_reported(tmp_path):
    environment = _environment_with_scripture_corpora(tmp_path)

    with pytest.raises(RuntimeError, match="corpus_books setting of corpus pair 1 has no value"):
        parse_corpus_pairs([{"src": "en-AAA", "trg": "es-BBB", "corpus_books": None}], environment)


def test_test_books_without_a_value_is_reported(tmp_path):
    environment = _environment_with_scripture_corpora(tmp_path)

    with pytest.raises(RuntimeError, match="test_books setting of corpus pair 1 has no value"):
        parse_corpus_pairs([{"src": "en-AAA", "trg": "es-BBB", "test_books": None}], environment)


def test_an_empty_corpus_books_string_still_selects_all_books(tmp_path):
    environment = _environment_with_scripture_corpora(tmp_path)

    corpus_pairs = parse_corpus_pairs([{"src": "en-AAA", "trg": "es-BBB", "corpus_books": ""}], environment)

    assert corpus_pairs[0].corpus_books == {}
