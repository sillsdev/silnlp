import logging
from pathlib import Path
from typing import List

from silnlp.common.alignment_training_corpus import AlignmentTrainingCorpus


def test_training_sentences_are_appended_after_the_draft_sentences(tmp_path: Path):
    corpus = AlignmentTrainingCorpus(
        write_lines(tmp_path / "train.src.detok.txt", ["Grace to you.", "Peace be with you."]),
        write_lines(tmp_path / "train.trg.detok.txt", ["Gracia a vosotros.", "La paz sea con vosotros."]),
    )

    assert corpus.append_to(["The elder."], ["El anciano."]) == (
        ["The elder.", "Grace to you.", "Peace be with you."],
        ["El anciano.", "Gracia a vosotros.", "La paz sea con vosotros."],
    )


def test_missing_training_files_add_no_sentences(tmp_path: Path):
    corpus = AlignmentTrainingCorpus(tmp_path / "train.src.detok.txt", tmp_path / "train.trg.detok.txt")

    assert corpus.append_to(["The elder."], ["El anciano."]) == (["The elder."], ["El anciano."])


def test_a_missing_target_training_file_adds_no_sentences(tmp_path: Path):
    corpus = AlignmentTrainingCorpus(
        write_lines(tmp_path / "train.src.detok.txt", ["Grace to you."]), tmp_path / "train.trg.detok.txt"
    )

    assert corpus.append_to(["The elder."], ["El anciano."]) == (["The elder."], ["El anciano."])


def test_missing_training_files_are_reported_once(tmp_path: Path, caplog):
    corpus = AlignmentTrainingCorpus(tmp_path / "train.src.detok.txt", tmp_path / "train.trg.detok.txt")

    with caplog.at_level(logging.WARNING):
        corpus.append_to(["The elder."], ["El anciano."])
        corpus.append_to(["Beloved."], ["Amado."])

    assert len([record for record in caplog.records if "No training data found" in record.getMessage()]) == 1


def test_training_files_are_read_only_once(tmp_path: Path):
    src_path = write_lines(tmp_path / "train.src.detok.txt", ["Grace to you."])
    trg_path = write_lines(tmp_path / "train.trg.detok.txt", ["Gracia a vosotros."])
    corpus = AlignmentTrainingCorpus(src_path, trg_path)
    first_sentences = corpus.append_to(["The elder."], ["El anciano."])

    src_path.unlink()
    trg_path.unlink()

    assert corpus.append_to(["The elder."], ["El anciano."]) == first_sentences


def write_lines(path: Path, lines: List[str]) -> Path:
    path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    return path
