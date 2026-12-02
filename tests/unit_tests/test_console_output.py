import logging

from silnlp.common.console_output import ConsoleOutput


def test_info_is_printed_once_without_a_prefix(capsys):
    ConsoleOutput(["silnlp.test_console_output.info"]).attach()
    logging.getLogger("silnlp.test_console_output.info").info("NVI    es    1984")
    assert capsys.readouterr().out == "NVI    es    1984\n"


def test_warning_is_labelled(capsys):
    ConsoleOutput(["silnlp.test_console_output.warning"]).attach()
    logging.getLogger("silnlp.test_console_output.warning").warning("a source is avoided")
    assert capsys.readouterr().out == "Warning: a source is avoided\n"


def test_error_is_labelled(capsys):
    ConsoleOutput(["silnlp.test_console_output.error"]).attach()
    logging.getLogger("silnlp.test_console_output.error").error("no corpus stats")
    assert capsys.readouterr().out == "Error: no corpus stats\n"


def test_attaching_twice_still_prints_once(capsys):
    output = ConsoleOutput(["silnlp.test_console_output.twice"])
    output.attach()
    output.attach()
    logging.getLogger("silnlp.test_console_output.twice").info("once")
    assert capsys.readouterr().out == "once\n"
