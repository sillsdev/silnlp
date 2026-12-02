import logging
import sys
from typing import Sequence


class ConsoleFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        message = super().format(record)
        if record.levelno >= logging.ERROR:
            return f"Error: {message}"
        if record.levelno >= logging.WARNING:
            return f"Warning: {message}"
        return message


class StdoutHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        try:
            # Looked up on every message because tools such as ClearML and pytest replace sys.stdout after start-up.
            sys.stdout.write(self.format(record) + "\n")
        except Exception:
            self.handleError(record)


class ConsoleOutput:
    """Shows each message once and without a log prefix, so tables written a line at a time stay aligned."""

    def __init__(self, logger_names: Sequence[str]):
        self._logger_names = list(logger_names)

    def attach(self) -> None:
        handler = StdoutHandler()
        handler.setFormatter(ConsoleFormatter("%(message)s"))
        for name in self._logger_names:
            logger = logging.getLogger(name)
            logger.handlers = [handler]
            logger.setLevel(logging.INFO)
            # The silnlp package logger would print every message a second time with a timestamp.
            logger.propagate = False
