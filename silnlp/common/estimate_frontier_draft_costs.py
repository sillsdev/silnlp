import argparse
import json
import re
import shlex
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import yaml

from .frontier_cost_workbook import Canon, CostWorkbook, TrainingCorpus

REPO_DIR = Path(__file__).resolve().parents[2]


class VerseReferences:
    def __init__(self, vref_path: Path) -> None:
        self._refs = [line.strip() for line in vref_path.read_text(encoding="utf-8").splitlines()]

    def indices_in(self, scope: "Scope") -> List[int]:
        return [index for index, ref in enumerate(self._refs) if scope.includes(ref)]


class Scope:
    """A passage named like 'JHN 1-5', 'JHN 1' or 'MRK'."""

    def __init__(self, name: str) -> None:
        self.name = name
        parts = name.split()
        self._book = parts[0]
        self._chapters: Optional[Tuple[int, int]] = None
        if len(parts) > 1:
            first, _, last = parts[1].partition("-")
            self._chapters = (int(first), int(last or first))

    def includes(self, ref: str) -> bool:
        book, _, chapter_verse = ref.partition(" ")
        if book != self._book:
            return False
        if self._chapters is None:
            return True
        chapter = int(chapter_verse.split(":")[0])
        return self._chapters[0] <= chapter <= self._chapters[1]

    def file_stem(self) -> str:
        return self.name.replace(" ", "_")

    def paratext_books(self) -> str:
        return self.name.replace(" ", "")


class ScriptureFile:
    def __init__(self, scripture_dir: Path, stem: str) -> None:
        self._path = scripture_dir / f"{stem}.txt"
        self._lines: Optional[List[str]] = None

    def verses_at(self, indices: List[int]) -> List[str]:
        if self._lines is None:
            self._lines = self._path.read_text(encoding="utf-8").split("\n")
        verses = (self._lines[i].strip() for i in indices if i < len(self._lines))
        return [verse for verse in verses if verse and verse != "<range>"]


class DryRunSummary:
    """The table that silnlp.nmt.experiment logs at the end of a dry run."""

    _ROW = re.compile(r"^\s{4}(\S.*?)\s{2,}(\S+)(?:\s{2}(.*))?$")

    def __init__(self, log: str) -> None:
        self._rows: Dict[str, Tuple[str, str]] = {}
        self._reply_ratio = ""
        lines = log.splitlines()
        for index, line in enumerate(lines):
            if "Each reply is estimated at" in line:
                self._reply_ratio = line.split("Each reply is estimated at", 1)[1].strip().rstrip(".")
            if "Dry run: a real run with" in line:
                for row in lines[index + 1 :]:
                    match = self._ROW.match(row)
                    if not match:
                        break
                    self._rows[match.group(1)] = (match.group(2), match.group(3) or "")

    def is_complete(self) -> bool:
        return "Cost" in self._rows

    def to_record(self) -> dict:
        cost_note = self._rows.get("Cost", ("", ""))[1]
        cached = re.search(r"\$([\d.]+) if the provider caches", cost_note)
        reasoning = re.search(r"([\d,]+) reasoning tokens", self._rows.get("Completion tokens", ("", ""))[1])
        return {
            "requests": self._number("Requests"),
            "prompt_tokens": self._number("Prompt tokens"),
            "completion_tokens": self._number("Completion tokens"),
            "reasoning_tokens": int(reasoning.group(1).replace(",", "")) if reasoning else 0,
            "cost_usd": float(self._rows["Cost"][0].lstrip("$")),
            "cost_if_cached_usd": float(cached.group(1)) if cached else None,
            "translations_copied": self._number("Translations copied"),
            "saved_replies_reused": self._number("Saved replies reused"),
            "reply_length_estimate": self._reply_ratio,
        }

    def _number(self, label: str) -> int:
        return int(self._rows.get(label, ("0", ""))[0].replace(",", ""))


class ResultsFile:
    """One JSON line per finished run, so that a rerun of this script skips what is already done."""

    def __init__(self, path: Path) -> None:
        self._path = path

    def done_keys(self) -> set:
        return {record["key"] for record in self.records()}

    def records(self) -> List[dict]:
        if not self._path.exists():
            return []
        return [json.loads(line) for line in self._path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def add(self, record: dict) -> None:
        with self._path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


class CostExperiment:
    def __init__(self, settings: dict, defaults: dict, environment: "RunEnvironment") -> None:
        self._settings = settings
        self._defaults = {**defaults, **settings.get("overrides", {})}
        self._env = environment
        self.name = f"{environment.experiments_group}/{settings['name']}"
        self._dir = environment.mt_experiments_dir / self.name

    def run(self, references: VerseReferences, results: ResultsFile) -> None:
        done = results.done_keys()
        self._dir.mkdir(parents=True, exist_ok=True)
        (self._dir / "config.yml").write_text(yaml.safe_dump(self._config(), sort_keys=False), encoding="utf-8")
        setup_key = f"{self.name}|setup"
        if setup_key not in done:
            command = self._experiment_command("--preprocess --train --save-checkpoints")
            seconds, log, exit_code = self._env.run(command)
            results.add(
                {
                    **self._describe(),
                    "key": setup_key,
                    "kind": "setup",
                    "scope": "preprocess and train",
                    "seconds": seconds,
                    "command": command,
                    "ok": exit_code == 0,
                }
            )
        source = ScriptureFile(self._env.scripture_dir, self._settings["src"])
        for scope_name in self._settings["scopes"]:
            key = f"{self.name}|{scope_name}"
            if key in done:
                continue
            scope = Scope(scope_name)
            verses = source.verses_at(references.indices_in(scope))
            if not verses:
                continue
            command = self._prepare_scope(scope, verses)
            seconds, log, exit_code = self._env.run(command)
            summary = DryRunSummary(log)
            record = {
                **self._describe(),
                "key": key,
                "kind": "draft",
                "scope": scope_name,
                "verses": len(verses),
                "seconds": seconds,
                "command": command,
                "ok": exit_code == 0 and summary.is_complete(),
            }
            if summary.is_complete():
                record.update(summary.to_record())
            else:
                (self._dir / f"failed_{scope.file_stem()}.log").write_text(log, encoding="utf-8")
            results.add(record)

    def _prepare_scope(self, scope: Scope, verses: List[str]) -> str:
        (self._dir / "sources").mkdir(exist_ok=True)
        (self._dir / "translate_configs").mkdir(exist_ok=True)
        source_name = f"sources/{scope.file_stem()}.txt"
        (self._dir / source_name).write_text("\n".join(verses) + "\n", encoding="utf-8")
        paratext_source = self._settings.get("paratext_source")
        if paratext_source:
            # Paratext sources include section headings, which the text files leave out.
            entry = {"books": scope.paratext_books(), "src_project": paratext_source}
        else:
            entry = {"src": source_name, "src_iso": self._iso(self._settings["src"])}
        entry.update({"trg_iso": self._iso(self._settings["trg"]), "checkpoint": "last"})
        translate_config = {"translate": [entry]}
        config_path = self._dir / "translate_configs" / f"{scope.file_stem()}.yml"
        config_path.write_text(yaml.safe_dump(translate_config, sort_keys=False), encoding="utf-8")
        copy = f"cp {shlex.quote(str(config_path))} {shlex.quote(str(self._dir / 'translate_config.yml'))}"
        return f"{copy} && {self._experiment_command('--translate --dry-run')}"

    def _experiment_command(self, flags: str) -> str:
        return f"cd {REPO_DIR} && uv run python -m silnlp.nmt.experiment {shlex.quote(self.name)} {flags}"

    def _config(self) -> dict:
        settings = self._defaults
        return {
            "model_type": "remote_llm",
            "model": settings["model"],
            "data": {
                "corpus_pairs": [{"src": self._settings["src"], "trg": self._settings["trg"], "type": "train"}],
                "lang_codes": self._settings["lang_codes"],
                "seed": 111,
            },
            "infer": {
                "infer_batch_size": settings["infer_batch_size"],
                "num_drafts": settings["num_drafts"],
                "copy_exact_matches": False,
                "reuse_saved_replies": False,
                "prompt": {"num_examples": settings["num_examples"]},
            },
            "params": {"litellm": self._litellm_options()},
        }

    def _litellm_options(self) -> dict:
        effort = self._defaults["reasoning_effort"]
        return {} if effort in (None, "default") else {"reasoning_effort": effort}

    def _describe(self) -> dict:
        return {
            "experiment": self.name,
            "direction": self._settings["direction"],
            "src": self._settings["src"],
            "trg": self._settings["trg"],
            "language": self._settings["language"],
            "family": self._settings.get("family", ""),
            "script": self._settings.get("script", ""),
            "model": self._defaults["model"],
            "num_examples": self._defaults["num_examples"],
            "infer_batch_size": self._defaults["infer_batch_size"],
            "reasoning_effort": self._defaults["reasoning_effort"] or "default",
            "source_format": "Paratext" if self._settings.get("paratext_source") else "text file",
            "num_drafts": self._defaults["num_drafts"],
        }

    def _iso(self, stem: str) -> str:
        return stem.split("-")[0]


class RunEnvironment:
    def __init__(self, mt_dir: Path, experiments_group: str, log_dir: Path) -> None:
        self.mt_experiments_dir = mt_dir / "experiments"
        self.scripture_dir = mt_dir / "scripture"
        self.experiments_group = experiments_group
        self._log_dir = log_dir

    def run(self, command: str) -> Tuple[float, str, int]:
        start = time.monotonic()
        completed = subprocess.run(command, shell=True, capture_output=True, text=True)
        seconds = round(time.monotonic() - start, 1)
        log = completed.stdout + completed.stderr
        self._log_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        (self._log_dir / f"{stamp}.log").write_text(f"$ {command}\n\n{log}", encoding="utf-8")
        return seconds, log, completed.returncode


def run_experiments(plan: dict, environment: RunEnvironment, results: ResultsFile, parallel: int) -> None:
    references = VerseReferences(REPO_DIR / "silnlp" / "assets" / "vref.txt")
    experiments = [CostExperiment(settings, plan["defaults"], environment) for settings in plan["experiments"]]
    with ThreadPoolExecutor(parallel) as executor:
        for future in [executor.submit(e.run, references, results) for e in experiments]:
            future.result()


def iterate_notes(plan: dict) -> Iterator[Tuple[str, str]]:
    yield ("Built", datetime.now().strftime("%Y-%m-%d %H:%M"))
    commit = subprocess.run(
        ["git", "-C", str(REPO_DIR), "rev-parse", "--short", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    yield ("SILNLP commit", commit)
    for note in plan.get("notes", []):
        yield ("Note", note)


def main() -> None:
    parser = argparse.ArgumentParser(description="Estimate frontier-model draft costs with dry runs.")
    parser.add_argument("plan", type=Path, help="YAML file listing the default settings and experiments")
    parser.add_argument("--mt-dir", type=Path, default=Path("/root/M/MT"))
    parser.add_argument("--parallel", type=int, default=1, help="Experiments to run at once")
    parser.add_argument("--workbook-only", action="store_true", help="Rebuild the workbook without running")
    args = parser.parse_args()

    plan = yaml.safe_load(args.plan.read_text(encoding="utf-8"))
    output_dir = args.plan.parent
    results = ResultsFile(output_dir / f"{args.plan.stem}_results.jsonl")
    environment = RunEnvironment(args.mt_dir, plan["experiments_group"], output_dir / "logs")
    if not args.workbook_only:
        run_experiments(plan, environment, results, args.parallel)
    groups = {f"{plan['experiments_group']}/{e['name']}": e.get("groups", ["languages"]) for e in plan["experiments"]}
    workbook = CostWorkbook(
        results.records(),
        groups,
        Canon(REPO_DIR / "silnlp" / "assets" / "vref.txt"),
        TrainingCorpus(environment.mt_experiments_dir, plan.get("tokenizer", "cl100k_base")),
        plan,
        list(iterate_notes(plan)),
    )
    workbook.save(output_dir / f"{args.plan.stem}.xlsx")


if __name__ == "__main__":
    main()
