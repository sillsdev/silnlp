import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Union

import pytest

from silnlp.common.llm_request_log import (
    ChatPrompt,
    LLMRequestDescription,
    LLMRequestGroup,
    LLMRequestLog,
    RenderedPrompt,
)


def saved_prompts(exp_dir: Path) -> str:
    return (exp_dir / "llm_prompts.txt").read_text(encoding="utf-8")


def translation_request() -> LLMRequestDescription:
    return LLMRequestDescription("translation", "a-model", {"temperature": 0.2, "max_new_tokens": 4096})


def chat(source: str, system_message: str = "Translate.") -> ChatPrompt:
    return ChatPrompt([{"role": "system", "content": system_message}, {"role": "user", "content": source}])


def save_request(log: Union[LLMRequestLog, LLMRequestGroup], source: str, *responses: str) -> None:
    log.start_request(translation_request(), chat(source)).save_with_responses(responses)


def test_a_saved_request_shows_each_message_of_its_prompt_and_then_the_response(tmp_path: Path):
    with LLMRequestLog.create(tmp_path, save_prompts=True, dry_run=False) as log:
        save_request(log, "In the beginning\nGod created", "En el principio")

    sections = re.findall(r"^----- ([\w ]+?) -+\n(.*?)(?=\n\n)", saved_prompts(tmp_path), re.MULTILINE | re.DOTALL)
    assert sections == [
        ("system message", "Translate."),
        ("user message", "In the beginning\nGod created"),
        ("response", "En el principio"),
    ]


def test_a_saved_request_names_its_type_model_and_settings(tmp_path: Path):
    with LLMRequestLog.create(tmp_path, save_prompts=True, dry_run=False) as log:
        save_request(log, "one", "uno")

    saved = saved_prompts(tmp_path)
    assert re.search(r"^Request type: +translation$", saved, re.MULTILINE)
    assert re.search(r"^Model: +a-model$", saved, re.MULTILINE)
    assert re.search(r"^Settings: +temperature=0.2, max_new_tokens=4096$", saved, re.MULTILINE)


def test_a_saved_request_without_settings_says_so(tmp_path: Path):
    with LLMRequestLog.create(tmp_path, save_prompts=True, dry_run=False) as log:
        log.start_request(LLMRequestDescription("post-editing", "a-model", {}), chat("one")).save_with_responses(
            ["uno"]
        )

    assert re.search(r"^Settings: +\(none\)$", saved_prompts(tmp_path), re.MULTILINE)


def test_a_saved_request_says_when_it_was_sent_and_how_long_the_response_took(tmp_path: Path):
    with LLMRequestLog.create(tmp_path, save_prompts=True, dry_run=False) as log:
        save_request(log, "one", "uno")

    saved = saved_prompts(tmp_path)
    assert re.search(r"^Sent: +\d{4}-\d\d-\d\d \d\d:\d\d:\d\d \S+$", saved, re.MULTILINE)
    assert re.search(r"^Answered: +after \d+\.\d seconds$", saved, re.MULTILINE)


def test_requests_of_different_types_share_the_file_under_their_own_names(tmp_path: Path):
    with LLMRequestLog.create(tmp_path, save_prompts=True, dry_run=False) as log:
        for request_type in ("translation", "post-editing"):
            description = LLMRequestDescription(request_type, "a-model", {})
            log.start_request(description, chat("one")).save_with_responses(["uno"])

    types = re.findall(r"^Request type: +(.+)$", saved_prompts(tmp_path), re.MULTILINE)
    assert types == ["translation", "post-editing"]


def test_a_request_answered_with_several_drafts_shows_each_of_them(tmp_path: Path):
    with LLMRequestLog.create(tmp_path, save_prompts=True, dry_run=False) as log:
        save_request(log, "one", "uno", "una")

    saved = saved_prompts(tmp_path)
    assert re.search(r"^----- response 1 of 2 -+\nuno$", saved, re.MULTILINE)
    assert re.search(r"^----- response 2 of 2 -+\nuna$", saved, re.MULTILINE)


def test_an_empty_response_is_pointed_out(tmp_path: Path):
    with LLMRequestLog.create(tmp_path, save_prompts=True, dry_run=False) as log:
        save_request(log, "one", "")

    assert re.search(r"^----- response -+\n\(empty\)$", saved_prompts(tmp_path), re.MULTILINE)


def test_a_failed_request_shows_its_error_in_place_of_a_response(tmp_path: Path):
    with LLMRequestLog.create(tmp_path, save_prompts=True, dry_run=False) as log:
        log.start_request(translation_request(), chat("one")).save_with_error(ValueError("out of credit"))

    saved = saved_prompts(tmp_path)
    assert re.search(r"^Failed: +after \d+\.\d seconds$", saved, re.MULTILINE)
    assert re.search(r"^----- error -+\nValueError: out of credit$", saved, re.MULTILINE)
    assert "response" not in saved


def test_a_repeated_system_message_is_shown_once_and_then_referred_to(tmp_path: Path):
    with LLMRequestLog.create(tmp_path, save_prompts=True, dry_run=False) as log:
        for source, system_message in (("one", "Shared."), ("two", "Another."), ("three", "Shared.")):
            log.start_request(translation_request(), chat(source, system_message)).save_with_responses([""])

    shown = re.findall(r"^----- system message -+\n(.*)$", saved_prompts(tmp_path), re.MULTILINE)
    assert shown == ["Shared.", "Another.", "(the same as in prompt 1)"]


def test_a_rendered_prompt_is_shown_as_it_is(tmp_path: Path):
    with LLMRequestLog.create(tmp_path, save_prompts=True, dry_run=False) as log:
        log.start_request(translation_request(), RenderedPrompt("<bos><user>one")).save_with_responses(["uno"])

    assert re.search(r"^----- prompt -+\n<bos><user>one$", saved_prompts(tmp_path), re.MULTILINE)


def test_requests_from_several_threads_are_saved_whole_and_numbered_in_file_order(tmp_path: Path):
    sources = [f"source {i}" for i in range(50)]
    with LLMRequestLog.create(tmp_path, save_prompts=True, dry_run=False) as log:
        with ThreadPoolExecutor(max_workers=8) as executor:
            list(executor.map(lambda source: save_request(log, source, f"reply to {source}"), sources))

    entries = re.findall(
        r"^===== Prompt (\d+) =+$.*?^----- user message -+\n(.*?)\n\n----- response -+\nreply to (.*?)$",
        saved_prompts(tmp_path),
        re.MULTILINE | re.DOTALL,
    )
    assert [int(number) for number, _, _ in entries] == list(range(1, 51))
    assert sorted(source for _, source, _ in entries) == sorted(sources)
    assert all(source == answered_source for _, source, answered_source in entries)


def saved_sources(exp_dir: Path) -> List[str]:
    return re.findall(r"^----- user message -+\n(.*)$", saved_prompts(exp_dir), re.MULTILINE)


def test_groups_are_saved_in_the_order_they_are_asked_to_be_rather_than_answered(tmp_path: Path):
    with LLMRequestLog.create(tmp_path, save_prompts=True, dry_run=False) as log:
        first, second = log.create_group(), log.create_group()
        save_request(second, "two", "dos")
        save_request(first, "one", "uno")
        first.save()
        second.save()

    assert saved_sources(tmp_path) == ["one", "two"]


def test_a_group_saves_its_requests_in_the_order_they_were_sent_rather_than_answered(tmp_path: Path):
    with LLMRequestLog.create(tmp_path, save_prompts=True, dry_run=False) as log:
        group = log.create_group()
        first = group.start_request(translation_request(), chat("one"))
        second = group.start_request(translation_request(), chat("two"))
        second.save_with_responses(["dos"])
        first.save_with_responses(["uno"])
        group.save()

    assert saved_sources(tmp_path) == ["one", "two"]


def test_a_group_leaves_out_a_request_that_was_not_answered_when_it_was_saved(tmp_path: Path):
    with LLMRequestLog.create(tmp_path, save_prompts=True, dry_run=False) as log:
        group = log.create_group()
        group.start_request(translation_request(), chat("one"))
        save_request(group, "two", "dos")
        group.save()

    assert saved_sources(tmp_path) == ["two"]


def test_the_requests_of_a_group_stay_together(tmp_path: Path):
    with LLMRequestLog.create(tmp_path, save_prompts=True, dry_run=False) as log:
        first, second = log.create_group(), log.create_group()
        save_request(first, "one", "malformed")
        save_request(second, "two", "dos")
        save_request(first, "one again", "uno")
        first.save()
        second.save()

    assert saved_sources(tmp_path) == ["one", "one again", "two"]


def test_saving_a_group_again_adds_only_what_it_was_sent_since(tmp_path: Path):
    with LLMRequestLog.create(tmp_path, save_prompts=True, dry_run=False) as log:
        group = log.create_group()
        save_request(group, "one", "uno")
        group.save()
        save_request(group, "two", "dos")
        group.save()

    assert saved_sources(tmp_path) == ["one", "two"]


def test_a_system_message_is_shown_in_the_first_prompt_of_the_file_even_if_another_was_answered_first(tmp_path: Path):
    with LLMRequestLog.create(tmp_path, save_prompts=True, dry_run=False) as log:
        first, second = log.create_group(), log.create_group()
        save_request(second, "two", "dos")
        save_request(first, "one", "uno")
        first.save()
        second.save()

    shown = re.findall(r"^----- system message -+\n(.*)$", saved_prompts(tmp_path), re.MULTILINE)
    assert shown == ["Translate.", "(the same as in prompt 1)"]


def test_a_group_saves_nothing_without_the_option(tmp_path: Path):
    with LLMRequestLog.create(tmp_path, save_prompts=False, dry_run=False) as log:
        group = log.create_group()
        save_request(group, "one", "uno")
        group.save()

    assert list(tmp_path.iterdir()) == []


def test_a_request_is_in_the_file_before_the_run_ends(tmp_path: Path):
    with LLMRequestLog.create(tmp_path, save_prompts=True, dry_run=False) as log:
        save_request(log, "one", "uno")

        assert "uno" in saved_prompts(tmp_path)


def test_a_response_that_is_not_valid_unicode_is_still_saved(tmp_path: Path):
    with LLMRequestLog.create(tmp_path, save_prompts=True, dry_run=False) as log:
        save_request(log, "one", "uno " + chr(0xD800))

    assert "uno \\ud800" in saved_prompts(tmp_path)


def test_the_prompts_of_an_earlier_run_are_replaced(tmp_path: Path):
    with LLMRequestLog.create(tmp_path, save_prompts=True, dry_run=False) as log:
        save_request(log, "one", "uno")
    with LLMRequestLog.create(tmp_path, save_prompts=True, dry_run=False) as log:
        save_request(log, "two", "dos")

    saved = saved_prompts(tmp_path)
    assert "dos" in saved
    assert "uno" not in saved


def test_a_run_that_sends_nothing_keeps_the_prompts_of_an_earlier_run(tmp_path: Path):
    with LLMRequestLog.create(tmp_path, save_prompts=True, dry_run=False) as log:
        save_request(log, "one", "uno")
    with LLMRequestLog.create(tmp_path, save_prompts=True, dry_run=False):
        pass

    assert "uno" in saved_prompts(tmp_path)


def test_a_run_that_sends_nothing_warns_that_there_were_no_prompts_to_save(tmp_path: Path, caplog):
    with caplog.at_level("WARNING"):
        with LLMRequestLog.create(tmp_path, save_prompts=True, dry_run=False):
            pass

    assert "no prompts to save" in caplog.text


def test_a_run_that_fails_before_sending_anything_does_not_blame_the_missing_prompts(tmp_path: Path, caplog):
    with caplog.at_level("INFO"):
        with pytest.raises(RuntimeError):
            with LLMRequestLog.create(tmp_path, save_prompts=True, dry_run=False):
                raise RuntimeError("no test data")

    assert caplog.text == ""


def test_a_run_says_how_many_prompts_it_saved_and_where(tmp_path: Path, caplog):
    with caplog.at_level("INFO"):
        with LLMRequestLog.create(tmp_path, save_prompts=True, dry_run=False) as log:
            save_request(log, "one", "uno")
            save_request(log, "two", "dos")

    assert "Saved 2 prompts" in caplog.text
    assert str(tmp_path / "llm_prompts.txt") in caplog.text


def test_a_failed_run_says_where_the_prompts_it_sent_are(tmp_path: Path, caplog):
    with caplog.at_level("INFO"):
        with pytest.raises(RuntimeError):
            with LLMRequestLog.create(tmp_path, save_prompts=True, dry_run=False) as log:
                save_request(log, "one", "uno")
                raise RuntimeError("the connection was lost")

    assert str(tmp_path / "llm_prompts.txt") in caplog.text


def test_a_dry_run_saves_its_prompts_without_the_placeholder_response(tmp_path: Path):
    with LLMRequestLog.create(tmp_path, save_prompts=True, dry_run=True) as log:
        save_request(log, "one", "placeholder")

    saved = saved_prompts(tmp_path)
    assert re.search(r"^----- user message -+\none$", saved, re.MULTILINE)
    assert "response" not in saved
    assert "placeholder" not in saved


def test_a_dry_run_says_that_its_prompts_were_not_sent(tmp_path: Path):
    with LLMRequestLog.create(tmp_path, save_prompts=True, dry_run=True) as log:
        save_request(log, "one", "")

    assert re.search(r"^Sent: +no, this was a dry run at \d{4}-\d\d-\d\d", saved_prompts(tmp_path), re.MULTILINE)


def test_a_dry_run_request_that_fails_is_saved_without_the_error(tmp_path: Path):
    with LLMRequestLog.create(tmp_path, save_prompts=True, dry_run=True) as log:
        log.start_request(translation_request(), chat("one")).save_with_error(ValueError("no estimate"))

    saved = saved_prompts(tmp_path)
    assert re.search(r"^----- user message -+\none$", saved, re.MULTILINE)
    assert "no estimate" not in saved


def test_nothing_is_saved_without_the_option(tmp_path: Path, caplog):
    with caplog.at_level("INFO"):
        with LLMRequestLog.create(tmp_path, save_prompts=False, dry_run=False) as log:
            save_request(log, "one", "uno")

    assert list(tmp_path.iterdir()) == []
    assert caplog.text == ""
