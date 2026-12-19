from typing import Dict, List

from silnlp.nmt.chat_format import Gemini3ChatFormat, Gemini4ChatFormat, HarmonyChatFormat


def _system_and_user() -> List[Dict[str, str]]:
    return [{"role": "system", "content": "translate"}, {"role": "user", "content": "hello"}]


def _correction() -> List[Dict[str, str]]:
    return _system_and_user() + [
        {"role": "assistant", "content": "hola"},
        {"role": "user", "content": "again"},
    ]


def test_harmony_frames_each_message_and_opens_the_reply():
    assert HarmonyChatFormat().count_framing_tokens(_system_and_user()) == 4 * 2 + 2


def test_harmony_frames_an_assistant_message_with_its_channel_too():
    assert HarmonyChatFormat().count_framing_tokens(_correction()) == 4 * 4 + 2 + 2


def test_harmony_frames_a_reply_with_its_channel_and_end():
    assert HarmonyChatFormat().count_reply_framing_tokens() == 4


def test_gemini_3_frames_each_turn_but_not_the_system_instruction():
    assert Gemini3ChatFormat().count_framing_tokens(_correction()) == 3


def test_gemini_3_adds_nothing_to_a_reply():
    assert Gemini3ChatFormat().count_reply_framing_tokens() == 0


def test_gemini_4_bills_a_hidden_preamble_and_frames_every_message():
    assert Gemini4ChatFormat().count_framing_tokens(_system_and_user()) == 29 + 5 * 2


def test_gemini_4_adds_nothing_to_a_reply():
    assert Gemini4ChatFormat().count_reply_framing_tokens() == 0
