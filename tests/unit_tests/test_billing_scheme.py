from silnlp.nmt.billing_scheme import BilledTokenCount, DirectBillingScheme, DraftAndJudgeBillingScheme


def test_a_direct_scheme_bills_the_prompt_and_the_reply_with_its_reasoning():
    assert DirectBillingScheme().count_billed_tokens(1000, 100, 30) == BilledTokenCount(1000, 130, 30)


def test_a_draft_and_judge_scheme_bills_the_prompt_three_times_and_the_drafts_to_the_judge():
    billed = DraftAndJudgeBillingScheme("gpt-6.2-sol-pro", 1600).count_billed_tokens(1000, 100, 0)

    assert billed.prompt_tokens == 2 * 1000 + 1600 + 1000 + 2 * 100


def test_a_draft_and_judge_scheme_bills_two_drafts_and_the_judges_verdict():
    billed = DraftAndJudgeBillingScheme("gpt-6.2-sol-pro", 1600).count_billed_tokens(1000, 100, 30)

    assert billed.completion_tokens == 2 * (100 + 30) + 15
    assert billed.reasoning_tokens == 2 * 30


def test_a_draft_and_judge_scheme_matches_a_measured_pro_request():
    # GPT-6.2 Sol billed 228 + 205 tokens to copy 201 tokens of text, and GPT-6.2 Sol Pro billed 2,708 + 425.
    billed = DraftAndJudgeBillingScheme("gpt-6.2-sol-pro", 1605).count_billed_tokens(228, 205, 0)

    assert abs(billed.prompt_tokens - 2708) <= 10
    assert billed.completion_tokens == 425


def test_a_draft_and_judge_scheme_explains_itself_once(caplog):
    scheme = DraftAndJudgeBillingScheme("gpt-6.2-sol-pro", 1600)

    with caplog.at_level("INFO"):
        scheme.count_billed_tokens(1000, 100, 0)
        scheme.count_billed_tokens(1000, 100, 0)

    assert caplog.text.count("two drafts and a judge") == 1
    assert "1,600 tokens" in caplog.text
