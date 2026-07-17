"""Golden tests for novice-friendly interview question turns."""

from __future__ import annotations

import pytest

from ouroboros.bigbang.ambiguity import (
    AMBIGUITY_THRESHOLD,
    AmbiguityScore,
    ComponentScore,
    ScoreBreakdown,
    is_ready_for_seed,
)
from ouroboros.bigbang.interview import (
    InterviewEngine,
    InterviewState,
    NOVICE_FRIENDLY_QUESTION_CONTRACT,
    validate_novice_friendly_question_contract,
)


@pytest.mark.parametrize(
    ("case_name", "question"),
    [
        (
            "vague product idea",
            """Which first outcome should this product idea focus on?
1. Turn the idea into a simple task list.
2. Turn the idea into a clickable prototype.
3. Turn the idea into a written launch plan.
Recommended: 1, because a task list gives the build agent clear next steps.
Reply with the number, or write your own answer.""",
        ),
        (
            "maintainer performance report",
            """Which report outcome would help maintainers most?
1. Show the slowest tests and commands.
2. Show recent performance changes by area.
3. Show a short action list for the next fix.
Recommended: 3, because maintainers need a fast path from report to action.
Reply with the number, or write your own answer.""",
        ),
        (
            "nontechnical onboarding",
            """Which onboarding result should a new nontechnical user see first?
1. A short welcome checklist.
2. A guided setup screen.
3. A sample finished project.
Recommended: 1, because a checklist is easiest to scan in the first few minutes.
Reply with the number, or write your own answer.""",
        ),
    ],
)
def test_golden_questions_pass_novice_contract(case_name: str, question: str) -> None:
    verdict = validate_novice_friendly_question_contract(question)

    assert verdict.passed, case_name


def test_question_with_multiple_primary_decisions_fails_contract() -> None:
    question = """Which users should this serve, what workflow should it support, and how should success be measured?
1. New users.
2. Existing users.
Recommended: 1, because it narrows the launch plan.
Reply with the number, or write your own answer."""

    verdict = validate_novice_friendly_question_contract(question)

    assert not verdict.passed
    assert "must ask exactly one primary decision" in verdict.failures


def test_internal_ambiguity_or_ontology_terms_fail_contract() -> None:
    question = """Which ambiguity dimension should this interview reduce next?
1. Goal clarity.
2. Constraint clarity.
Recommended: 1, because the ontology is incomplete.
Reply with the number, or write your own answer."""

    verdict = validate_novice_friendly_question_contract(question)

    assert not verdict.passed
    assert "uses internal interview terminology" in verdict.failures


def test_interview_prompt_includes_novice_contract(tmp_path) -> None:
    engine = InterviewEngine(llm_adapter=object(), state_dir=tmp_path)
    prompt = engine._build_system_prompt(
        InterviewState(
            interview_id="novice_contract",
            initial_context="Build a simple project planning app.",
        )
    )

    assert NOVICE_FRIENDLY_QUESTION_CONTRACT in prompt


def test_existing_seed_readiness_semantics_remain_unchanged() -> None:
    breakdown = ScoreBreakdown(
        goal_clarity=ComponentScore(
            name="Goal Clarity",
            clarity_score=0.9,
            weight=0.4,
            justification="Clear.",
        ),
        constraint_clarity=ComponentScore(
            name="Constraint Clarity",
            clarity_score=0.9,
            weight=0.3,
            justification="Clear.",
        ),
        success_criteria_clarity=ComponentScore(
            name="Success Criteria Clarity",
            clarity_score=0.9,
            weight=0.3,
            justification="Clear.",
        ),
    )

    assert AMBIGUITY_THRESHOLD == 0.2
    assert is_ready_for_seed(AmbiguityScore(0.2, breakdown)) is True
    assert is_ready_for_seed(AmbiguityScore(0.21, breakdown)) is False
