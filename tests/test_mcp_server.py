"""Unit-тести бізнес-логіки HR Assistant MCP-сервера."""

import json

import pytest

from src.mcp_server.logic import (
    SENT_OFFERS,
    get_hr_info_logic,
    match_candidate_logic,
    parse_resume_logic,
    prepare_interview_plan_logic,
    send_offer_logic,
)


@pytest.fixture(autouse=True)
def clear_sent_offers() -> None:
    """Очищувати журнал надісланих оферів перед кожним тестом для ізоляції."""
    SENT_OFFERS.clear()


def test_parse_resume_existing_and_missing() -> None:
    """Перевірка парсингу існуючого та неіснуючого кандидата."""
    ok_result = json.loads(parse_resume_logic("CAND-101"))
    assert ok_result["status"] == "ok"
    assert ok_result["candidate_id"] == "CAND-101"
    assert "Python" in ok_result["skills"]

    err_result = json.loads(parse_resume_logic("CAND-999"))
    assert err_result["status"] == "error"
    assert "не знайдено" in err_result["error"]


def test_match_candidate_strong_and_weak() -> None:
    """Перевірка розрахунку відповідності для сильного та слабшого кандидата."""
    strong = json.loads(match_candidate_logic("CAND-101", "Python Backend Developer"))
    assert strong["status"] == "ok"
    assert strong["recommendation"] == "strong_match"
    assert strong["match_score"] >= 75.0
    assert strong["missing_required_skills"] == []

    weak = json.loads(match_candidate_logic("CAND-102", "Python Backend Developer"))
    assert weak["status"] == "ok"
    assert len(weak["missing_required_skills"]) > 0
    assert weak["match_score"] < strong["match_score"]


def test_match_candidate_unknown_role() -> None:
    """Перевірка коректної помилки для неіснуючої вакансії."""
    res = json.loads(match_candidate_logic("CAND-101", "Unknown Role"))
    assert res["status"] == "error"
    assert "Вакансію" in res["error"]


def test_prepare_interview_plan_structure() -> None:
    """Перевірка структури плану технічного інтерв'ю."""
    plan = json.loads(prepare_interview_plan_logic("CAND-101", "Python Backend Developer"))
    assert plan["status"] == "ok"
    assert plan["total_duration_minutes"] == 60
    assert len(plan["stages"]) == 4
    assert len(plan["targeted_questions"]) >= 3


def test_send_offer_validation_and_duplicate_protection() -> None:
    """Перевірка відправки оферу, контролю бюджету та захисту від дублікатів."""
    # Зарплата поза бюджетом вакансії (2500-4500 USD)
    over_budget = json.loads(send_offer_logic("CAND-101", "Python Backend Developer", 9000.0))
    assert over_budget["status"] == "error"
    assert "бюджету" in over_budget["error"]

    # Коректний офер
    sent = json.loads(send_offer_logic("CAND-101", "Python Backend Developer", 3800.0))
    assert sent["status"] == "sent"
    assert sent["offer_id"].startswith("OFFER-CAND-101-")
    assert sent["salary_usd"] == 3800.0

    # Повторний офер тому самому кандидату на ту саму роль має блокуватися
    duplicate = json.loads(send_offer_logic("CAND-101", "Python Backend Developer", 3800.0))
    assert duplicate["status"] == "error"
    assert "уже надіслано" in duplicate["error"]


def test_hr_info_resource() -> None:
    """Перевірка вмісту MCP-ресурсу hr://info."""
    info = json.loads(get_hr_info_logic())
    assert "Python Backend Developer" in info["available_vacancies"]
    assert "send_offer" in info["risky_tools"]