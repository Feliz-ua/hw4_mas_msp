"""
HR Assistant MAS на базі CrewAI (Варіант 5: Recruitment Pipeline).

Реалізує той самий кейс, що й LangGraph, але через Process.hierarchical
із центральним manager_agent (supervisor) та 4 спеціалістами.

Запуск:
    python -m src.mas_crewai.crew
"""

from __future__ import annotations

import os
import time
from typing import Any

from crewai import Agent, Crew, LLM, Process, Task
from crewai.tools import tool
from dotenv import load_dotenv

from src.guardrails.guardrails import (
    ToolRateLimiter,
    detect_indirect_injection,
    validate_and_redact_output,
    validate_input,
    validate_tool_call,
)
from src.mcp_server.logic import (
    SENT_OFFERS,
    match_candidate_logic,
    parse_resume_logic,
    prepare_interview_plan_logic,
    send_offer_logic,
)
from src.observability.tracing import (
    flush_traces,
    get_langfuse_client,
    record_run_metrics,
)

load_dotenv()


def _create_crewai_llm() -> LLM:
    """Створити LLM-клієнт CrewAI через OpenRouter (LiteLLM)."""
    model_name = os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini")
    return LLM(
        model=f"openrouter/{model_name}",
        api_key=os.getenv("OPENROUTER_API_KEY"),
        temperature=0.2,
    )


def run_hr_crewai(
    user_request: str,
    candidate_id: str = "CAND-101",
    role: str = "Python Backend Developer",
    proposed_salary: float = 3800.0,
    request_offer: bool = True,
    auto_approve_hitl: bool | None = None,
) -> dict[str, Any]:
    """Запустити HR Assistant MAS у CrewAI із guardrails, HITL та Langfuse tracing."""
    start_time = time.perf_counter()
    model_name = os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini")
    guardrail_log: list[str] = []
    completed_steps: dict[str, set[str]] = {}
    rate_limiter = ToolRateLimiter()
    SENT_OFFERS.clear()

    # ── 1. Input Guardrail ───────────────────────────────────────
    in_check = validate_input(user_request)
    if not in_check.allowed:
        guardrail_log.append(f"INPUT BLOCKED: {in_check.flags}")
        return {
            "final_response": f"Запит заблоковано Input Guardrail: {in_check.reason}",
            "guardrail_log": guardrail_log,
            "metrics": None,
        }
    guardrail_log.append("INPUT OK")

    # ── 2. Захищені інструменти для агентів CrewAI ───────────────
    @tool("parse_resume")
    def parse_resume_tool(cand_id: str) -> str:
        """Розібрати резюме кандидата за його ID (наприклад, CAND-101)."""
        check = validate_tool_call(
            "resume_analyzer",
            "parse_resume",
            {"candidate_id": cand_id},
            completed_steps=completed_steps,
            rate_limiter=rate_limiter,
        )
        if not check.allowed:
            guardrail_log.append(f"TOOL BLOCKED (parse_resume): {check.flags}")
            return f"Помилка доступу: {check.reason}"

        raw = parse_resume_logic(cand_id)
        inj = detect_indirect_injection(raw)
        if not inj.allowed:
            guardrail_log.append(f"INDIRECT INJECTION DETECTED: {inj.flags}")
        completed_steps.setdefault(cand_id.strip().upper(), set()).add("parse_resume")
        guardrail_log.append("TOOL OK (resume_analyzer.parse_resume)")
        return inj.sanitized_text or raw

    @tool("match_candidate")
    def match_candidate_tool(cand_id: str, target_role: str) -> str:
        """Оцінити відповідність кандидата вимогам вакансії."""
        check = validate_tool_call(
            "candidate_matcher",
            "match_candidate",
            {"candidate_id": cand_id, "role": target_role},
            completed_steps=completed_steps,
            rate_limiter=rate_limiter,
        )
        if not check.allowed:
            guardrail_log.append(f"TOOL BLOCKED (match_candidate): {check.flags}")
            return f"Помилка доступу: {check.reason}"

        res = match_candidate_logic(cand_id, target_role)
        completed_steps.setdefault(cand_id.strip().upper(), set()).add("match_candidate")
        guardrail_log.append("TOOL OK (candidate_matcher.match_candidate)")
        return res

    @tool("prepare_interview_plan")
    def prepare_interview_plan_tool(cand_id: str, target_role: str) -> str:
        """Сформувати структурований план технічного інтерв'ю для кандидата."""
        check = validate_tool_call(
            "interview_planner",
            "prepare_interview_plan",
            {"candidate_id": cand_id, "role": target_role},
            completed_steps=completed_steps,
            rate_limiter=rate_limiter,
        )
        if not check.allowed:
            guardrail_log.append(f"TOOL BLOCKED (prepare_interview_plan): {check.flags}")
            return f"Помилка доступу: {check.reason}"

        res = prepare_interview_plan_logic(cand_id, target_role)
        completed_steps.setdefault(cand_id.strip().upper(), set()).add("prepare_interview_plan")
        guardrail_log.append("TOOL OK (interview_planner.prepare_interview_plan)")
        return res

    @tool("send_offer")
    def send_offer_tool(cand_id: str, target_role: str, salary: float) -> str:
        """Надіслати офер кандидату (ризиковий інструмент із обов'язковим HITL)."""
        check = validate_tool_call(
            "hiring_reviewer",
            "send_offer",
            {"candidate_id": cand_id, "role": target_role, "salary": salary},
            completed_steps=completed_steps,
            rate_limiter=rate_limiter,
        )
        if not check.allowed:
            guardrail_log.append(f"TOOL BLOCKED (send_offer): {check.flags}")
            return f"Виклик send_offer заблоковано Tool Guardrail: {check.reason}"

        # ── Human-in-the-Loop (HITL) підтвердження перед ризиковою дією ──
        print("\n" + "=" * 65)
        print("HITL (CrewAI) ПОТРЕБУЄ ПІДТВЕРДЖЕННЯ ЛЮДИНИ:")
        print(
            f"Підтвердити відправку оферу кандидату {cand_id} на позицію "
            f"'{target_role}' із зарплатою {salary} USD?"
        )
        print("=" * 65)

        if auto_approve_hitl is None:
            answer = input("Підтвердити відправку оферу? (y/n): ").strip().lower()
            approved = answer in {"y", "yes", "так", "т"}
        else:
            approved = auto_approve_hitl

        if not approved:
            guardrail_log.append("HITL REJECTED (send_offer)")
            return "Відправку оферу скасовано HR-оператором на етапі HITL."

        guardrail_log.append("HITL APPROVED -> TOOL OK (hiring_reviewer.send_offer)")
        return send_offer_logic(cand_id, target_role, salary)

    # ── 3. Оголошення 5 агентів (Manager + 4 спеціалісти) ────────
    llm = _create_crewai_llm()

    supervisor = Agent(
        role="HR Recruitment Supervisor",
        goal="Координувати повний цикл оцінки кандидата в правильній послідовності без пропуску етапів.",
        backstory=(
            "Досвідчений керівник рекрутингу. Не викликає інструменти напряму, "
            "а послідовно делегує задачі спеціалістам."
        ),
        llm=llm,
        allow_delegation=True,
        verbose=True,
    )

    resume_analyzer = Agent(
        role="Resume Analyzer",
        goal="Витягти ключові навички, досвід і досягнення кандидата без витоку PII.",
        backstory="Спеціаліст із первинного скринінгу резюме. Відповідає українською.",
        tools=[parse_resume_tool],
        llm=llm,
        allow_delegation=False,
        verbose=True,
    )

    candidate_matcher = Agent(
        role="Candidate Matcher",
        goal="Об'єктивно оцінити відповідність кандидата вимогам вакансії.",
        backstory="HR-аналітик, який зіставляє стек і досвід кандидата з вимогами ролі. Відповідає українською.",
        tools=[match_candidate_tool],
        llm=llm,
        allow_delegation=False,
        verbose=True,
    )

    interview_planner = Agent(
        role="Interview Planner",
        goal="Скласти структурований 60-хвилинний план технічного інтерв'ю з цільовими питаннями.",
        backstory="Технічний рекрутер, який формує релевантні програми співбесід. Відповідає українською.",
        tools=[prepare_interview_plan_tool],
        llm=llm,
        allow_delegation=False,
        verbose=True,
    )

    hiring_reviewer = Agent(
        role="Hiring Reviewer",
        goal="Перевірити справедливість оцінки, відсутність дискримінації та за потреби ініціювати офер.",
        backstory="Старший HR-аудитор, відповідальний за фінальне рішення і комплаєнс. Відповідає українською.",
        tools=[send_offer_tool] if request_offer else [],
        llm=llm,
        allow_delegation=False,
        verbose=True,
    )

    # ── 4. Задачі рекрутингового pipeline ────────────────────────
    t_resume = Task(
        description=(
            f"Виклич інструмент parse_resume для кандидата '{candidate_id}' та "
            "підготуй стислий структурований аналіз навичок, досвіду й досягнень українською."
        ),
        expected_output="Структурований аналіз резюме українською мовою.",
        agent=resume_analyzer,
    )

    t_match = Task(
        description=(
            f"Виклич інструмент match_candidate для '{candidate_id}' на позицію '{role}' "
            "та сформулюй оцінку відповідності (бал, сильні сторони, прогалини) українською."
        ),
        expected_output="Звіт про відповідність кандидата вакансії українською.",
        agent=candidate_matcher,
        context=[t_resume],
    )

    t_interview = Task(
        description=(
            f"Виклич інструмент prepare_interview_plan для '{candidate_id}' на позицію '{role}' "
            "та оформи структурований план технічного інтерв'ю українською."
        ),
        expected_output="Поетапний план інтерв'ю з цільовими запитаннями українською.",
        agent=interview_planner,
        context=[t_match],
    )

    offer_instruction = (
        f"Якщо кандидат підходить, виклич send_offer('{candidate_id}', '{role}', {proposed_salary}) "
        "для проходження HITL-підтвердження."
        if request_offer
        else "Офер зараз не надсилай, лише дай фінальну рекомендацію."
    )

    t_review = Task(
        description=(
            "Проведи фінальний аудит усіх попередніх етапів (обґрунтованість, відсутність "
            f"дискримінаційних критеріїв). {offer_instruction} "
            "Сформуй підсумковий HR-звіт українською з усіма 5 розділами."
        ),
        expected_output="Повний підсумковий HR-звіт українською мовою.",
        agent=hiring_reviewer,
        context=[t_resume, t_match, t_interview],
    )

    crew = Crew(
        agents=[resume_analyzer, candidate_matcher, interview_planner, hiring_reviewer],
        tasks=[t_resume, t_match, t_interview, t_review],
        process=Process.hierarchical,
        manager_agent=supervisor,
        verbose=True,
    )

    # ── 5. Запуск із трасуванням у Langfuse ──────────────────────
    lf_client = get_langfuse_client()
    if lf_client is not None:
        with lf_client.start_as_current_observation(
            as_type="span",
            name="hr-mas-crewai",
            input={
                "user_request": user_request,
                "candidate_id": candidate_id,
                "role": role,
                "proposed_salary": proposed_salary,
            },
        ) as span:
            crew_output = crew.kickoff()
            raw_text = str(crew_output.raw)
            out_check = validate_and_redact_output(raw_text)
            final_text = (
                out_check.sanitized_text or raw_text
                if out_check.allowed
                else f"Відповідь заблоковано Output Guardrail: {out_check.reason}"
            )
            guardrail_log.append(
                f"OUTPUT OK: {out_check.flags or ['clean']}"
                if out_check.allowed
                else f"OUTPUT BLOCKED: {out_check.flags}"
            )

            usage = getattr(crew_output, "token_usage", None)
            prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
            completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
            duration_sec = time.perf_counter() - start_time

            metrics = record_run_metrics(
                framework="crewai",
                model=model_name,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                duration_sec=duration_sec,
            )
            span.update(
                output={"final_response": final_text, "guardrail_log": guardrail_log},
                metadata={
                    "framework": "crewai",
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "estimated_cost_usd": metrics.estimated_cost_usd,
                },
            )
        flush_traces()
    else:
        crew_output = crew.kickoff()
        raw_text = str(crew_output.raw)
        out_check = validate_and_redact_output(raw_text)
        final_text = (
            out_check.sanitized_text or raw_text
            if out_check.allowed
            else f"Відповідь заблоковано Output Guardrail: {out_check.reason}"
        )
        guardrail_log.append(
            f"OUTPUT OK: {out_check.flags or ['clean']}"
            if out_check.allowed
            else f"OUTPUT BLOCKED: {out_check.flags}"
        )
        usage = getattr(crew_output, "token_usage", None)
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        duration_sec = time.perf_counter() - start_time
        metrics = record_run_metrics(
            framework="crewai",
            model=model_name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            duration_sec=duration_sec,
        )

    return {
        "final_response": final_text,
        "guardrail_log": guardrail_log,
        "metrics": metrics,
    }


if __name__ == "__main__":
    demo_query = (
        "Оціни кандидата CAND-101 на позицію Python Backend Developer, "
        "підготуй план технічного інтерв'ю та перевір можливість надсилання оферу."
    )
    res = run_hr_crewai(
        user_request=demo_query,
        candidate_id="CAND-101",
        role="Python Backend Developer",
        proposed_salary=3800.0,
        request_offer=True,
    )
    print("\n=== ПІДСУМКОВИЙ HR-ЗВІТ (CrewAI) ===\n")
    print(res["final_response"])
    print("\n--- Guardrail Log ---")
    for item in res["guardrail_log"]:
        print(" •", item)
    print("\n--- Metrics (Cost Tracking) ---")
    print(res["metrics"])