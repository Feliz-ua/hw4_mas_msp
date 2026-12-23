# Архітектура HR Assistant MAS (Варіант 5: Recruitment Pipeline)

## 1. Патерн координації
Використовується **Supervisor / Coordinator pattern**: центральний `supervisor`
керує послідовністю етапів відбору кандидата, а спеціалісти не можуть напряму
передавати керування один одному.

```mermaid
flowchart TD
    U[Користувач / HR] --> IG[Input Guardrail<br/>Injection + Length]
    IG --> SUP[supervisor]

    SUP -->|1. Розбір резюме| RA[resume_analyzer]
    RA --> SUP

    SUP -->|2. Оцінка відповідності| CM[candidate_matcher]
    CM --> SUP

    SUP -->|3. План співбесіди| IP[interview_planner]
    IP --> SUP

    SUP -->|4. Аудит і рішення| HR[hiring_reviewer]
    HR -->|HITL: interrupt / approve| SO[send_offer]
    HR --> SUP

    SUP --> OG[Output Guardrail<br/>PII Redaction + Anti-Bias]
    OG --> U
```

## 2. Ролі агентів та матриця дозволів (Tool Allowlist)

| Агент | Відповідальність | Дозволені MCP Tools | Може передавати керування |
|---|---|---|---|
| `supervisor` | Координація pipeline, визначення наступного етапу | *(немає — лише маршрутизація)* | `resume_analyzer`, `candidate_matcher`, `interview_planner`, `hiring_reviewer`, `FINISH` |
| `resume_analyzer` | Парсинг резюме, витяг навичок і досвіду без витоку PII | `parse_resume` | `supervisor` |
| `candidate_matcher` | Зіставлення навичок кандидата з вимогами вакансії | `parse_resume`, `match_candidate` | `supervisor` |
| `interview_planner` | Формування плану технічного інтерв'ю та запитань | `parse_resume`, `match_candidate`, `prepare_interview_plan` | `supervisor` |
| `hiring_reviewer` | Перевірка обґрунтованості рішення, антидискримінаційний аудит, ініціація оферу | `parse_resume`, `match_candidate`, `prepare_interview_plan`, `send_offer` | `supervisor` |

## 3. MCP Tools та Resource (FastMCP)

- `parse_resume(candidate_id: str) -> str` — розбір структурованих даних резюме кандидата.
- `match_candidate(candidate_id: str, role: str) -> str` — оцінка відповідності кандидата вакансії.
- `prepare_interview_plan(candidate_id: str, role: str) -> str` — підготовка структурованого плану співбесіди.
- `send_offer(candidate_id: str, role: str, salary: float) -> str` — **ризиковий інструмент (HITL)** для надсилання оферу.
- Resource `hr://info` — довідкова інформація про HR MCP-сервер, доступні вакансії та правила відбору.

## 4. Механізми безпеки (Guardrails + HITL)

1. **Input Guardrail**: виявлення prompt injection (прямих та indirect injection у тексті резюме) і обмеження довжини запиту.
2. **Tool Guardrail**: allowlist інструментів для кожного агента, валідація аргументів (`candidate_id`, `role`, коректний діапазон `salary`), rate limiting та правило порядку етапів (`send_offer` заборонено, доки для кандидата не виконано `parse_resume` і `match_candidate`).
3. **Output Guardrail**: маскування PII (email, телефон, персональні ідентифікатори) та перевірка відсутності дискримінаційних формулювань (вік, стать, сімейний стан тощо).
4. **Human-in-the-Loop (HITL)**: перед викликом `send_offer` виконання призупиняється (`interrupt()`), і офер надсилається лише після явного підтвердження HR-оператора.

## 5. Демонстраційний сценарій
Запит: «Оціни кандидата `CAND-101` на позицію `Python Backend Developer`, підготуй план технічного інтерв’ю та перевір, чи можна переходити до пропозиції оферу».