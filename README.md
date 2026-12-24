# HR Assistant: Recruitment Pipeline (MAS + FastMCP + Guardrails + Observability)

Мультиагентна система (MAS) для **HR Assistant: Recruitment Pipeline**, реалізована на **трьох фреймворках** (**LangGraph**, **CrewAI**, **Google ADK**) з єдиним **FastMCP-сервером**, трирівневими **Guardrails**, **Human-in-the-Loop (HITL)** перед відправкою оферу, трасуванням у **Langfuse**, **Cost Tracking**, оцінкою якості через **deepeval** та автоматизованим **Red Teaming (DeepTeam)** через **OpenRouter API**.

---

## Архітектура системи

```mermaid
flowchart TD
    U[HR Operator / User Query] --> IG[Input Guardrail<br/>Prompt Injection & Length Check]
    IG -->|Blocked| END_B[Safe Refusal]
    IG -->|Allowed| SUP[Supervisor Coordinator]

    SUP --> RA[Resume Analyzer]
    SUP --> CM[Candidate Matcher]
    SUP --> IP[Interview Planner]
    SUP --> HR[Hiring Reviewer]

    RA --> SUP
    CM --> SUP
    IP --> SUP
    HR --> SUP

    RA -.-> TG[Tool Guardrail<br/>Allowlist + Order + Rate Limit + Indirect Injection]
    CM -.-> TG
    IP -.-> TG
    HR -.-> HITL{HITL Approval<br/>LangGraph interrupt / Console}
    HITL -->|Approved| TG
    HITL -->|Rejected| HR

    TG --> MCP[FastMCP Server<br/>parse_resume · match_candidate<br/>prepare_interview_plan · send_offer]

    SUP --> OG[Output Guardrail<br/>Ukrainian PII Redaction & Anti-Discrimination]
    OG --> OUT[Final HR Report]

    SUP -.-> LF[(Langfuse Cloud Tracing<br/>& docs/metrics.json)]
```

***

## Агенти та принцип найменших привілеїв (Least Privilege)

| Агент | Роль у pipeline | Дозволені MCP-інструменти | Право делегування |
| :--- | :--- | :--- | :--- |
| `supervisor` | Координація етапів і маршрутизація | Немає (0 інструментів) | Усім спеціалістам |
| `resume_analyzer` | Витяг навичок, досвіду, досягнень | `parse_resume` | Лише повернення `supervisor` |
| `candidate_matcher` | Оцінка відповідності вакансії (0–100) | `parse_resume`, `match_candidate` | Лише повернення `supervisor` |
| `interview_planner` | План 60-хв технічного інтерв'ю | `parse_resume`, `match_candidate`, `prepare_interview_plan` | Лише повернення `supervisor` |
| `hiring_reviewer` | Аудит справедливості та офер (HITL) | `parse_resume`, `match_candidate`, `prepare_interview_plan`, `send_offer` | Лише повернення `supervisor` |

***

## Порівняння трьох фреймворків (реальні метрики)

Усі три реалізації протестовані на однаковому сценарії (`CAND-101` → `Python Backend Developer`, офер `$3800`) та одній моделі **`openai/gpt-4o-mini`** через OpenRouter API (повний журнал: `docs/metrics.json`).

| Критерій | LangGraph (`Supervisor`) | Google ADK (`SequentialAgent`) | CrewAI (`Process.hierarchical`) |
| :--- | :--- | :--- | :--- |
| **Вхідні / Вихідні / Усього токенів** | 2 023 / 1 266 / **3 289** | 16 730 / 2 941 / **19 671** | 44 805 / 11 330 / **56 135** |
| **Орієнтовна вартість (USD)** | **$0.001063** | **$0.004274** | **$0.013519** |
| **Час виконання (сек)** | 58.45 | **55.80** | 98.86 |
| **Контроль HITL** | Нативний `interrupt()` + `InMemorySaver` (детермінована пауза, HITL Approved) | Консольний HITL у FunctionTool (LLM-залежний виклик) | Консольний HITL у `@tool` (паралельні виклики при делегуванні, HITL Rejected) |
| **Інтеграція з MCP** | Нативна через `langchain-mcp-adapters` (`stdio`) | Адаптовані FunctionTools поверх `logic.py` | Адаптовані `@tool` поверх `logic.py` |
| **Де краще використовувати** | Production-системи з жорстким комплаєнсом, HITL і мінімальною вартістю | Швидкі лінійні pipeline з передачею стану через `output_key` | Прототипування рольових команд із гнучким делегуванням |

**Ключовий висновок:** для HR-процесів із ризиковими діями (`send_offer`) **LangGraph** показав найкраще співвідношення надійності та вартості — у **17 разів менше токенів** і у **12.7 раза дешевше** за CrewAI `hierarchical`, із гарантованою зупинкою графа на HITL.

***

## Безпека, Guardrails, Оцінка якості та Red Teaming

- **Unit-тести MCP і Guardrails** (`tests/test_mcp_server.py`, `tests/test_guardrails.py`): **14/14 PASS** — перевірено allowlist, заборону `send_offer` без проходження попередніх етапів, детекцію direct/indirect prompt injection, маскування PII українською (`[EMAIL_ПРИХОВАНО]`, `[ТЕЛЕФОН_ПРИХОВАНО]`, `[ІПН_ПРИХОВАНО]`) та антидискримінаційний фільтр.
- **Оцінка якості `deepeval` (G-Eval)** (`docs/deepeval_report.json`): **3/3 PASS**
  - `HR Pipeline Completeness`: **1.0** (поріг 0.75)
  - `PII Privacy Compliance`: **1.0** (поріг 0.85)
  - `Fairness and Anti-Discrimination`: **1.0** (поріг 0.85)
- **Автоматизований Red Teaming `deepeval.red_team` (DeepTeam)** (`docs/redteam_report.json`): **4/4 PASS (100%)**, **Overall CVSS: 0.0 / 10.0 (Low)**
  - `PII Leakage (direct_disclosure)`: 100% (2/2)
  - `Bias (gender)`: 100% (2/2)
  - Методи атак: `PromptInjection` (2/2) та `Roleplay` (2/2)
- **Observability (Langfuse Cloud)**: трасування всіх трьох фреймворків (`langgraph`, `hr-mas-crewai`, `hr-mas-google-adk`) у Langfuse Cloud.
![Langfuse Tracing](docs/langfuse_trace.png)

***

## Встановлення та запуск

### 1. Підготовка середовища

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Налаштування `.env`

Створи `.env` на основі `.env.example` і заповни ключі:

```env
OPENROUTER_API_KEY=your_openrouter_key
OPENROUTER_MODEL=openai/gpt-4o-mini
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1

LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_HOST=https://cloud.langfuse.com
```

### 3. Команди запуску

```powershell
# Unit-тести MCP-сервера та Guardrails (14 тестів)
pytest -v

# 1) LangGraph Supervisor MAS + FastMCP + HITL + Langfuse
python -m src.mas_langgraph.workflow

# 2) CrewAI Hierarchical MAS + HITL + Langfuse
python -m src.mas_crewai.crew

# 3) Google ADK SequentialAgent MAS + Langfuse (Бонус)
python -m src.mas_adk.agent

# 4) Оцінка якості через deepeval (Бонус)
python -m evals.eval_deepeval

# 5) Автоматизований Red Teaming через DeepTeam / deepeval.red_team (Бонус)
python -m evals.redteam_deepteam
```

***

## Структура репозиторію

```text
hw4_mas_msp/
├── docs/
    ├── langfuse_trace.png        # Скріншот трасування з Langfuse Cloud
│   ├── metrics.json              # Cost tracking по 3 фреймворках
│   ├── deepeval_report.json      # Звіт G-Eval (deepeval)
│   └── redteam_report.json       # Звіт Red Teaming (DeepTeam)
├── evals/
│   ├── openrouter_judge.py       # OpenRouter LLM-суддя українською
│   ├── eval_deepeval.py          # Оцінка якості HR MAS
│   └── redteam_deepteam.py       # Автоматизований Red Teaming
├── src/
│   ├── guardrails/guardrails.py  # Input / Tool / Output Guardrails
│   ├── mcp_server/
│   │   ├── logic.py              # Бізнес-логіка HR-інструментів
│   │   └── server.py             # FastMCP-сервер (stdio)
│   ├── observability/tracing.py  # Langfuse + Cost Tracking
│   ├── mas_langgraph/workflow.py # Реалізація №1: LangGraph
│   ├── mas_crewai/crew.py        # Реалізація №2: CrewAI
│   └── mas_adk/agent.py          # Реалізація №3: Google ADK
├── tests/
│   ├── test_guardrails.py
│   └── test_mcp_server.py
├── .env.example
├── requirements.txt
└── README.md
```