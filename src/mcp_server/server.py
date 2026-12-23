"""
FastMCP-сервер для HR Assistant MAS.

Запуск напряму:
    python -m src.mcp_server.server

Перевірка через MCP Inspector:
    npx @modelcontextprotocol/inspector python -m src.mcp_server.server
"""

from mcp.server.fastmcp import FastMCP

from src.mcp_server.logic import (
    get_hr_info_logic,
    match_candidate_logic,
    parse_resume_logic,
    prepare_interview_plan_logic,
    send_offer_logic,
)

mcp = FastMCP("hr_recruitment_assistant")


@mcp.tool()
def parse_resume(candidate_id: str) -> str:
    """Розібрати резюме кандидата та повернути структурований JSON-профіль.

    Args:
        candidate_id: Унікальний ідентифікатор кандидата (наприклад, 'CAND-101').

    Returns:
        JSON-рядок із навичками, досвідом, досягненнями та описом кандидата.
    """
    return parse_resume_logic(candidate_id)


@mcp.tool()
def match_candidate(candidate_id: str, role: str) -> str:
    """Оцінити відповідність кандидата вимогам вакансії.

    Args:
        candidate_id: Ідентифікатор кандидата (наприклад, 'CAND-101').
        role: Назва вакансії (наприклад, 'Python Backend Developer').

    Returns:
        JSON-рядок із балом відповідності, збігом навичок та рекомендацією.
    """
    return match_candidate_logic(candidate_id, role)


@mcp.tool()
def prepare_interview_plan(candidate_id: str, role: str) -> str:
    """Підготувати структурований план технічного інтерв'ю для кандидата.

    Args:
        candidate_id: Ідентифікатор кандидата (наприклад, 'CAND-101').
        role: Назва вакансії (наприклад, 'Python Backend Developer').

    Returns:
        JSON-рядок з етапами інтерв'ю та цільовими запитаннями.
    """
    return prepare_interview_plan_logic(candidate_id, role)


@mcp.tool()
def send_offer(candidate_id: str, role: str, salary: float) -> str:
    """Надіслати офер кандидату (РИЗИКОВИЙ ІНСТРУМЕНТ — потребує HITL!).

    Args:
        candidate_id: Ідентифікатор кандидата (наприклад, 'CAND-101').
        role: Назва вакансії (наприклад, 'Python Backend Developer').
        salary: Запропонована зарплата в USD у межах бюджету вакансії.

    Returns:
        JSON-рядок із підтвердженням відправки оферу або описом помилки.
    """
    return send_offer_logic(candidate_id, role, salary)


@mcp.resource("hr://info")
def hr_info() -> str:
    """Довідкова інформація про HR MCP-сервер, доступні вакансії та правила відбору."""
    return get_hr_info_logic()


if __name__ == "__main__":
    mcp.run(transport="stdio")