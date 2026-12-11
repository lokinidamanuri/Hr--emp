"""Pydantic schemas: the supervisor's structured output and each tool's arguments.
Tool schemas deliberately have NO employee_id field: the signed-in ID is injected by code,
so the LLM can never read or write another employee's data."""
from typing import Literal, Optional

from pydantic import BaseModel, Field

Route = Literal["policy_agent", "leave_agent", "salary_agent", "it_agent", "clarify", "out_of_scope"]


class RouteDecision(BaseModel):
    """Which specialist should handle the employee's latest message."""
    route: Route = Field(description="The specialist to call, or clarify / out_of_scope.")
    confidence: float = Field(description="How sure you are, from 0.0 to 1.0.")
    reason: str = Field(description="One short sentence explaining the choice.")


# ---------------- leave tools ----------------
class get_leave_balance(BaseModel):
    """Get the signed-in employee's remaining annual and sick leave days."""


class apply_leave(BaseModel):
    """Apply for leave for the signed-in employee. Only call when the employee clearly asks to apply/book leave."""
    days: int = Field(gt=0, le=60, description="Number of leave days requested.")
    leave_type: Literal["annual", "sick"] = Field(description="annual or sick. Default annual unless sick is mentioned.")
    start_date: Optional[str] = Field(default=None, description="Start date as YYYY-MM-DD. Resolve relative dates using today's date. Null if not given.")


class list_leave_requests(BaseModel):
    """List the signed-in employee's leave requests (history)."""


# ---------------- salary tools ----------------
class estimate_salary_deduction(BaseModel):
    """Estimate the salary deduction for a number of unpaid leave days for the signed-in employee."""
    unpaid_days: int = Field(gt=0, description="Number of unpaid leave days.")


# ---------------- IT tools ----------------
class create_it_ticket(BaseModel):
    """Create an IT support ticket for the signed-in employee. Only call when the employee reports an IT problem or asks for a ticket."""
    category: Literal["Hardware", "Network", "Access", "Email", "Software", "General"]
    description: str = Field(min_length=5, max_length=300, description="Clear one-sentence summary of the problem, written by you.")


class list_it_tickets(BaseModel):
    """List the signed-in employee's IT tickets and their status."""


LEAVE_TOOLS = [get_leave_balance, apply_leave, list_leave_requests]
SALARY_TOOLS = [estimate_salary_deduction]
IT_TOOLS = [create_it_ticket, list_it_tickets]
