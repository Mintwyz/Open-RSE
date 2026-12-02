"""VirtualMLE trajectory key and portable memory data contracts."""
from typing import Literal
from pydantic import Field
from openrse.contracts import Contract


TRAJECTORY = "virtualmle:trajectory"


class CognitionRule(Contract):
    statement: str = Field(min_length=1)
    conditions: list[str] = Field(min_length=1)
    counterexample: str = Field(min_length=1)
    evidence: list[str] = Field(min_length=1)


class CognitionSummary(Contract):
    format_version: Literal[1] = 1
    source_task: str
    source_protocol: str
    backbone: str
    rules: list[CognitionRule] = Field(default_factory=list)


class TrialReflection(Contract):
    interpretation: str = Field(min_length=1)
    next_action: str = Field(min_length=1)
    limitations: str = Field(min_length=1)
    evidence: list[str] = Field(min_length=1)
