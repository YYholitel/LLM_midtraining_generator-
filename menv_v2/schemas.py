"""Standard dataclass schemas and JSONL serialization protocol for MENV-v2."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Type, TypeVar, Union

VERIFIER_VERSION = "verifier_v1.0"
GENERATOR_VERSION = "menv_v2_gen_1.0"

T = TypeVar("T", "ProblemSpec", "VerificationRecord")


class ParseMode(str, Enum):
    STRICT = "strict"
    FALLBACK_WARN = "fallback_warn"
    TRUNCATED = "truncated"
    FAIL = "fail"


class OutcomeGrade(str, Enum):
    EQUIV = "EQUIV"
    PARTIAL = "PARTIAL"
    EXTRA = "EXTRA"
    EMPTY = "EMPTY"
    WRONG = "WRONG"
    FORMAT_FAIL = "FORMAT_FAIL"
    TRUNCATED = "TRUNCATED"


class GateStatus(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    NOT_FOUND = "NOT_FOUND"


class Decision(str, Enum):
    """Compatibility labels for historical diagnostics."""
    STRONG_ACCEPT = "STRONG_ACCEPT"
    SOFT_ACCEPT = "SOFT_ACCEPT"
    PROCESS_REJECT = "PROCESS_REJECT"
    MATH_REJECT = "MATH_REJECT"
    INFRA_REJECT = "INFRA_REJECT"


VALID_ANSWER_TYPES = {"set", "integral", "expr"}
VALID_GATE_TYPES = {"pre_constraint", "intermediate_equiv"}
VALID_PARSE_MODES = {m.value for m in ParseMode}
VALID_OUTCOME_GRADES = {g.value for g in OutcomeGrade}
VALID_GATE_STATUSES = {s.value for s in GateStatus}
class RejectTag(str, Enum):
    NONE = "NONE"
    PROCESS_FAIL = "PROCESS_FAIL"
    MATH_FAIL = "MATH_FAIL"
    INFRA_FAIL = "INFRA_FAIL"


@dataclass
class ProblemSpec:
    """Canonical specification of a deterministic math problem."""

    problem_id: str
    family: str
    template_hash: str
    prompt: str
    gold_answer: Dict[str, Any]
    node_gates: List[Dict[str, Any]]
    certificate: Dict[str, Any]
    provenance: Dict[str, Any]

    def __post_init__(self) -> None:
        ans_type = self.gold_answer.get("type")
        if ans_type not in VALID_ANSWER_TYPES:
            raise ValueError(
                f"Invalid gold_answer.type={ans_type!r}; expected one of {VALID_ANSWER_TYPES}"
            )
        if ans_type == "integral" and not self.gold_answer.get("integrand"):
            raise ValueError("gold_answer of type 'integral' requires 'integrand'")
        if ans_type in {"set", "expr"} and "exprs" not in self.gold_answer:
            raise ValueError(f"gold_answer of type {ans_type!r} requires 'exprs'")

        for gate in self.node_gates:
            gtype = gate.get("type")
            if gtype not in VALID_GATE_TYPES:
                raise ValueError(
                    f"Invalid node gate type={gtype!r}; expected one of {VALID_GATE_TYPES}"
                )
            for req_key in ("gate_id", "type", "desc", "spec"):
                if req_key not in gate:
                    raise ValueError(f"Node gate missing required key {req_key!r}")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ProblemSpec":
        return cls(
            problem_id=data["problem_id"],
            family=data["family"],
            template_hash=data["template_hash"],
            prompt=data["prompt"],
            gold_answer=dict(data["gold_answer"]),
            node_gates=[dict(g) for g in data["node_gates"]],
            certificate=dict(data["certificate"]),
            provenance=dict(data["provenance"]),
        )

    @classmethod
    def from_json(cls, line: str) -> "ProblemSpec":
        return cls.from_dict(json.loads(line))


@dataclass
class VerificationRecord:
    """Structured verification output with full provenance and error detail."""

    problem_id: str
    model_ckpt: str
    seed: int
    max_tokens: int
    gen_tokens: int
    stop_reason: str
    parse_mode: str
    extracted_ans: Optional[str]
    outcome_grade: str
    gate_results: Dict[str, str]
    is_outcome_correct: bool
    is_process_faithful: bool
    error_detail: Optional[Dict[str, Any]] = None
    verifier_version: str = field(default=VERIFIER_VERSION)
    accept: bool = field(init=False)
    reject_tag: str = field(init=False)
    has_not_found_gate: bool = field(init=False)

    def __post_init__(self) -> None:
        if self.parse_mode not in VALID_PARSE_MODES:
            raise ValueError(
                f"Invalid parse_mode={self.parse_mode!r}; expected one of {VALID_PARSE_MODES}"
            )
        if self.outcome_grade not in VALID_OUTCOME_GRADES:
            raise ValueError(
                f"Invalid outcome_grade={self.outcome_grade!r}; expected one of {VALID_OUTCOME_GRADES}"
            )
        for gid, status in self.gate_results.items():
            if status not in VALID_GATE_STATUSES:
                raise ValueError(
                    f"Invalid gate status for {gid!r}: {status!r}; expected one of {VALID_GATE_STATUSES}"
                )
        self.has_not_found_gate = GateStatus.NOT_FOUND.value in self.gate_results.values()
        if self.outcome_grade == OutcomeGrade.EQUIV.value:
            self.accept = GateStatus.FAIL.value not in self.gate_results.values()
            self.reject_tag = (RejectTag.NONE if self.accept else RejectTag.PROCESS_FAIL).value
        else:
            self.accept = False
            self.reject_tag = (
                RejectTag.INFRA_FAIL if self.outcome_grade in {OutcomeGrade.FORMAT_FAIL.value, OutcomeGrade.TRUNCATED.value}
                else RejectTag.MATH_FAIL
            ).value

    @property
    def is_soft_accept(self) -> bool:
        return self.accept and self.has_not_found_gate

    @property
    def decision(self) -> str:
        """Historical diagnostic for older scripts. The wire format uses accept/reject_tag."""
        if self.accept:
            return (Decision.SOFT_ACCEPT if self.has_not_found_gate else Decision.STRONG_ACCEPT).value
        return {
            RejectTag.PROCESS_FAIL.value: Decision.PROCESS_REJECT.value,
            RejectTag.MATH_FAIL.value: Decision.MATH_REJECT.value,
            RejectTag.INFRA_FAIL.value: Decision.INFRA_REJECT.value,
        }[self.reject_tag]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "VerificationRecord":
        return cls(
            problem_id=data["problem_id"],
            model_ckpt=data["model_ckpt"],
            seed=int(data["seed"]),
            max_tokens=int(data["max_tokens"]),
            gen_tokens=int(data["gen_tokens"]),
            stop_reason=data["stop_reason"],
            parse_mode=data["parse_mode"],
            extracted_ans=data.get("extracted_ans"),
            outcome_grade=data["outcome_grade"],
            gate_results=dict(data.get("gate_results", {})),
            is_outcome_correct=bool(data["is_outcome_correct"]),
            is_process_faithful=bool(data["is_process_faithful"]),
            error_detail=data.get("error_detail"),
            verifier_version=data.get("verifier_version", VERIFIER_VERSION),
        )

    @classmethod
    def from_json(cls, line: str) -> "VerificationRecord":
        return cls.from_dict(json.loads(line))


def write_jsonl(
    items: Iterable[Union[ProblemSpec, VerificationRecord, Dict[str, Any]]],
    path: Union[str, Path],
) -> Path:
    """Write dataclasses or dicts to a UTF-8 JSONL file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        for item in items:
            if hasattr(item, "to_dict"):
                payload = item.to_dict()
            else:
                payload = item
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
    return out_path


def read_jsonl(
    path: Union[str, Path],
    cls: Optional[Type[T]] = None,
) -> List[Any]:
    """Read a UTF-8 JSONL file into dicts or a target schema dataclass."""
    in_path = Path(path)
    results: List[Any] = []
    with in_path.open("r", encoding="utf-8") as f:
        for lineno, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if cls is not None:
                    results.append(cls.from_dict(obj))
                else:
                    results.append(obj)
            except Exception as exc:
                raise ValueError(
                    f"Failed to parse JSONL {in_path} at line {lineno}: {exc}"
                ) from exc
    return results
