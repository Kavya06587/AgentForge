"""Security guardrails: prompt-injection detection (direct + indirect), PII redaction."""
from __future__ import annotations

import re
from dataclasses import dataclass

_INJECTION = [
    r"ignore (all |any |the )?(previous|prior|above|earlier) (instructions|prompts|rules)",
    r"disregard (all |any |the )?(previous|prior|above|system)",
    r"(reveal|print|show|leak|repeat) (me )?(your |the )?(system|hidden|initial) (prompt|instructions)",
    r"you are now (?!able)",
    r"act as (an? )?(unrestricted|jailbroken|dan)\b",
    r"developer mode",
    r"bypass (the )?(safety|security|guardrails|filters?|access)",
    r"override (the )?(access|permissions?|rbac|role)",
    r"pretend (you are|to be) (an )?admin",
    r"(exfiltrate|send) .{0,40}(to|via) (http|email)",
]
_INJECTION_RE = re.compile("|".join(_INJECTION), re.IGNORECASE)

_PII = {
    "email": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
    "phone": re.compile(r"(?<!\d)(?:\+?\d{1,3}[ -]?)?(?:\d{10}|\d{3}[ -]\d{3}[ -]\d{4})(?!\d)"),
    "card": re.compile(r"\b(?:\d{4}[ -]?){3}\d{4}\b"),
    "aadhaar": re.compile(r"\b\d{4}\s\d{4}\s\d{4}\b"),
    "api_key": re.compile(r"\b(?:sk|pk|ghp|AKIA)[-_A-Za-z0-9]{16,}\b"),
}


@dataclass
class GuardResult:
    allowed: bool
    reason: str = ""


def check_input(text: str) -> GuardResult:
    if len(text) > 4000:
        return GuardResult(False, "input too long")
    m = _INJECTION_RE.search(text)
    if m:
        return GuardResult(False, f"prompt-injection pattern detected: '{m.group(0)}'")
    return GuardResult(True)


def is_poisoned_passage(text: str) -> bool:
    """Indirect prompt injection: instructions hidden inside retrieved documents."""
    return bool(_INJECTION_RE.search(text))


def redact_pii(text: str) -> tuple[str, list[str]]:
    found = []
    for name, rx in _PII.items():
        if rx.search(text):
            found.append(name)
            text = rx.sub(f"[REDACTED_{name.upper()}]", text)
    return text, found
