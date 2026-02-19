import re
from dataclasses import dataclass
from typing import Optional, Dict, Any

@dataclass
class ExtractedInvoice:
    procedure: Optional[str]
    diagnosis: Optional[str]
    invoice_total: Optional[float]
    service_date: Optional[str]

_PROC_RE = re.compile(r"Procedure\s*:\s*([A-Z_]+)", re.IGNORECASE)
_DIAG_RE = re.compile(r"Diagnosis\s*:\s*([A-Z_]+)", re.IGNORECASE)
_TOTAL_RE = re.compile(r"(Total|Amount)\s*:\s*\$?([0-9]+(?:\.[0-9]{1,2})?)", re.IGNORECASE)
_DATE_RE = re.compile(r"Date\s*:\s*([0-9]{4}-[0-9]{2}-[0-9]{2})", re.IGNORECASE)

def extract_invoice(text: str) -> ExtractedInvoice:
    proc = _match_group(_PROC_RE, text, 1)
    diag = _match_group(_DIAG_RE, text, 1)
    total_str = _match_group(_TOTAL_RE, text, 2)
    date = _match_group(_DATE_RE, text, 1)
    total = float(total_str) if total_str is not None else None
    return ExtractedInvoice(
        procedure=proc.upper() if proc else None,
        diagnosis=diag.upper() if diag else None,
        invoice_total=total,
        service_date=date
    )

def as_dict(x: ExtractedInvoice) -> Dict[str, Any]:
    return {
        "procedure": x.procedure,
        "diagnosis": x.diagnosis,
        "invoice_total": x.invoice_total,
        "service_date": x.service_date
    }

def _match_group(pattern: re.Pattern, text: str, group: int) -> Optional[str]:
    m = pattern.search(text or "")
    if not m:
        return None
    return m.group(group).strip()
