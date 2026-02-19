from dataclasses import dataclass
from typing import List, Dict, Any, Optional
import duckdb

from src.nlp.invoice_extractor import extract_invoice, as_dict
from src.models.predict import load_model, predict_proba

@dataclass
class DecisionResult:
    decision: str
    confidence: float
    expected_payout: float
    extracted: Dict[str, Any]
    explanation: List[str]

def lookup_policy(con: duckdb.DuckDBPyConnection, policy_id: str) -> Dict[str, Any]:
    q = """SELECT policy_id, tier, coverage_pct, deductible, annual_limit FROM policies WHERE policy_id = ?"""
    row = con.execute(q, [policy_id]).fetchone()
    if not row:
        raise ValueError(f"Unknown policy_id={policy_id}")
    return {"policy_id": row[0], "tier": row[1], "coverage_pct": float(row[2]), "deductible": float(row[3]), "annual_limit": float(row[4])}

def rule_match(con: duckdb.DuckDBPyConnection, tier: str, procedure: Optional[str]) -> int:
    if not procedure:
        return 0
    q = """SELECT covered FROM coverage_rules WHERE tier = ? AND procedure = ?"""
    row = con.execute(q, [tier, procedure]).fetchone()
    return int(row[0]) if row else 0

def compute_payout(claimed_amount: float, coverage_pct: float, deductible: float, annual_limit: float) -> float:
    payout = max(0.0, (claimed_amount - deductible) * coverage_pct)
    return round(min(payout, annual_limit), 2)

class ClaimsDecisionEngine:
    def __init__(self, db_path: str, model_dir: str):
        self.con = duckdb.connect(db_path, read_only=False)
        self.model = load_model(model_dir)
        self.approve_threshold = 0.80
        self.auto_threshold = 0.92

        # Ensure raw views exist (gold builder created views)
        # If user points to db before building, fail loudly.
        for name in ["policies", "coverage_rules"]:
            try:
                self.con.execute(f"SELECT 1 FROM {name} LIMIT 1")
            except Exception as e:
                raise RuntimeError(f"DB missing required table/view '{name}'. Run build_gold_dataset first.") from e

    def decide(self, claim_id: str, policy_id: str, pet_id: str, invoice_text: str, claimed_amount: float) -> DecisionResult:
        extracted = extract_invoice(invoice_text)
        ex = as_dict(extracted)

        policy = lookup_policy(self.con, policy_id)
        tier = policy["tier"]
        procedure = ex.get("procedure")
        diagnosis = ex.get("diagnosis")

        rule_covered = rule_match(self.con, tier, procedure)
        rule_conf = 0.90 if (rule_covered == 1 and procedure is not None) else 0.30

        row = {
            "tier": tier,
            "procedure": procedure or "UNKNOWN",
            "diagnosis": diagnosis or "UNKNOWN",
            "claimed_amount": float(claimed_amount),
            "coverage_pct": float(policy["coverage_pct"]),
            "deductible": float(policy["deductible"]),
            "annual_limit": float(policy["annual_limit"]),
            "rule_covered": int(rule_covered),
        }

        p_approve = predict_proba(self.model, row)
        expected_payout = compute_payout(float(claimed_amount), policy["coverage_pct"], policy["deductible"], policy["annual_limit"])

        explanation = []
        explanation.append(f"Coverage rule match: {procedure} covered={bool(rule_covered)} for policy tier {tier} (rule_confidence={rule_conf:.2f}).")
        explanation.append(f"Model probability approve={p_approve:.2f}; threshold approve={self.approve_threshold:.2f}; auto={self.auto_threshold:.2f}.")
        explanation.append(f"Expected payout computed from coverage_pct={policy['coverage_pct']:.2f} and deductible={policy['deductible']:.0f}.")

        # Decision policy
        if rule_covered == 1 and p_approve >= self.auto_threshold:
            decision = "AUTO_APPROVE"
            confidence = min(0.99, 0.5 * rule_conf + 0.5 * p_approve)
        elif p_approve >= self.approve_threshold:
            decision = "RECOMMEND_APPROVE"
            confidence = p_approve
        elif p_approve <= (1 - self.auto_threshold) and rule_covered == 0:
            decision = "RECOMMEND_DENY"
            confidence = 1 - p_approve
        else:
            decision = "MANUAL_REVIEW"
            confidence = max(1 - abs(p_approve - 0.5) * 2, 0.10)

        return DecisionResult(
            decision=decision,
            confidence=float(round(confidence, 4)),
            expected_payout=float(expected_payout if decision in {"AUTO_APPROVE", "RECOMMEND_APPROVE"} else 0.0),
            extracted=ex,
            explanation=explanation
        )
