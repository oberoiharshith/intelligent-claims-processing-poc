import os
from fastapi import FastAPI
from pydantic import BaseModel, Field
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from starlette.responses import Response

from src.decisioning.engine import ClaimsDecisionEngine
from src.monitoring.logger import log

APP_NAME = "pet-claims-ai-poc"

REQUESTS = Counter("claims_requests_total", "Total claim requests", ["endpoint"])
DECISIONS = Counter("claims_decisions_total", "Total decisions", ["decision"])
LATENCY = Histogram("claims_latency_seconds", "Latency seconds", ["endpoint"])

class SubmitClaimRequest(BaseModel):
    claim_id: str = Field(..., examples=["CLM-NEW-001"])
    policy_id: str = Field(..., examples=["POL-00010"])
    pet_id: str = Field(..., examples=["PET-00010"])
    invoice_text: str
    claimed_amount: float

class DecisionResponse(BaseModel):
    decision: str
    confidence: float
    expected_payout: float
    extracted: dict
    explanation: list[str]

def build_engine() -> ClaimsDecisionEngine:
    db_path = os.getenv("POC_DB_PATH", "data/warehouse.duckdb")
    model_dir = os.getenv("POC_MODEL_DIR", "artifacts/model")
    return ClaimsDecisionEngine(db_path=db_path, model_dir=model_dir)

app = FastAPI(title="Pet Claims AI Automation POC", version="1.0.0")
engine = None

@app.on_event("startup")
def _startup():
    global engine
    engine = build_engine()
    log("startup", app=APP_NAME)

@app.get("/health")
def health():
    REQUESTS.labels(endpoint="/health").inc()
    return {"status": "ok", "app": APP_NAME}

@app.post("/submit-claim", response_model=DecisionResponse)
def submit_claim(req: SubmitClaimRequest):
    REQUESTS.labels(endpoint="/submit-claim").inc()
    with LATENCY.labels(endpoint="/submit-claim").time():
        result = engine.decide(
            claim_id=req.claim_id,
            policy_id=req.policy_id,
            pet_id=req.pet_id,
            invoice_text=req.invoice_text,
            claimed_amount=req.claimed_amount
        )
        DECISIONS.labels(decision=result.decision).inc()
        log("decision", claim_id=req.claim_id, policy_id=req.policy_id, decision=result.decision, confidence=result.confidence)
        return DecisionResponse(
            decision=result.decision,
            confidence=result.confidence,
            expected_payout=result.expected_payout,
            extracted=result.extracted,
            explanation=result.explanation
        )

@app.get("/metrics")
def metrics():
    REQUESTS.labels(endpoint="/metrics").inc()
    data = generate_latest()
    return Response(content=data, media_type=CONTENT_TYPE_LATEST)
