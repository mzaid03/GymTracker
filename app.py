from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
from datetime import datetime

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class RepIn(BaseModel):
    rep_index: int
    start_ts: float
    end_ts: float
    total_ms: float
    rom_deg: float

class SetSummaryIn(BaseModel):
    user_id: str
    exercise: str
    weight: Optional[float] = None
    side: Optional[str] = None
    started_at: datetime
    ended_at: datetime
    reps: List[RepIn]

@app.get("/health")
def health():
    return {"ok": True}

@app.post("/sets")
def save_set(summary: SetSummaryIn):
    print("New set:", summary.dict())
    return {"ok": True, "saved_reps": len(summary.reps)}
