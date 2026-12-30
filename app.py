from pathlib import Path
from typing import Literal
from fastapi import FastAPI, Query, HTTPException
from fastapi.responses import FileResponse, Response
from prediction_sets import evaluate, csv_result, LABELS

ROOT=Path(__file__).parent
app=FastAPI(title="Investigation Prediction Set Lab",version="1.0")
Scenario=Literal["stable","prior_shift","evidence_shift"]
Method=Literal["top1","marginal","class_conditional"]

@app.get("/")
def home(): return FileResponse(ROOT/"index.html")
@app.get("/style.css")
def css(): return FileResponse(ROOT/"style.css",media_type="text/css")
@app.get("/ui.js")
def js(): return FileResponse(ROOT/"ui.js",media_type="text/javascript")
@app.get("/api/benchmark")
def benchmark(): return FileResponse(ROOT/"benchmark.json",media_type="application/json")
@app.get("/api/evaluation")
def evaluation(seed:int=Query(610,ge=0,le=999999), scenario:Scenario="stable",
               alpha:float=Query(.10,ge=.02,le=.30), only_review:bool=False, method:Method="class_conditional",
               offset:int=Query(0,ge=0,le=2200),limit:int=Query(25,ge=1,le=100)):
    z=evaluate(seed,scenario,alpha,True)
    cases=z.pop("cases")
    if only_review: cases=[c for c in cases if len(c["sets"][method])!=1]
    z.update(total_cases=len(cases),cases=cases[offset:offset+limit],offset=offset,limit=limit)
    return z

@app.get("/api/export")
def export(seed:int=Query(610,ge=0,le=999999),scenario:Scenario="stable",
           alpha:float=Query(.10,ge=.02,le=.30),method:Method="class_conditional"):
    return Response(csv_result(evaluate(seed,scenario,alpha,True),method),media_type="text/csv",
                    headers={"Content-Disposition":"attachment; filename=synthetic-routing-evidence.csv"})
