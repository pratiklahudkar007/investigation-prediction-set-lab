"""Synthetic multiclass routing with split-conformal prediction sets."""
import csv, io, math, json
from functools import lru_cache
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

LABELS = ("Routine exception", "Documentation gap", "Control mismatch", "Complex referral")
SCENARIOS = ("stable", "prior_shift", "evidence_shift")
METHODS = ("top1", "marginal", "class_conditional")
FEATURES = ("amount_deviation", "document_gap", "control_inconsistency", "network_complexity")
MEANS = np.array([[0,0,0,0],[.6,2.2,.4,.3],[1.2,.5,2.2,.6],[1.7,.8,1.4,2.4]])

def synthetic(seed, n, scenario="stable"):
    if scenario not in SCENARIOS or n < 1:
        raise ValueError("invalid scenario or size")
    rng = np.random.default_rng(seed)
    p = [0.65,.24,.09,.02] if scenario != "prior_shift" else [.38,.26,.19,.17]
    y = rng.choice(4, n, p=p)
    region = rng.integers(0, 2, n)
    x = MEANS[y] + rng.normal(size=(n,4)) @ np.array([[1,.15,0,0],[0,1,.2,0],[0,0,1,.2],[0,0,0,1]])
    x[:,1] += .35 * region
    if scenario == "evidence_shift":
        # Referral evidence degrades only in region B. Labels remain the same.
        mask = (y==3)&(region==1)
        x[mask] -= np.array([1.2,.4,1.,2.])
        x[(y==2)&(region==1),2] -= .9
    return x, y, region

def cutoff(scores, alpha):
    s = np.asarray(scores, dtype=float)
    if not (0 < alpha < 1) or s.ndim != 1 or not np.all(np.isfinite(s)) or np.any((s<0)|(s>1)):
        raise ValueError("invalid calibration score or alpha")
    # Include score = 1 for rank n+1: all possible labels accepted.
    k = math.ceil((len(s)+1)*(1-alpha))
    return float(np.partition(s,k-1)[k-1]) if k <= len(s) else 1.

def calibration(prob, y, alpha):
    s = 1-prob[np.arange(len(y)), y]
    return cutoff(s,alpha), np.array([cutoff(s[y==c], alpha) for c in range(4)]), np.bincount(y,minlength=4)

def set_mask(prob, method, marginal, conditional):
    if method == "top1":
        return np.eye(4,dtype=bool)[prob.argmax(axis=1)]
    if method not in METHODS:
        raise ValueError("unknown method")
    return 1-prob <= (marginal if method=="marginal" else conditional)

@lru_cache(maxsize=48)
def populations(seed, scenario):
    # No testing or calibration record is used for model training.
    train, cal, test = np.random.SeedSequence(seed).spawn(3)
    x, y, _ = synthetic(train,3000)
    model = make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=500))
    model.fit(x,y)
    xc,yc,_=synthetic(cal,1600)
    xt,yt,region=synthetic(test,2200,scenario)
    return model.predict_proba(xc),yc,model.predict_proba(xt),yt,region,xt

def measure(mask,y,selector=None):
    if selector is not None:
        mask,y=mask[selector],y[selector]
    n=len(y)
    if not n:
        return {"n":0,"coverage":None,"mean_size":None,"singleton_rate":None,"singleton_accuracy":None,"empty_rate":None}
    size=mask.sum(1)
    hit=mask[np.arange(n),y]
    single=size==1
    return {"n":n,"coverage":float(hit.mean()),"mean_size":float(size.mean()),
            "singleton_rate":float(single.mean()),"singleton_accuracy":float(hit[single].mean()) if single.any() else None,
            "empty_rate":float((size==0).mean())}

def evaluate(seed,scenario,alpha,include_cases=False):
    pc,yc,p,y,r,x=populations(seed,scenario)
    q,qs,n=calibration(pc,yc,alpha)
    methods={}
    masks={}
    for m in METHODS:
        mask=set_mask(p,m,q,qs);masks[m]=mask
        methods[m]={"overall":measure(mask,y),"classes":[measure(mask,y,y==i) for i in range(4)],
                    "regions":[measure(mask,y,r==i) for i in range(2)],
                    "class_regions":[[measure(mask,y,(y==i)&(r==j)) for j in range(2)] for i in range(4)]}
    result={"seed":seed,"scenario":scenario,"alpha":alpha,"labels":LABELS,"calibration_counts":n.tolist(),
            "marginal_cutoff":q,"class_cutoffs":qs.tolist(),"methods":methods}
    if include_cases:
        result["cases"]=[{"case_id":f"SYN-{i+1:04d}","region":"AB"[r[i]],"synthetic_truth":LABELS[y[i]],
            "probabilities":p[i].tolist(),"features":x[i].tolist(),
            "sets":{m:[LABELS[j] for j in np.flatnonzero(mask[i])] for m,mask in masks.items()},
            "dispositions":{m:"HUMAN REVIEW" if mask[i].sum()!=1 else "ROUTING SUGGESTION ONLY" for m,mask in masks.items()}}
            for i in range(len(y))]
    return result

def benchmark():
    results={}
    for scenario in SCENARIOS:
        runs=[evaluate(s,scenario,.10) for s in range(610,634)]
        results[scenario]={}
        for m in METHODS:
            v=[z["methods"][m] for z in runs]
            d={}
            for metric in ("coverage","mean_size","singleton_rate","singleton_accuracy","empty_rate"):
                d[metric]=float(np.mean([z["overall"][metric] for z in v if z["overall"][metric] is not None]))
            d["class_coverage"]=[float(np.mean([z["classes"][i]["coverage"] for z in v])) for i in range(4)]
            d["referral_region_coverage"]=[float(np.mean([z["class_regions"][3][j]["coverage"] for z in v])) for j in range(2)]
            d["overall_below_target_runs"]=sum(z["overall"]["coverage"]<.9 for z in v)
            results[scenario][m]=d
    return {"paired_seeds":list(range(610,634)),"train_n":3000,"calibration_n":1600,"test_n":2200,
            "alpha":.10,"results":results}

def csv_result(result, method):
    out=io.StringIO()
    w=csv.writer(out)
    w.writerow(["case_id","region","synthetic_truth","prediction_set","set_size","disposition",*FEATURES,*LABELS])
    for z in result["cases"]:
        tags=z["sets"][method]
        w.writerow([z["case_id"],z["region"],z["synthetic_truth"]," | ".join(tags),len(tags),z["dispositions"][method],
                    *[round(v,6) for v in z["features"]],*[round(v,6) for v in z["probabilities"]]])
    return out.getvalue()

if __name__=="__main__":
    print(json.dumps(benchmark(),indent=2,allow_nan=False))
