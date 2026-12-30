import unittest, json, csv, io
import numpy as np
from fastapi.testclient import TestClient
from prediction_sets import cutoff,calibration,set_mask,synthetic,populations,measure,evaluate,csv_result,benchmark,LABELS
from app import app

class MathTests(unittest.TestCase):
    def test_order_statistic(self): self.assertAlmostEqual(cutoff([.1,.2,.3,.4],.4),.3)
    def test_n_plus_one(self): self.assertEqual(cutoff([.1,.2],.1),1)
    def test_no_class_support(self): self.assertEqual(cutoff([],.1),1)
    def test_bad_alpha(self):
        for a in [0,1,-.1]:
            with self.assertRaises(ValueError): cutoff([.3],a)
    def test_bad_score(self):
        for a in [[float("nan")],[-.1],[1.1]]:
            with self.assertRaises(ValueError): cutoff(a,.1)
    def test_tie_included(self): self.assertTrue(set_mask(np.array([[.75,.1,.1,.05]]),"marginal",.25,np.zeros(4))[0,0])
    def test_top1(self): self.assertEqual(set_mask(np.array([[.1,.2,.6,.1]]),"top1",0,np.zeros(4)).tolist(),[[False,False,True,False]])
    def test_class_thresholds(self):
        p=np.array([[.8,.1,.05,.05],[.2,.7,.05,.05]])
        q,qs,n=calibration(p,np.array([0,1]),.6)
        self.assertAlmostEqual(q,.3);self.assertEqual(n.tolist(),[1,1,0,0]);self.assertEqual(qs[2],1)
    def test_empty(self):
        v=measure(np.zeros((2,4),bool),np.array([1,2])); self.assertEqual(v["empty_rate"],1);self.assertIsNone(v["singleton_accuracy"])
    def test_absent_group(self): self.assertIsNone(measure(np.zeros((0,4),bool),np.array([],int))["coverage"])
    def test_one_and_multi(self):
        v=measure(np.array([[1,0,0,0],[0,1,1,0]],bool),np.array([1,2]));self.assertEqual(v["coverage"],.5);self.assertEqual(v["mean_size"],1.5);self.assertEqual(v["singleton_accuracy"],0)
    def test_bad_scenario(self):
        with self.assertRaises(ValueError): synthetic(1,100,"bad")
    def test_frozen_calibration(self):
        a=populations(610,"stable");b=populations(610,"evidence_shift")
        np.testing.assert_array_equal(a[0],b[0]);np.testing.assert_array_equal(a[1],b[1]);np.testing.assert_array_equal(a[3],b[3]);self.assertFalse(np.array_equal(a[2],b[2]))
    def test_holdout_sizes(self):
        v=evaluate(610,"stable",.1);self.assertEqual(sum(v["calibration_counts"]),1600);self.assertEqual(sum(x["n"] for x in v["methods"]["marginal"]["classes"]),2200)
    def test_replay(self): self.assertEqual(evaluate(610,"stable",.1),evaluate(610,"stable",.1))
    def test_review_routing(self):
        for c in evaluate(610,"stable",.1,True)["cases"]:
            for m,s in c["sets"].items(): self.assertEqual(c["dispositions"][m],"HUMAN REVIEW" if len(s)!=1 else "ROUTING SUGGESTION ONLY")
    def test_benchmark_reproducible(self):
        with open("benchmark.json") as f: self.assertEqual(json.load(f),benchmark())

class ApiTests(unittest.TestCase):
    def setUp(self):self.c=TestClient(app)
    def test_static(self):
        for p in ["/","/style.css","/ui.js","/api/benchmark"]:self.assertEqual(self.c.get(p).status_code,200)
    def test_invalid(self):
        for q in ["alpha=0","scenario=invalid","seed=-1","limit=101","method=bad"]:self.assertEqual(self.c.get("/api/evaluation?"+q).status_code,422)
    def test_pagination(self):
        a=self.c.get("/api/evaluation?limit=3").json();b=self.c.get("/api/evaluation?limit=3&offset=3").json();self.assertEqual(len(a["cases"]),3);self.assertNotEqual(a["cases"][0]["case_id"],b["cases"][0]["case_id"]);self.assertEqual(a["total_cases"],2200)
    def test_review_filter(self):
        a=self.c.get("/api/evaluation?only_review=true&method=class_conditional").json();self.assertGreater(a["total_cases"],0);self.assertTrue(all(len(c["sets"]["class_conditional"])!=1 for c in a["cases"]))
        self.assertEqual(self.c.get("/api/evaluation?only_review=true&method=top1").json()["total_cases"],0)
    def test_csv(self):
        r=self.c.get("/api/export?scenario=evidence_shift&method=marginal");self.assertEqual(r.status_code,200);rows=list(csv.DictReader(io.StringIO(r.text)));self.assertEqual(len(rows),2200);self.assertEqual(rows[0]["case_id"],"SYN-0001");self.assertIn("synthetic_truth",rows[0])
if __name__=="__main__": unittest.main()
