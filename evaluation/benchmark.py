"""Sequential HTTP multipart benchmark. Warmups excluded. Run server first."""
import argparse, csv, json, statistics, time
from pathlib import Path
import httpx
import numpy as np

def summarize(rows):
    fields=("preprocessing_ms","inference_ms","search_ms","api_handler_ms","http_ms")
    out={}
    for direction in ("Optical → SAR","SAR → Optical"):
        subset=[r for r in rows if r["direction"]==direction]
        out[direction]={"queries":len(subset),"unique_queries":len({r["patch_id"] for r in subset})}
        for key in fields:
            a=np.array([r[key] for r in subset])
            out[direction][key]={"mean":float(a.mean()),"median":float(np.median(a)),"p95":float(np.percentile(a,95)),"std_population":float(a.std())}
        # Retrieval correctness only for the supplied pilot gallery and paired patch relevance.
        ranks=[r["paired_rank"] for r in subset]
        out[direction]["paired_recall_at_requested_k"]=sum(bool(r) for r in ranks)/len(ranks)
    return out

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--url",default="http://127.0.0.1:8000")
    p.add_argument("--samples",type=int,default=10)
    p.add_argument("--repetitions",type=int,default=3)
    p.add_argument("--top-k",type=int,default=5)
    p.add_argument("--out",type=Path,default=Path(__file__).parent)
    a=p.parse_args()
    if a.samples<1 or a.repetitions<1 or not 1<=a.top_k<=20: p.error("Invalid benchmark settings.")
    a.out.mkdir(parents=True,exist_ok=True)
    rows=[]
    with httpx.Client(base_url=a.url,timeout=120,trust_env=False) as c:
        health=c.get("/api/health").raise_for_status().json()
        samples=c.get("/api/dataset").raise_for_status().json()["samples"][:a.samples]
        for modality in ("optical","sar"):
            direction="Optical → SAR" if modality=="optical" else "SAR → Optical"
            warm=samples[0]["patch_id"]
            payload=c.get(f"/api/image/{warm}/{modality}").raise_for_status().content
            c.post("/api/search",params={"modality":modality,"top_k":a.top_k},files={"file":(warm+".tiff",payload,"image/tiff")}).raise_for_status()
            for p in samples:
                pid=p["patch_id"]; payload=c.get(f"/api/image/{pid}/{modality}").raise_for_status().content
                for i in range(a.repetitions):
                    start=time.perf_counter()
                    r=c.post("/api/search",params={"modality":modality,"top_k":a.top_k},files={"file":(pid+".tiff",payload,"image/tiff")}).raise_for_status().json()
                    elapsed=(time.perf_counter()-start)*1000
                    assert r["count"]==min(a.top_k,health["active_pairs"])
                    assert all(x["result_modality"]!=modality for x in r["results"])
                    rows.append({"direction":direction,"patch_id":pid,"repetition":i+1,"top_k":a.top_k,"count":r["count"],**r["timing"],"http_ms":elapsed,"paired_rank":next((x["rank"] for x in r["results"] if x["patch_id"]==pid),0)})
    with (a.out/"pilot-query-latency.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    result={"protocol":{"mode":"warm sequential HTTP multipart uploads; one excluded warm-up per direction; HTTP time includes multipart, server and JSON parsing; image previews are not fetched by this script","top_k":a.top_k,"unique_patches":len(samples),"repetitions":a.repetitions,"scope":"pilot only if active gallery is a subset; do not generalize to full test dataset"},"environment":health,"results":summarize(rows)}
    (a.out/"pilot-summary.json").write_text(json.dumps(result,indent=2,ensure_ascii=False))
    print(json.dumps(result,indent=2,ensure_ascii=False))
if __name__=="__main__":main()
