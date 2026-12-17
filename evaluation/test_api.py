"""Functional checks using the actual local service. No model mocks."""
import json
from pathlib import Path
import httpx

def main():
    results=[]
    def check(name,condition):
        results.append({"test":name,"status":"PASS" if condition else "FAIL"})
        assert condition,name
    with httpx.Client(base_url="http://127.0.0.1:8000",trust_env=False,timeout=120) as c:
        health=c.get("/api/health").raise_for_status().json();check("API ready / model loaded",health["status"]=="ready" and health["dimensions"]==512)
        data=c.get("/api/dataset").raise_for_status().json(); check("Active gallery aligns with health",len(data["samples"])==health["active_pairs"])
        s=data["samples"][0];pid=s["patch_id"]
        for m in ["optical","sar"]:
            raw=c.get(f"/api/image/{pid}/{m}").raise_for_status().content
            png=c.get(f"/api/preview/{pid}/{m}");check(f"{m} actual preview PNG",png.status_code==200 and png.content[:8]==b"\x89PNG\r\n\x1a\n")
            r=c.post("/api/search",params={"modality":m,"top_k":5},files={"file":(pid+".tiff",raw)}).raise_for_status().json()
            check(f"{m} upload retrieval direction",r["result_modality"]!=m and r["count"]==min(5,health["active_pairs"]))
            check(f"{m} descending similarity",all(a["similarity"]>=b["similarity"] for a,b in zip(r["results"],r["results"][1:])))
            check(f"{m} timing fields measured",r["timing"]["inference_ms"]>0 and r["timing"]["api_handler_ms"]>=r["timing"]["pipeline_ms"])
            wrong="sar" if m=="optical" else "optical";check(f"{m} wrong band count rejected",c.post("/api/search",params={"modality":wrong,"top_k":5},files={"file":(pid+".tiff",raw)}).status_code==400)
        check("Top-K=1",c.post(f"/api/search/sample/{pid}",params={"modality":"optical","top_k":1}).json()["count"]==1)
        check("Top-K=20 respects gallery size",c.post(f"/api/search/sample/{pid}",params={"modality":"sar","top_k":20}).json()["count"]==min(20,health["active_pairs"]))
        check("Invalid K rejected",c.post(f"/api/search/sample/{pid}",params={"modality":"sar","top_k":21}).status_code==422)
        check("Invalid modality rejected",c.post(f"/api/search/sample/{pid}",params={"modality":"other"}).status_code==400)
        check("Invalid extension rejected",c.post("/api/search?modality=sar",files={"file":("sample.png",b"bad")}).status_code==400)
        check("Corrupt TIFF rejected",c.post("/api/search?modality=sar",files={"file":("sample.tiff",b"bad")}).status_code==400)
        check("Empty file rejected",c.post("/api/search?modality=sar",files={"file":("sample.tiff",b"")}).status_code==400)
        check("Missing patch rejected",c.get("/api/preview/not-present/sar").status_code==404)
        check("Joint PCA uses actual vectors",len(c.get("/api/embedding").json()["points"])==2*health["active_pairs"])
        check("Dashboard served",c.get("/").status_code==200)
    Path(__file__).with_name("api-functional-tests.json").write_text(json.dumps(results,indent=2))
    print(json.dumps(results,indent=2))
if __name__=="__main__":main()
