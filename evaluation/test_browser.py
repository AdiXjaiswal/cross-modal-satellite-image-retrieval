"""Optional browser smoke tests: pip install playwright; playwright install chromium."""
import json,os
from pathlib import Path
from playwright.sync_api import sync_playwright
results=[]
def check(name,condition):
    results.append({"test":name,"status":"PASS" if condition else "FAIL"})
    assert condition,name
with sync_playwright() as p:
    launch={"headless":True,"args":["--no-sandbox"]}
    if os.getenv("CHROMIUM_PATH"): launch["executable_path"]=os.environ["CHROMIUM_PATH"]
    browser=p.chromium.launch(**launch)
    page=browser.new_page(viewport={"width":1440,"height":1000})
    errors=[]
    page.on("pageerror",lambda e:errors.append(str(e)))
    page.route("https://**/*",lambda route:route.abort()) # Offline test: no map tiles or external fonts.
    page.goto("http://127.0.0.1:8000",wait_until="domcontentloaded")
    page.get_by_text("API online").wait_for()
    check("Dashboard loads and connects",page.get_by_text("API online").is_visible())
    page.screenshot(path="/tmp/terralink-home.png",full_page=True)
    page.get_by_role("button",name="Run retrieval").click()
    page.get_by_text("5 results ·",exact=False).wait_for(timeout=30000)
    check("Optical sample search rendered",page.locator(".result-card").count()==5)
    page.locator(".result-card").first.click()
    check("Comparison modal renders",page.get_by_role("dialog").is_visible())
    page.get_by_role("button",name="Close comparison").click()
    page.get_by_role("button",name="SAR Sentinel-1",exact=False).click()
    page.get_by_role("button",name="Run retrieval").click()
    page.get_by_text("SAR → Optical",exact=True).wait_for(timeout=30000)
    check("SAR sample search rendered",page.locator(".result-card").count()==5)
    page.screenshot(path="/tmp/terralink-results.png",full_page=True)
    # Exercise the actual upload control (currently SAR mode).
    page.locator("input[type=file]").set_input_files(str(Path(__file__).resolve().parents[1]/"demo_data/test/sar/cell_12607_p0001.tiff"))
    page.get_by_role("button",name="Run retrieval").click()
    page.locator(".result-summary").get_by_text("cell_12607_p0001.tiff",exact=True).wait_for(timeout=30000)
    check("Browser TIFF upload retrieval",page.locator(".result-card").count()==5)
    page.locator("input[type=file]").set_input_files(str(Path(__file__).resolve().parents[1]/"demo_data/test/optical/cell_12607_p0001.tiff"))
    page.get_by_role("button",name="Run retrieval").click()
    page.get_by_role("alert").wait_for(timeout=30000)
    check("Browser displays wrong-modality validation", "2 bands" in page.get_by_role("alert").inner_text())
    page.get_by_role("button",name="Dismiss error").click()
    page.get_by_role("button",name="Dataset",exact=True).click()
    check("Dataset gallery rendered",page.locator(".result-card").count()==10)
    page.get_by_role("button",name="Embeddings",exact=True).click()
    page.locator(".scatter").wait_for()
    check("PCA plot rendered",page.locator(".scatter circle").count()==20)
    page.get_by_role("button",name="Performance",exact=True).click()
    page.get_by_label("Unique query patches").fill("10")
    page.get_by_label("Repetitions per direction").fill("1")
    page.get_by_role("button",name="Run benchmark").click()
    page.get_by_text("Complete · 20 recorded queries",exact=False).wait_for(timeout=120000)
    check("Browser benchmark completed",page.get_by_text("Complete · 20 recorded queries",exact=False).is_visible())
    with page.expect_download() as d:
        page.get_by_role("button",name="CSV",exact=True).click()
    check("CSV export",d.value.suggested_filename=="query-latency.csv")
    d.value.save_as(str(Path(__file__).with_name("browser-query-latency.csv")))
    page.get_by_role("button",name="System",exact=True).click()
    check("Runtime information visible",page.get_by_text("best_resnet_model_3.pt",exact=True).is_visible())
    print("Browser errors:",errors); check("No uncaught runtime errors",not errors)
    page.set_viewport_size({"width":390,"height":844})
    page.get_by_role("button",name="Open menu").click()
    page.get_by_role("button",name="Retrieval",exact=True).click()
    check("Mobile page no horizontal overflow",page.evaluate("document.documentElement.scrollWidth <= window.innerWidth+1"))
    page.screenshot(path="/tmp/terralink-mobile.png",full_page=True)
    browser.close()
Path(__file__).with_name("browser-functional-tests.json").write_text(json.dumps(results,indent=2))
print(json.dumps(results,indent=2))
