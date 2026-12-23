"""Local Chrome smoke checks for the built SPA. Uses a fresh profile and temporary SQLite."""
import base64
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from urllib.request import urlopen

import uvicorn
from websockets.sync.client import connect

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs/phase7"
BASE = "http://127.0.0.1:18094"


class Page:
    def __init__(self, ws):
        self.ws = ws
        self.errors = []
        self.seq = 0
        for domain in ["Runtime", "Page", "DOM", "Log", "Network"]:
            self.call(domain+".enable")

    def call(self, method, **params):
        self.seq += 1
        self.ws.send(json.dumps(dict(id=self.seq, method=method, params=params)))
        while True:
            entry = json.loads(self.ws.recv(timeout=180))
            name = entry.get("method")
            args = entry.get("params", {})
            if name == "Runtime.exceptionThrown":
                self.errors.append(args["exceptionDetails"]["text"])
            if name == "Runtime.consoleAPICalled" and args["type"]=="error":
                self.errors.append(str(args["args"][0].get("value"))[:110])
            if name == "Log.entryAdded" and args["entry"]["level"]=="error":
                self.errors.append(args["entry"]["text"][:110])
            if entry.get("id") == self.seq:
                if "error" in entry:
                    raise RuntimeError(entry["error"])
                return entry["result"]

    def js(self, expr):
        res = self.call("Runtime.evaluate",expression=expr,returnByValue=True,awaitPromise=True)
        if "exceptionDetails" in res:
            raise RuntimeError(res["exceptionDetails"]["text"])
        return res["result"].get("value")

    def until(self, expr, timeout=35):
        start = time.time()
        while time.time()-start < timeout:
            if self.js(expr):
                return
            time.sleep(.3)
        raise AssertionError((expr,self.js("document.body.innerText.slice(-380)")))

    def text(self, text, timeout=35):
        self.until("document.body.innerText.includes("+json.dumps(text)+")",timeout)

    def click(self, label):
        target = "Array.from(document.querySelectorAll('button,a')).find(b=>b.offsetWidth && !b.disabled && b.innerText.trim().startsWith("+json.dumps(label)+"))"
        self.until("!!"+target)
        self.js(target+".click()")

    def route(self, url):
        self.call("Page.navigate",url=BASE+url)
        time.sleep(.55)
        self.until("document.querySelector('main')?.innerText.length>60")
        time.sleep(.4)
        overflow=self.js("document.documentElement.scrollWidth-innerWidth")
        print(url,self.js("document.querySelector('h1').innerText"),overflow,flush=True)
        assert overflow<=0

    def size(self,width):
        self.call("Emulation.setDeviceMetricsOverride",width=width,height=940,deviceScaleFactor=1,mobile=width<600)

    def shot(self, name):
        time.sleep(.6)
        img=self.call("Page.captureScreenshot", format="png")
        (OUT/(name+".png")).write_bytes(base64.b64decode(img["data"]))

    def upload(self, ext, path):
        root=self.call("DOM.getDocument")["root"]["nodeId"]
        node=self.call("DOM.querySelector", nodeId=root, selector=f'input[type=file][accept*="{ext}"]')
        self.call("DOM.setFileInputFiles",nodeId=node["nodeId"],files=[str(path)])


def check(page, temp):
    page.call("Browser.setDownloadBehavior",behavior="allow",downloadPath=str(temp))
    page.size(1440)
    page.route("/")
    page.text("synthetic examples indexed")
    page.shot("home")
    page.click("Explore Demo")
    page.text("Giraffe camera trap")
    page.shot("demo")
    page.click("Giraffe camera trap")
    page.text("Run Fast Mode")
    page.click("Run Fast Mode")
    page.text("Running Analysis")
    page.text("closest pilot references",180)
    page.until("!document.body.innerText.includes('Analysis Complete')")
    page.js("document.querySelector('.field-report').scrollIntoView({block:'center'})")
    page.shot("image")
    page.click("Observation JSON")
    page.click("Summary CSV")
    page.click("Reset and analyse another")
    bad=temp/"invalid.txt"
    bad.write_text("invalid")
    page.upload("jpg",bad)
    page.text("Unsupported format")
    # Re-encode local media to exercise new bytes rather than precomputed sample IDs.
    import soundfile as sf
    from PIL import Image
    samples=json.load(urlopen(BASE+"/api/v1/discovery/demo"))
    catalog=json.loads((ROOT/"outputs/discovery_v2/catalog.json").read_bytes())
    def path(i):
        return ROOT/"datasets"/catalog[samples[i]["id"]]["path"]
    with Image.open(path(0)) as im:
        im.thumbnail((800,800))
        im.save(temp/"new.jpg")
    x,sr=sf.read(path(2))
    sf.write(temp/"field.wav",x[:3*sr]*.8,sr)
    page.upload("jpg",temp/"new.jpg")
    page.upload("wav",temp/"field.wav")
    page.text("analysed independently")
    page.js("document.querySelector('main input[type=checkbox]').click()")
    page.until("!document.body.innerText.includes('analysed independently')")
    page.js("document.querySelector('main input[type=checkbox]').click()")
    page.text("analysed independently")
    page.click("Run Fast Mode")
    page.until("document.querySelectorAll('.field-report').length===2",180)
    page.text("Masked Mel")
    page.until("document.querySelector('canvas')?.width>10")
    page.until("!document.body.innerText.includes('Analysis Complete')")
    page.js("document.querySelector('canvas').scrollIntoView({block:'center'})")
    page.shot("audio")
    page.click("Reset and analyse another")
    import cv2
    frame=cv2.resize(cv2.imread(str(path(0))),(640,480))
    writer=cv2.VideoWriter(str(temp/"short.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),5,(640,480))
    assert writer.isOpened()
    for _ in range(10):
        writer.write(frame)
    writer.release()
    page.upload("mp4",temp/"short.mp4")
    page.click("Run Fast Mode")
    page.text("Video tracking",120)
    print("Video tracking rendered")
    page.route("/ghost")
    page.text("SITE-113")
    page.text("90% interval")
    page.click("Generate recommendations")
    page.text("Why this recommendation?",80)
    page.js("Array.from(document.querySelectorAll('main details summary')).find(x=>x.innerText.includes('Why this recommendation')).click()")
    page.text("eco-",80)
    page.shot("ghost")
    for l in ("Occupancy CSV","Local loss CSV","Field plan CSV"):
        page.click(l)
    for tab in ("Occupancy Intelligence","Species Loss","Sampling Bias","Uncertainty","Field Verification","Model Evaluation","Overview"):
        page.click(tab)
        time.sleep(.65)
        if tab=="Field Verification":
            page.text("Budget used")
            page.click("Optimize")
            page.text("30 / 30")
    page.route("/research")
    page.text("81.25%")
    page.click("Evaluation JSON")
    page.shot("research")
    page.call("Page.reload")
    page.text("Grade A")
    page.route("/analyze")
    page.js("window.realFetch=window.fetch;window.fetch=(url,opts)=>String(url).endsWith('/discovery/demo')?Promise.resolve(Response.json([])):window.realFetch(url,opts);true")
    page.click("Explore Demo")
    page.text("Restore datasets/pilot")
    page.js("window.fetch=window.realFetch;true")
    page.size(390)
    for route in ("","datasets","analyze","wildlife","acoustic","biodiversity","anomalies","observations","alerts","research","ghost","settings"):
        page.route("/"+route)
        if not route:
            page.text("synthetic examples indexed")
            page.shot("mobile")
            page.js("document.querySelector('[aria-label=\"Open menu\"]').click()")
            page.js("Array.from(document.querySelectorAll('nav summary')).find(x=>x.offsetWidth).click()")
            page.until("!!document.querySelector('nav a[href=\"/datasets\"]')")
            page.js("Array.from(document.querySelectorAll('nav a[href=\"/datasets\"]')).find(x=>x.offsetWidth).click()")
            page.until("location.pathname==='/datasets'")
        if route=="acoustic":
            page.text("Masked Mel")
            page.js("(()=>{const s=document.querySelector('select[aria-label=Cluster]');s.selectedIndex=1;s.dispatchEvent(new Event('change',{bubbles:true}))})()")
            page.until("document.querySelector('select[aria-label=Cluster]').value!=='all'")
    files=sorted(p.name for p in temp.glob("*") if p.suffix in {".json",".csv"})
    print("Downloads",files)
    print("Console", page.errors[:12])
    assert len(files)>=6
    observation=json.loads((temp/"observation.json").read_bytes())
    assert observation["generated"] and observation["models"] and observation["comparisons"]
    assert str(ROOT) not in str(observation)
    assert [sum(1 for _ in (temp/name).open(encoding="utf-8-sig")) for name in
            ("ghost_occupancy_predictions.csv","ghost_local_loss.csv","ghost_verification_plan.csv")]==[4801,1201,21]
    assert not page.errors


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        temp=Path(folder)
        os.environ.update(SQLITE_DB_PATH=str(temp/"research.db"),HF_HUB_OFFLINE="1",YOLO_OFFLINE="true",
                          TRANSFORMERS_OFFLINE="1",OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="1")
        from backend.main import app
        server=uvicorn.Server(uvicorn.Config(app,host="127.0.0.1",port=18094,log_level="error",access_log=False))
        thread=threading.Thread(target=server.run,daemon=True)
        thread.start()
        chrome=os.getenv("CHROME_PATH",r"C:\Program Files\Google\Chrome\Application\chrome.exe")
        profile=temp/"browser"
        proc=subprocess.Popen([chrome,"--headless","--no-first-run","--disable-background-networking",
                               "--disable-gpu","--remote-debugging-port=0","--user-data-dir="+str(profile),
                               "about:blank"],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        try:
            ready=profile/"DevToolsActivePort"
            for _ in range(300):
                if server.started and ready.exists():
                    break
                time.sleep(.1)
            health=json.load(urlopen(BASE+"/api/health"))
            assert health["status"]=="ok" and health["database"]["status"]=="ok"
            port=ready.read_text().splitlines()[0]
            target=next(t for t in json.load(urlopen(f"http://127.0.0.1:{port}/json/list")) if t["type"]=="page")
            with connect(target["webSocketDebuggerUrl"],max_size=20000000,ping_interval=None) as ws:
                page=Page(ws)
                try:
                    check(page,temp)
                finally:
                    page.call("Browser.close")
        finally:
            server.should_exit=True
            thread.join(5)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.terminate()


if __name__=="__main__":
    main()
