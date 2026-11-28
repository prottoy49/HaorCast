"""HaorCast backend.  Run:  uvicorn service:app --reload --port 8000
Put this file next to your inference script saved as central_inference.py
(rename the import below if yours has another name). Open http://localhost:8000
"""
import base64, os, threading, time, uuid
from concurrent.futures import ThreadPoolExecutor

import cv2, numpy as np, torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import central_inference as ci   # <- your script

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "static", "results")
os.makedirs(OUT, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# APPROXIMATE centres - verify each one on the map and edit freely.
HAORS = [
    {"id": "tanguar",  "name": "Tanguar Haor",  "bn": "টাঙ্গুয়ার হাওর", "district": "Sunamganj",   "lat": 25.13, "lon": 91.06},
    {"id": "dekhar",   "name": "Dekhar Haor",   "bn": "দেখার হাওর",     "district": "Sunamganj",   "lat": 24.86, "lon": 91.02},
    {"id": "shanir",   "name": "Shanir Haor",   "bn": "শনির হাওর",      "district": "Sunamganj",   "lat": 24.92, "lon": 91.42},
    {"id": "matian",   "name": "Matian Haor",   "bn": "মাটিয়ান হাওর",   "district": "Sunamganj",   "lat": 24.80, "lon": 91.30},
    {"id": "kishor",   "name": "Kishoreganj Haor belt", "bn": "কিশোরগঞ্জ হাওর", "district": "Kishoreganj", "lat": 24.40, "lon": 90.95},
    {"id": "netro",    "name": "Netrokona Haor belt",   "bn": "নেত্রকোনা হাওর", "district": "Netrokona",   "lat": 24.75, "lon": 90.85},
    {"id": "hail",     "name": "Hail Haor",     "bn": "হাইল হাওর",      "district": "Moulvibazar", "lat": 24.57, "lon": 91.90},
    {"id": "hakaluki", "name": "Hakaluki Haor", "bn": "হাকালুকি হাওর",   "district": "Moulvibazar", "lat": 24.63, "lon": 92.03},
]

app = FastAPI(title="HaorCast API")
pool = ThreadPoolExecutor(max_workers=1)      # one GPU / Earth Engine job at a time
jobs, _models, _lock = {}, {}, threading.Lock()


class Req(BaseModel):
    lat: float
    lon: float
    start: str
    end: str
    zoom: int = 13


def get_model(spec):
    with _lock:
        if spec["key"] not in _models:
            _models[spec["key"]] = ci.load_any_model(spec, DEVICE)
        return _models[spec["key"]]


def b64_png(rgb_float):
    big = cv2.resize((rgb_float * 255).astype(np.uint8), (768, 768), interpolation=cv2.INTER_NEAREST)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(big, cv2.COLOR_RGB2BGR))
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


def run_analysis(job_id, r: Req):
    job = jobs[job_id]
    try:
        job["stage"] = "Fetching basemap tile"
        bgr, _ = ci.auto_dehaze_bgr(ci.fetch_static_rgb_tile(r.lat, r.lon, r.zoom))
        static_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb_t = ci.preprocess_rgb(bgr)

        job["stage"] = "Downloading Sentinel-1/2 from Earth Engine"
        chip = ci.fetch_sentinel_stack(r.lat, r.lon, r.start, r.end, ci.EE_PROJECT, r.zoom)
        job["stage"] = "Fetching JRC water prior"
        prior = ci.fetch_jrc_permanence_prior(r.lat, r.lon, ci.EE_PROJECT, r.zoom)
        veto = ci.compute_dry_land_veto(chip)
        s6 = torch.from_numpy(chip.transpose(2, 0, 1)).unsqueeze(0).to(DEVICE)

        results = []
        for spec in ci.build_pipeline_specs():
            job["stage"] = f"Running {spec['label']}"
            model, params_m, ns = get_model(spec)
            common = dict(perm_prior=prior, jrc_weight=0.65, dry_land_veto=veto, use_tta=True)
            if spec["in_channels"] == 3:
                pred, conf, lat_ms = ci.run_rgb_inference(model, rgb_t, DEVICE)
            elif spec["is_pnet"]:
                mean, std = ns
                x = np.clip((chip - mean) / std, -10, 10)
                x = torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).to(DEVICE)
                pred, conf, lat_ms = ci.run_sentinel_inference(
                    model, x, DEVICE, river_thresh=0.63, water_thresh=0.62, min_river_area=25, **common)
            else:
                pred, conf, lat_ms = ci.run_sentinel_inference(
                    model, s6, DEVICE, river_thresh=0.70, water_thresh=0.55, **common)
            results.append({**{k: spec[k] for k in ("key", "short", "label", "ckpt", "in_channels")},
                            "params_m": params_m, "mask": pred, "water_conf": conf, "latency_ms": lat_ms,
                            "stats": ci.compute_stats(pred, r.lat, r.zoom)})

        pnet = next(x for x in results if x["key"] == "pnet_pp")
        for x in results:
            x["iou_vs_pnet"] = ci.compute_water_iou(x["mask"], pnet["mask"])

        job["stage"] = "Rendering figures"
        grid_name = f"{job_id}.jpg"
        ci.save_central_grid(static_rgb, chip, results, r.lat, r.lon, r.start, r.end, r.zoom,
                             os.path.join(OUT, grid_name))
        s2_rgb = np.clip(chip[:, :, :3] * 3.2, 0, 1)

        job["result"] = {
            "overlay": b64_png(ci.make_unified_overlay(s2_rgb, pnet["mask"])),
            "s2": b64_png(s2_rgb),
            "grid_url": f"/static/results/{grid_name}",
            "window": [r.start, r.end], "lat": r.lat, "lon": r.lon,
            "finished_at": time.strftime("%Y-%m-%d %H:%M"),
            "models": [{"key": x["key"], "label": x["label"], "params_m": round(x["params_m"], 2),
                        "river_km2": round(x["stats"]["river_km2"], 3),
                        "flood_km2": round(x["stats"]["flood_km2"], 3),
                        "flood_pct": round(x["stats"]["flood_pct"], 1),
                        "conf": round(x["water_conf"], 1),
                        "iou": round(x["iou_vs_pnet"], 1),
                        "ms": round(x["latency_ms"], 1)} for x in results],
        }
        job["status"] = "done"
    except Exception as e:                       # shown to the user in the UI
        job["status"], job["error"] = "error", f"{type(e).__name__}: {e}"


@app.get("/api/haors")
def haors():
    return HAORS


@app.get("/healthz")
def healthz():
    return {"status": "ok"}


@app.post("/api/analyze")
def analyze(r: Req):
    jid = uuid.uuid4().hex[:10]
    jobs[jid] = {"status": "running", "stage": "Queued"}
    pool.submit(run_analysis, jid, r)
    return {"job_id": jid}


@app.get("/api/jobs/{jid}")
def job(jid: str):
    if jid not in jobs:
        raise HTTPException(404, "Unknown job")
    return jobs[jid]


app.mount("/static", StaticFiles(directory=os.path.join(HERE, "static")), name="static")


@app.get("/")
def index():
    return FileResponse(os.path.join(HERE, "static", "index.html"))