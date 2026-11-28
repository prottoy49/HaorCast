"""HaorCast backend.  Run:  uvicorn service:app --reload --port 8000
Put this file next to your inference script saved as central_inference.py
(rename the import below if yours has another name). Open http://localhost:8000
"""
import base64, json, os, threading, time, uuid
from concurrent.futures import ThreadPoolExecutor

import cv2, numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import central_inference as ci   # <- your script

HERE = os.path.dirname(os.path.abspath(__file__))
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
pool = ThreadPoolExecutor(max_workers=1)      # serialize Earth Engine data preparation jobs
jobs, _lock = {}, threading.Lock()
_pnet_normalization = None
_model_manifest = None


class Req(BaseModel):
    lat: float
    lon: float
    start: str
    end: str
    zoom: int = 13


def get_model_manifest():
    global _model_manifest
    with _lock:
        if _model_manifest is None:
            manifest_path = os.path.join(HERE, "static", "models", "manifest.json")
            with open(manifest_path, encoding="utf-8") as manifest_file:
                _model_manifest = json.load(manifest_file)
        return _model_manifest


def get_pnet_normalization():
    global _pnet_normalization
    manifest = get_model_manifest()
    with _lock:
        if _pnet_normalization is None:
            mean = np.asarray(manifest["pnet_mean"], dtype=np.float32).reshape(1, 1, 6)
            std = np.asarray(manifest["pnet_std"], dtype=np.float32).reshape(1, 1, 6)
            _pnet_normalization = mean, std
        return _pnet_normalization


def b64_png(rgb_float):
    big = cv2.resize((rgb_float * 255).astype(np.uint8), (768, 768), interpolation=cv2.INTER_NEAREST)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(big, cv2.COLOR_RGB2BGR))
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


def encode_array(array):
    return base64.b64encode(np.ascontiguousarray(array).tobytes()).decode("ascii")


def prepare_analysis(job_id, r: Req):
    job = jobs[job_id]
    try:
        job["stage"] = "Fetching basemap tile"
        bgr, _ = ci.auto_dehaze_bgr(ci.fetch_static_rgb_tile(r.lat, r.lon, r.zoom))
        static_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb_input = ci.preprocess_rgb(bgr).numpy()

        job["stage"] = "Downloading Sentinel-1/2 from Earth Engine"
        chip = ci.fetch_sentinel_stack(r.lat, r.lon, r.start, r.end, ci.EE_PROJECT, r.zoom)
        job["stage"] = "Fetching JRC water prior"
        prior = ci.fetch_jrc_permanence_prior(r.lat, r.lon, ci.EE_PROJECT, r.zoom)
        veto = ci.compute_dry_land_veto(chip)
        mean, std = get_pnet_normalization()
        pnet_input = np.clip((chip - mean) / std, -10, 10)
        sentinel_input = chip.transpose(2, 0, 1)[None]
        pnet_input = pnet_input.transpose(2, 0, 1)[None]
        s2_rgb = np.clip(chip[:, :, :3] * 3.2, 0, 1)
        false_nir = np.clip(np.stack([chip[:, :, 3], chip[:, :, 0], chip[:, :, 1]], axis=-1) * 2.8, 0, 1)
        sar_vv = np.repeat(chip[:, :, 4:5], 3, axis=-1)
        sar_vh = np.repeat(chip[:, :, 5:6], 3, axis=-1)
        manifest = get_model_manifest()

        job["result"] = {
            "inputs": {
                "rgb": encode_array(rgb_input),
                "sentinel": encode_array(sentinel_input),
                "pnet": encode_array(pnet_input),
                "prior": encode_array(np.asarray(prior, dtype=np.float32)),
                "veto": encode_array(np.asarray(veto, dtype=np.uint8)),
                "shape": [1, 6, 256, 256],
            },
            "images": {
                "static": b64_png(static_rgb),
                "s2": b64_png(s2_rgb),
                "false_nir": b64_png(false_nir),
                "sar_vv": b64_png(sar_vv),
                "sar_vh": b64_png(sar_vh),
            },
            "models": manifest["models"],
            "window": [r.start, r.end],
            "lat": r.lat,
            "lon": r.lon,
            "zoom": r.zoom,
            "finished_at": time.strftime("%Y-%m-%d %H:%M"),
        }
        job["status"] = "ready"
    except Exception as e:                       # shown to the user in the UI
        job["status"], job["error"] = "error", f"{type(e).__name__}: {e}"


def prepare_pnet_input(job_id, r: Req):
    job = jobs[job_id]
    try:
        job["stage"] = "Downloading Sentinel-1/2 from Earth Engine"
        chip = ci.fetch_sentinel_stack(r.lat, r.lon, r.start, r.end, ci.EE_PROJECT, r.zoom)
        mean, std = get_pnet_normalization()
        normalized = np.clip((chip - mean) / std, -10, 10)
        tensor = np.ascontiguousarray(normalized.transpose(2, 0, 1)[None], dtype=np.float32)
        preview = np.clip(chip[:, :, :3] * 3.2, 0, 1)

        job["result"] = {
            "input": base64.b64encode(tensor.tobytes()).decode("ascii"),
            "shape": list(tensor.shape),
            "preview": b64_png(preview),
            "window": [r.start, r.end],
            "lat": r.lat,
            "lon": r.lon,
        }
        job["status"] = "ready"
    except Exception as e:
        job["status"], job["error"] = "error", f"{type(e).__name__}: {e}"


@app.get("/api/haors")
def haors():
    return HAORS


@app.get("/healthz")
def healthz():
    return {"status": "ok"}


@app.post("/api/analyze")
def analyze(r: Req):
    now = time.time()
    with _lock:
        expired = [
            jid for jid, value in jobs.items()
            if value.get("kind") == "main"
            and value.get("status") != "running"
            and now - value.get("created_at", now) > 1800
        ]
        for jid in expired:
            jobs.pop(jid, None)

        jid = uuid.uuid4().hex[:10]
        jobs[jid] = {
            "kind": "main",
            "created_at": now,
            "status": "running",
            "stage": "Queued",
        }
    pool.submit(prepare_analysis, jid, r)
    return {"job_id": jid}


@app.post("/api/pnet/prepare")
def prepare_pnet(r: Req):
    now = time.time()
    with _lock:
        expired = [
            jid for jid, value in jobs.items()
            if value.get("kind") == "pnet"
            and value.get("status") != "running"
            and now - value.get("created_at", now) > 1800
        ]
        for jid in expired:
            jobs.pop(jid, None)

        jid = uuid.uuid4().hex[:10]
        jobs[jid] = {
            "kind": "pnet",
            "created_at": now,
            "status": "running",
            "stage": "Queued",
        }
    pool.submit(prepare_pnet_input, jid, r)
    return {"job_id": jid}


@app.get("/api/pnet/jobs/{jid}")
def pnet_job(jid: str):
    job = jobs.get(jid)
    if job is None or job.get("kind") != "pnet":
        raise HTTPException(404, "Unknown PNet++ job")

    if job["status"] == "ready":
        with _lock:
            result = job.pop("result", None)
            job["status"] = "sent"
        if result is not None:
            return {"status": "ready", "result": result}

    return {key: job[key] for key in ("status", "stage", "error") if key in job}


@app.get("/api/jobs/{jid}")
def job(jid: str):
    job = jobs.get(jid)
    if job is None or job.get("kind") != "main":
        raise HTTPException(404, "Unknown job")

    if job["status"] == "ready":
        with _lock:
            result = job.pop("result", None)
            job["status"] = "sent"
        if result is not None:
            return {"status": "ready", "result": result}

    return {key: job[key] for key in ("status", "stage", "error") if key in job}


app.mount("/static", StaticFiles(directory=os.path.join(HERE, "static")), name="static")


@app.get("/")
def index():
    return FileResponse(os.path.join(HERE, "static", "index.html"))


@app.get("/pnet")
def pnet_page():
    return FileResponse(os.path.join(HERE, "static", "pnet.html"))