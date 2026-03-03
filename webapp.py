#!/usr/bin/env python3
"""
FEUP FluidosI — Web Visualizer
Flask app that runs OpenFOAM cases and shows interactive CFD field plots.
"""

import os, re, sys, json, threading, subprocess
from pathlib import Path
import numpy as np
from flask import Flask, render_template, jsonify, request

sys.path.insert(0, str(Path(__file__).parent))
from foamrun import (
    CASES_DIR, CASE_META, CASE_ORDER, DEFAULT_PARAMS, EDITABLE_KEYS, INT_KEYS,
    load_params, save_params, reset_params, derived,
    GENERATORS, clean_case, foam_env, has_results, bootstrap,
)

app = Flask(__name__)

# ─── Background run state ─────────────────────────────────────────────────────

_runs: dict = {}   # case_id → {status, log: list[str], thread}
_lock = threading.Lock()


def _run_thread(case_id: str, p: dict):
    d   = CASES_DIR / case_id
    env = foam_env()
    solver = CASE_META[case_id]["solver"]

    def log(msg: str):
        with _lock:
            _runs[case_id]["log"].append(msg)

    with _lock:
        _runs[case_id]["status"] = "running"

    try:
        log(f"=== Generating case files for {CASE_META[case_id]['name']} ===")
        GENERATORS[case_id](p)
        save_params(case_id, p)

        for step_cmd in [["blockMesh"], [solver]]:
            log(f"\n--- {step_cmd[0]} ---")
            proc = subprocess.Popen(
                step_cmd, cwd=str(d), env=env,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
            )
            for line in proc.stdout:
                log(line.rstrip())
            proc.wait()
            if proc.returncode != 0:
                log(f"\n[ERROR] {step_cmd[0]} exited with code {proc.returncode}")
                with _lock:
                    _runs[case_id]["status"] = "error"
                return

        with _lock:
            _runs[case_id]["status"] = "done"
        log("\n=== Simulation complete ===")

    except Exception as e:
        log(f"\n[EXCEPTION] {e}")
        with _lock:
            _runs[case_id]["status"] = "error"


# ─── Case status ──────────────────────────────────────────────────────────────

def get_status(case_id: str) -> str:
    with _lock:
        mem = _runs.get(case_id, {})
    if mem.get("status") in ("running", "error", "done", "starting"):
        return mem["status"]
    log = CASES_DIR / case_id / "log.icoFoam"
    if log.exists():
        txt = log.read_text()
        if "FOAM FATAL" in txt or "FOAM exiting" in txt:
            return "error"
        if "\nEnd\n" in txt:
            return "done"
    return "idle"


# ─── OpenFOAM field parser ────────────────────────────────────────────────────

def parse_field(path: Path):
    """
    Parse an OpenFOAM ASCII field file.
    Returns numpy array (N,) for scalar, (N,3) for vector, or a scalar float.
    """
    if not path.exists():
        return None
    text = path.read_text()

    # nonuniform scalar
    m = re.search(
        r"internalField\s+nonuniform\s+List<scalar>\s*\n\s*(\d+)\s*\n\s*\((.*?)\n\s*\)",
        text, re.DOTALL,
    )
    if m:
        return np.fromstring(m.group(2).strip(), sep="\n")

    # nonuniform vector
    m = re.search(
        r"internalField\s+nonuniform\s+List<vector>\s*\n\s*(\d+)\s*\n\s*\((.*?)\n\s*\)",
        text, re.DOTALL,
    )
    if m:
        tuples = re.findall(r"\(([^)]+)\)", m.group(2))
        return np.array([[float(v) for v in t.split()] for t in tuples])

    # uniform scalar
    m = re.search(r"internalField\s+uniform\s+([\d.eE+\-]+)\s*;", text)
    if m:
        return float(m.group(1))

    # uniform vector
    m = re.search(r"internalField\s+uniform\s+\(([^)]+)\)\s*;", text)
    if m:
        return np.array([float(v) for v in m.group(1).split()])

    return None


def load_field_values(case_id: str, p: dict, time_dir: str, field_name: str) -> np.ndarray | None:
    """Return a flat numpy array of scalar field values across all cells."""
    d = CASES_DIR / case_id

    def expand_uniform(val, n):
        if isinstance(val, (int, float)):
            return np.full(n, val)
        if isinstance(val, np.ndarray) and val.ndim == 1 and val.shape[0] <= 3:
            # uniform vector → broadcast
            return np.full(n, val[0] if field_name == "U_x" else
                              val[1] if field_name == "U_y" else
                              float(np.linalg.norm(val)))
        return val

    n = _n_cells(case_id, p)

    if field_name in ("U_mag", "U_x", "U_y"):
        raw = parse_field(d / time_dir / "U")
        if raw is None:
            return None
        if isinstance(raw, (int, float)) or (isinstance(raw, np.ndarray) and raw.ndim == 1 and raw.shape[0] <= 3):
            raw = expand_uniform(raw, n)
            if raw.ndim == 1 and raw.shape[0] == n:
                # was scalar-broadcast
                pass
        if raw.ndim == 2:          # (N, 3) vector
            if field_name == "U_x":   return raw[:, 0]
            if field_name == "U_y":   return raw[:, 1]
            return np.linalg.norm(raw, axis=1)
        return raw  # already scalar array

    else:  # pressure
        raw = parse_field(d / time_dir / "p")
        if raw is None:
            return None
        if isinstance(raw, (int, float)):
            return np.full(n, float(raw))
        return raw


def _n_cells(case_id: str, p: dict) -> int:
    if case_id == "01_lid_cavity":
        return int(p["N"]) ** 2
    if case_id == "02_channel_flow":
        return int(p["Nx"]) * int(p["Ny"])
    return int(p["Nx_in"]) * int(p["Ny"]) + 2 * int(p["Nx_down"]) * int(p["Ny"])


# ─── Plot data construction ───────────────────────────────────────────────────

def build_plot_data(case_id: str, p: dict, vals: np.ndarray, field_name: str) -> dict:
    """Convert flat cell values to Plotly-ready JSON dicts."""

    if case_id == "01_lid_cavity":
        N  = int(p["N"])
        L  = float(p["L"])
        dx = L / N
        x  = np.linspace(0.5 * dx, L - 0.5 * dx, N).tolist()
        y  = np.linspace(0.5 * dx, L - 0.5 * dx, N).tolist()
        z  = vals.reshape(N, N).tolist()   # z[j][i] → rows=y, cols=x
        return {"type": "single", "x": x, "y": y, "z": z}

    if case_id == "02_channel_flow":
        Nx, Ny = int(p["Nx"]), int(p["Ny"])
        L,  H  = float(p["L"]), float(p["H"])
        x = np.linspace(0.5 * L / Nx, L - 0.5 * L / Nx, Nx).tolist()
        y = np.linspace(0.5 * H / Ny, H - 0.5 * H / Ny, Ny).tolist()
        z = vals.reshape(Ny, Nx).tolist()

        # Include analytical Poiseuille profile for comparison
        y_arr   = np.array(y)
        u_exact = 6 * float(p["U_in"]) * y_arr * (H - y_arr) / H ** 2
        return {
            "type": "single", "x": x, "y": y, "z": z,
            "poiseuille": {"y": y_arr.tolist(), "u": u_exact.tolist()},
        }

    # ── Backward-facing step (3 blocks) ───────────────────────────────────────
    Nin = int(p["Nx_in"])
    Nd  = int(p["Nx_down"])
    Ny  = int(p["Ny"])
    h   = float(p["h"])
    H   = 2.0 * h
    Lin = float(p["L_in"])
    Ld  = float(p["L_down"])
    dx_in = Lin / Nin
    dx_d  = Ld  / Nd
    dy    = h   / Ny

    xi_in = np.linspace(-Lin + 0.5 * dx_in, -0.5 * dx_in, Nin).tolist()
    xi_d  = np.linspace(0.5 * dx_d, Ld - 0.5 * dx_d, Nd).tolist()
    yi_up = np.linspace(h + 0.5 * dy, H - 0.5 * dy, Ny).tolist()
    yi_lo = np.linspace(0.5 * dy, h - 0.5 * dy, Ny).tolist()

    n0 = Nin * Ny
    n1 = Nd  * Ny

    z0 = vals[:n0].reshape(Ny, Nin).tolist()
    z1 = vals[n0: n0 + n1].reshape(Ny, Nd).tolist()
    z2 = vals[n0 + n1:].reshape(Ny, Nd).tolist()

    return {
        "type": "bfs",
        "inlet":             {"x": xi_in, "y": yi_up, "z": z0},
        "downstream_upper":  {"x": xi_d,  "y": yi_up, "z": z1},
        "downstream_lower":  {"x": xi_d,  "y": yi_lo, "z": z2},
        "step_rect":  {"x0": -Lin, "x1": 0.0, "y0": 0.0, "y1": h},
        "domain":     {"x0": -Lin, "x1": Ld,   "y0": 0.0, "y1": H},
    }


# ─── Also provide velocity vector data for quiver overlay ────────────────────

def build_vectors(case_id: str, p: dict, time_dir: str) -> dict | None:
    """Return subsampled (x, y, u, v) for quiver arrows, or None."""
    ux_vals = load_field_values(case_id, p, time_dir, "U_x")
    uy_vals = load_field_values(case_id, p, time_dir, "U_y")
    if ux_vals is None or uy_vals is None:
        return None

    # For single-block cases only (quiver on BFS is complex — skip)
    if case_id == "01_lid_cavity":
        N  = int(p["N"])
        L  = float(p["L"])
        dx = L / N
        x1d = np.linspace(0.5 * dx, L - 0.5 * dx, N)
        y1d = np.linspace(0.5 * dx, L - 0.5 * dx, N)
        ux = ux_vals.reshape(N, N)
        uy = uy_vals.reshape(N, N)
    elif case_id == "02_channel_flow":
        Nx, Ny = int(p["Nx"]), int(p["Ny"])
        L,  H  = float(p["L"]), float(p["H"])
        x1d = np.linspace(0.5 * L / Nx, L - 0.5 * L / Nx, Nx)
        y1d = np.linspace(0.5 * H / Ny, H - 0.5 * H / Ny, Ny)
        ux = ux_vals.reshape(Ny, Nx)
        uy = uy_vals.reshape(Ny, Nx)
    else:
        return None

    # Subsample: ~7 arrows along each axis → ≈49 total arrows
    step = max(2, int(np.ceil(max(ux.shape) / 7)))
    xs, ys, us, vs = [], [], [], []
    for j in range(0, ux.shape[0], step):
        for i in range(0, ux.shape[1], step):
            mag = float(np.hypot(ux[j, i], uy[j, i]))
            if mag < 1e-8:
                continue
            xs.append(float(x1d[i]))
            ys.append(float(y1d[j]))
            us.append(float(ux[j, i]))
            vs.append(float(uy[j, i]))

    u_scale = float(np.percentile(np.abs(ux), 95)) if len(us) else 1.0
    return {"x": xs, "y": ys, "u": us, "v": vs, "u_scale": u_scale}


# ─── Fluid presets (kinematic viscosity ν in m²/s at ~20 °C) ─────────────────

FLUIDS = [
    {"id": "water",    "name": "Water",        "nu": 1.004e-6, "rho": 998.0},
    {"id": "air",      "name": "Air",           "nu": 1.516e-5, "rho": 1.204},
    {"id": "oil",      "name": "Olive Oil",     "nu": 8.4e-5,   "rho": 900.0},
    {"id": "glycerin", "name": "Glycerin",      "nu": 1.4e-3,   "rho": 1261.0},
    {"id": "honey",    "name": "Honey",         "nu": 5.0e-3,   "rho": 1400.0},
]

# ─── Flask routes ─────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/fluids")
def api_fluids():
    return jsonify(FLUIDS)


@app.route("/api/cases")
def api_cases():
    result = []
    for cid in CASE_ORDER:
        p = load_params(cid)
        result.append({
            "id":          cid,
            "name":        CASE_META[cid]["name"],
            "physics":     CASE_META[cid]["physics"],
            "description": CASE_META[cid]["description"],
            "refs":        CASE_META[cid]["refs"],
            "status":      get_status(cid),
            "Re":          p["Re"],
        })
    return jsonify(result)


@app.route("/api/case/<cid>/params", methods=["GET"])
def api_get_params(cid):
    if cid not in CASE_ORDER:
        return jsonify({"error": "unknown case"}), 404
    p  = load_params(cid)
    dv = derived(cid, p)
    return jsonify({"params": p, "derived": dv, "editable_keys": EDITABLE_KEYS[cid]})


@app.route("/api/case/<cid>/params", methods=["POST"])
def api_set_params(cid):
    if cid not in CASE_ORDER:
        return jsonify({"error": "unknown case"}), 404
    data = request.get_json()
    p    = load_params(cid)
    for k, v in data.items():
        if k in p:
            p[k] = int(v) if k in INT_KEYS else float(v)

    # Auto-compute CFL-stable deltaT (target CFL = 0.4)
    CFL = 0.4
    if cid == "01_lid_cavity":
        dx = p["L"] / max(int(p["N"]), 1)
        p["deltaT"] = round(CFL * dx / max(p["U_lid"], 1e-10), 8)
    elif cid == "02_channel_flow":
        dx = min(p["L"] / max(int(p["Nx"]), 1), p["H"] / max(int(p["Ny"]), 1))
        p["deltaT"] = round(CFL * dx / max(p["U_in"], 1e-10), 8)
    elif cid == "03_backward_step":
        dx = min(p["L_in"]   / max(int(p["Nx_in"]),   1),
                 p["L_down"] / max(int(p["Nx_down"]), 1),
                 p["h"]      / max(int(p["Ny"]),      1))
        p["deltaT"] = round(CFL * dx / max(p["U_in"], 1e-10), 8)

    steps = max(1, int(p["endTime"] / p["deltaT"]))
    p["writeInterval"] = max(1, steps // 20)
    save_params(cid, p)
    return jsonify({"params": p, "derived": derived(cid, p)})


@app.route("/api/case/<cid>/reset", methods=["POST"])
def api_reset(cid):
    reset_params(cid)
    p = load_params(cid)
    return jsonify({"params": p, "derived": derived(cid, p), "editable_keys": EDITABLE_KEYS[cid]})


@app.route("/api/case/<cid>/run", methods=["POST"])
def api_run(cid):
    if cid not in CASE_ORDER:
        return jsonify({"error": "unknown case"}), 404
    with _lock:
        if _runs.get(cid, {}).get("status") == "running":
            return jsonify({"error": "already running"}), 409
        p = load_params(cid)
        clean_case(cid)
        _runs[cid] = {"status": "starting", "log": []}
    t = threading.Thread(target=_run_thread, args=(cid, p), daemon=True)
    with _lock:
        _runs[cid]["thread"] = t
    t.start()
    return jsonify({"status": "started"})


@app.route("/api/case/<cid>/clean", methods=["POST"])
def api_clean(cid):
    with _lock:
        if _runs.get(cid, {}).get("status") == "running":
            return jsonify({"error": "cannot clean while running"}), 409
    clean_case(cid)
    with _lock:
        _runs.pop(cid, None)
    return jsonify({"status": "cleaned"})


@app.route("/api/case/<cid>/status")
def api_status(cid):
    return jsonify({"status": get_status(cid)})


@app.route("/api/case/<cid>/log")
def api_log(cid):
    offset = int(request.args.get("offset", 0))
    with _lock:
        log = list(_runs.get(cid, {}).get("log", []))
    return jsonify({"lines": log[offset:], "total": len(log)})


@app.route("/api/case/<cid>/times")
def api_times(cid):
    d = CASES_DIR / cid
    if not d.exists():
        return jsonify([])
    times = sorted(
        [p.name for p in d.iterdir() if p.is_dir() and re.match(r"^\d", p.name)],
        key=float,
    )
    return jsonify(times)


@app.route("/api/case/<cid>/field/<time_dir>/<field_name>")
def api_field(cid, time_dir, field_name):
    if cid not in CASE_ORDER:
        return jsonify({"error": "unknown case"}), 404
    if field_name not in ("U_mag", "U_x", "U_y", "p"):
        return jsonify({"error": "unknown field"}), 400

    p    = load_params(cid)
    vals = load_field_values(cid, p, time_dir, field_name)
    if vals is None:
        return jsonify({"error": "field not found"}), 404

    try:
        data = build_plot_data(cid, p, vals, field_name)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    # Include velocity vectors for quiver overlay
    if field_name in ("U_mag", "U_x", "U_y"):
        data["vectors"] = build_vectors(cid, p, time_dir)

    return jsonify(data)


# ─── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    bootstrap()
    port = int(os.environ.get("PORT", 5000))
    print(f"\n  Open http://localhost:{port}  (or http://127.0.0.1:{port})\n")
    app.run(host="0.0.0.0", port=port, debug=False, threaded=True)
