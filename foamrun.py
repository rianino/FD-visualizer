#!/usr/bin/env python3
"""
FEUP FluidosI — OpenFOAM CFD Interface
Interactive terminal interface for basic fluid dynamics examples.
"""

import os
import re
import sys
import time
import shutil
import subprocess
from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.prompt import Prompt, Confirm
from rich.rule import Rule
from rich import box
from rich.columns import Columns
from rich.markup import escape

# ─── Paths ────────────────────────────────────────────────────────────────────

SCRIPT_DIR  = Path(__file__).parent
CASES_DIR   = SCRIPT_DIR / "cases"
FOAM_BIN    = Path("/usr/lib/openfoam/openfoam2412/platforms/linux64GccDPInt32Opt/bin")
FOAM_UTILS  = Path("/usr/lib/openfoam/openfoam2412/bin")
FOAM_LIBBIN = Path("/usr/lib/openfoam/openfoam2412/platforms/linux64GccDPInt32Opt/lib")

console = Console()

# ─── OpenFOAM environment ─────────────────────────────────────────────────────

def foam_env() -> dict:
    env = os.environ.copy()
    foam_root = "/usr/lib/openfoam/openfoam2412"
    lib_base  = f"{foam_root}/platforms/linux64GccDPInt32Opt/lib"
    mpi_lib   = "/usr/lib/x86_64-linux-gnu/openmpi/lib"
    user_lib  = f"{Path.home()}/OpenFOAM/rianv-v2412/platforms/linux64GccDPInt32Opt/lib"
    env["PATH"]            = f"{FOAM_BIN}:{FOAM_UTILS}:" + env.get("PATH", "")
    env["WM_PROJECT_DIR"]  = foam_root
    env["WM_PROJECT"]      = "OpenFOAM"
    env["WM_OPTIONS"]      = "linux64GccDPInt32Opt"
    env["FOAM_MPI"]        = "sys-openmpi"
    env["LD_LIBRARY_PATH"] = (
        f"{user_lib}:"
        f"{foam_root}/site/2412/platforms/linux64GccDPInt32Opt/lib:"
        f"{lib_base}/sys-openmpi:{lib_base}:{mpi_lib}:{lib_base}/dummy:"
        + env.get("LD_LIBRARY_PATH", "")
    )
    return env

# ─── Case definitions (default parameters) ───────────────────────────────────

DEFAULT_PARAMS = {
    "01_lid_cavity": {
        "Re":           100.0,
        "U_lid":        1.0,
        "L":            0.1,
        "N":            20,
        "endTime":      2.0,
        "deltaT":       0.005,
        "writeInterval":20,
    },
    "02_channel_flow": {
        "Re":           100.0,
        "U_in":         0.1,
        "H":            0.1,
        "L":            2.0,
        "Nx":           100,
        "Ny":           20,
        "endTime":      50.0,
        "deltaT":       0.05,
        "writeInterval":100,
    },
    "03_backward_step": {
        "Re":           100.0,
        "U_in":         0.05,
        "h":            0.05,
        "L_in":         0.2,
        "L_down":       1.0,
        "Nx_in":        20,
        "Nx_down":      100,
        "Ny":           5,
        "endTime":      200.0,
        "deltaT":       0.1,
        "writeInterval":200,
    },
}

CASE_META = {
    "01_lid_cavity": {
        "name":        "Lid-Driven Cavity",
        "solver":      "icoFoam",
        "description": (
            "Classic 2D benchmark: a square cavity with the top wall moving at U_lid.\n"
            "Flow is purely driven by viscous shear. The primary vortex shifts toward\n"
            "the centre as Re increases; secondary corner vortices appear at Re > 1000."
        ),
        "physics":     "Transient · Laminar · Incompressible · icoFoam (PISO)",
        "refs":        "Ghia et al. (1982), Computers & Fluids",
    },
    "02_channel_flow": {
        "name":        "Planar Poiseuille Flow",
        "solver":      "icoFoam",
        "description": (
            "2D channel with a uniform inlet. Flow develops from plug profile into\n"
            "the parabolic Poiseuille profile (u = 1.5·U_in·[1−(2y/H−1)²]).\n"
            "Entry length: L_e ≈ 0.06·Re·H. Use the 'results' view to compare\n"
            "with the analytical solution."
        ),
        "physics":     "Transient → Steady · Laminar · Incompressible · icoFoam (PISO)",
        "refs":        "Analytical: Hagen-Poiseuille (planar)",
    },
    "03_backward_step": {
        "name":        "Backward-Facing Step",
        "solver":      "icoFoam",
        "description": (
            "Flow expands 2:1 through a backward-facing step (step height h = H/2).\n"
            "A recirculation zone forms behind the step; reattachment length grows\n"
            "with Re. Laminar reattachment: X_r/h ≈ 0.0729·Re (Armaly et al., 1983)."
        ),
        "physics":     "Transient · Laminar · Incompressible · icoFoam (PISO)",
        "refs":        "Armaly et al. (1983), JFM",
    },
}

# ─── Derived quantities ───────────────────────────────────────────────────────

def derived(case_id: str, p: dict) -> dict:
    if case_id == "01_lid_cavity":
        nu = p["U_lid"] * p["L"] / p["Re"]
        cfl = p["U_lid"] * p["deltaT"] / (p["L"] / p["N"])
        return {"nu": nu, "CFL_max": cfl,
                "t_conv": p["L"] / p["U_lid"],
                "steps": int(p["endTime"] / p["deltaT"])}
    elif case_id == "02_channel_flow":
        nu = p["U_in"] * p["H"] / p["Re"]
        cfl = p["U_in"] * p["deltaT"] / (p["L"] / p["Nx"])
        le = 0.06 * p["Re"] * p["H"]
        return {"nu": nu, "CFL_max": cfl,
                "L_entry": le,
                "U_max": 1.5 * p["U_in"],
                "steps": int(p["endTime"] / p["deltaT"])}
    else:  # backward step
        nu = p["U_in"] * p["h"] / p["Re"]
        dx = p["L_down"] / p["Nx_down"]
        cfl = p["U_in"] * p["deltaT"] / dx
        xr = 0.0729 * p["Re"] * p["h"]
        return {"nu": nu, "CFL_max": cfl,
                "X_reattach": xr,
                "steps": int(p["endTime"] / p["deltaT"])}

# ─── Config persistence ───────────────────────────────────────────────────────

def config_path(case_id: str) -> Path:
    return CASES_DIR / case_id / "config.json"

def load_params(case_id: str) -> dict:
    cp = config_path(case_id)
    if cp.exists():
        import json
        with open(cp) as f:
            return json.load(f)
    return dict(DEFAULT_PARAMS[case_id])

def save_params(case_id: str, p: dict):
    import json
    cp = config_path(case_id)
    with open(cp, "w") as f:
        json.dump(p, f, indent=2)

def reset_params(case_id: str):
    save_params(case_id, dict(DEFAULT_PARAMS[case_id]))

# ─── OpenFOAM file header ─────────────────────────────────────────────────────

def foam_header(foam_class: str, obj: str) -> str:
    return f"""/*--------------------------------*- C++ -*----------------------------------*\\
| =========                 |                                                 |
| \\\\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox           |
|  \\\\    /   O peration     | Version:  v2412                                 |
|   \\\\  /    A nd           | www.openfoam.com                                |
|    \\\\/     M anipulation  |                                                 |
\\*---------------------------------------------------------------------------*/
FoamFile
{{
    version     2.0;
    format      ascii;
    class       {foam_class};
    object      {obj};
}}
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //
"""

# ─── Shared file generators ───────────────────────────────────────────────────

def write_fv_schemes_ico(path: Path):
    path.write_text(foam_header("dictionary", "fvSchemes") + """
ddtSchemes    { default Euler; }
gradSchemes   { default Gauss linear; grad(p) Gauss linear; }
divSchemes    { default none; div(phi,U) Gauss linear; }
laplacianSchemes { default Gauss linear orthogonal; }
interpolationSchemes { default linear; }
snGradSchemes { default orthogonal; }
// ************************************************************************* //
""")

def write_fv_solution_ico(path: Path):
    path.write_text(foam_header("dictionary", "fvSolution") + """
solvers
{
    p
    {
        solver          PCG;
        preconditioner  DIC;
        tolerance       1e-06;
        relTol          0.05;
    }
    pFinal { $p; relTol 0; }
    U
    {
        solver          smoothSolver;
        smoother        symGaussSeidel;
        tolerance       1e-05;
        relTol          0;
    }
}

PISO
{
    nCorrectors     2;
    nNonOrthogonalCorrectors 0;
    pRefCell        0;
    pRefValue       0;
}
// ************************************************************************* //
""")

def write_control_dict(path: Path, solver: str, end_time: float,
                        delta_t: float, write_interval: int):
    path.write_text(foam_header("dictionary", "controlDict") + f"""
application     {solver};
startFrom       startTime;
startTime       0;
stopAt          endTime;
endTime         {end_time};
deltaT          {delta_t};
writeControl    timeStep;
writeInterval   {write_interval};
purgeWrite      0;
writeFormat     ascii;
writePrecision  6;
writeCompression off;
timeFormat      general;
timePrecision   6;
runTimeModifiable true;
// ************************************************************************* //
""")

# ─── Case 1: Lid-Driven Cavity ────────────────────────────────────────────────

def generate_cavity(p: dict):
    d = CASES_DIR / "01_lid_cavity"
    nu = p["U_lid"] * p["L"] / p["Re"]
    N  = int(p["N"])
    # blockMeshDict
    (d / "system" / "blockMeshDict").write_text(foam_header("dictionary", "blockMeshDict") + f"""
scale   {p["L"]};

vertices
(
    (0 0 0)   // 0
    (1 0 0)   // 1
    (1 1 0)   // 2
    (0 1 0)   // 3
    (0 0 0.1) // 4
    (1 0 0.1) // 5
    (1 1 0.1) // 6
    (0 1 0.1) // 7
);

blocks
(
    hex (0 1 2 3 4 5 6 7) ({N} {N} 1) simpleGrading (1 1 1)
);

boundary
(
    movingWall
    {{
        type wall;
        faces ( (3 7 6 2) );
    }}
    fixedWalls
    {{
        type wall;
        faces ( (0 4 7 3) (2 6 5 1) (1 5 4 0) );
    }}
    frontAndBack
    {{
        type empty;
        faces ( (0 3 2 1) (4 5 6 7) );
    }}
);
// ************************************************************************* //
""")
    # 0/U
    (d / "0" / "U").write_text(foam_header("volVectorField", "U") + f"""
dimensions      [0 1 -1 0 0 0 0];
internalField   uniform (0 0 0);
boundaryField
{{
    movingWall  {{ type fixedValue; value uniform ({p["U_lid"]} 0 0); }}
    fixedWalls  {{ type noSlip; }}
    frontAndBack {{ type empty; }}
}}
// ************************************************************************* //
""")
    # 0/p
    (d / "0" / "p").write_text(foam_header("volScalarField", "p") + """
dimensions      [0 2 -2 0 0 0 0];
internalField   uniform 0;
boundaryField
{
    movingWall   { type zeroGradient; }
    fixedWalls   { type zeroGradient; }
    frontAndBack { type empty; }
}
// ************************************************************************* //
""")
    # constant/transportProperties
    (d / "constant" / "transportProperties").write_text(
        foam_header("dictionary", "transportProperties") + f"\nnu  {nu:.6g};\n// ************************************************************************* //\n")
    write_control_dict(d / "system" / "controlDict",
                       "icoFoam", p["endTime"], p["deltaT"], int(p["writeInterval"]))
    write_fv_schemes_ico(d / "system" / "fvSchemes")
    write_fv_solution_ico(d / "system" / "fvSolution")

# ─── Case 2: Channel Flow (Poiseuille) ───────────────────────────────────────

def generate_channel(p: dict):
    d  = CASES_DIR / "02_channel_flow"
    nu = p["U_in"] * p["H"] / p["Re"]
    Nx, Ny = int(p["Nx"]), int(p["Ny"])
    L, H   = p["L"], p["H"]
    # blockMeshDict
    (d / "system" / "blockMeshDict").write_text(foam_header("dictionary", "blockMeshDict") + f"""
scale   1;

vertices
(
    (0   0   0)     // 0
    ({L} 0   0)     // 1
    ({L} {H} 0)     // 2
    (0   {H} 0)     // 3
    (0   0   0.01)  // 4
    ({L} 0   0.01)  // 5
    ({L} {H} 0.01)  // 6
    (0   {H} 0.01)  // 7
);

blocks
(
    hex (0 1 2 3 4 5 6 7) ({Nx} {Ny} 1) simpleGrading (1 1 1)
);

boundary
(
    inlet
    {{
        type patch;
        faces ( (0 4 7 3) );
    }}
    outlet
    {{
        type patch;
        faces ( (1 2 6 5) );
    }}
    bottomWall
    {{
        type wall;
        faces ( (0 1 5 4) );
    }}
    topWall
    {{
        type wall;
        faces ( (3 7 6 2) );
    }}
    frontAndBack
    {{
        type empty;
        faces ( (0 3 2 1) (4 5 6 7) );
    }}
);
// ************************************************************************* //
""")
    # 0/U
    (d / "0" / "U").write_text(foam_header("volVectorField", "U") + f"""
dimensions      [0 1 -1 0 0 0 0];
internalField   uniform (0 0 0);
boundaryField
{{
    inlet        {{ type fixedValue; value uniform ({p["U_in"]} 0 0); }}
    outlet       {{ type zeroGradient; }}
    bottomWall   {{ type noSlip; }}
    topWall      {{ type noSlip; }}
    frontAndBack {{ type empty; }}
}}
// ************************************************************************* //
""")
    # 0/p
    (d / "0" / "p").write_text(foam_header("volScalarField", "p") + """
dimensions      [0 2 -2 0 0 0 0];
internalField   uniform 0;
boundaryField
{
    inlet        { type zeroGradient; }
    outlet       { type fixedValue; value uniform 0; }
    bottomWall   { type zeroGradient; }
    topWall      { type zeroGradient; }
    frontAndBack { type empty; }
}
// ************************************************************************* //
""")
    (d / "constant" / "transportProperties").write_text(
        foam_header("dictionary", "transportProperties") + f"\nnu  {nu:.6g};\n// ************************************************************************* //\n")
    write_control_dict(d / "system" / "controlDict",
                       "icoFoam", p["endTime"], p["deltaT"], int(p["writeInterval"]))
    write_fv_schemes_ico(d / "system" / "fvSchemes")
    write_fv_solution_ico(d / "system" / "fvSolution")

# ─── Case 3: Backward-Facing Step ────────────────────────────────────────────

def generate_bfs(p: dict):
    d    = CASES_DIR / "03_backward_step"
    nu   = p["U_in"] * p["h"] / p["Re"]
    h    = p["h"]       # step / inlet channel height
    H    = 2 * h        # full downstream height
    Lin  = p["L_in"]
    Ld   = p["L_down"]
    Nin  = int(p["Nx_in"])
    Nd   = int(p["Nx_down"])
    Ny   = int(p["Ny"])
    dz   = 0.01

    # 16 vertices (14 unique, 2 are aliases shared between blocks)
    # Block 0 (inlet): x=[−Lin, 0], y=[h, H]
    # Block 1 (downstream upper): x=[0, Ld], y=[h, H]
    # Block 2 (downstream lower): x=[0, Ld], y=[0, h]
    (d / "system" / "blockMeshDict").write_text(foam_header("dictionary", "blockMeshDict") + f"""
scale   1;

vertices
(
    ({-Lin} {h}  0   ) // 0  inlet bottom-left
    (0      {h}  0   ) // 1  step corner
    (0      {H}  0   ) // 2  top-left downstream
    ({-Lin} {H}  0   ) // 3  inlet top-left
    ({-Lin} {h}  {dz}) // 4
    (0      {h}  {dz}) // 5
    (0      {H}  {dz}) // 6
    ({-Lin} {H}  {dz}) // 7
    ({Ld}   {H}  0   ) // 8  outlet top
    ({Ld}   {h}  0   ) // 9  outlet mid
    ({Ld}   0    0   ) // 10 outlet bottom
    (0      0    0   ) // 11 step foot
    ({Ld}   {H}  {dz}) // 12
    ({Ld}   {h}  {dz}) // 13
    ({Ld}   0    {dz}) // 14
    (0      0    {dz}) // 15
);

blocks
(
    // Inlet channel
    hex (0 1 2 3 4 5 6 7)       ({Nin} {Ny} 1) simpleGrading (1 1 1)
    // Downstream upper (y=[h, H])
    hex (1 9 8 2 5 13 12 6)     ({Nd} {Ny} 1) simpleGrading (1 1 1)
    // Downstream lower (y=[0, h]) — recirculation zone
    hex (11 10 9 1 15 14 13 5)  ({Nd} {Ny} 1) simpleGrading (1 1 1)
);

boundary
(
    inlet
    {{
        type patch;
        faces ( (0 4 7 3) );
    }}
    outlet
    {{
        type patch;
        faces ( (9 8 12 13) (10 9 13 14) );
    }}
    topWall
    {{
        type wall;
        faces ( (3 7 6 2) (2 6 12 8) );
    }}
    bottomWall
    {{
        type wall;
        faces ( (11 10 14 15) );
    }}
    stepWall
    {{
        type wall;
        faces
        (
            (0 1 5 4)    // inlet channel floor (y=h, x∈[−Lin,0])
            (11 15 5 1)  // vertical step face  (x=0, y∈[0,h])
        );
    }}
    frontAndBack
    {{
        type empty;
        faces
        (
            (0 3 2 1) (1 2 8 9) (11 1 9 10)
            (4 5 6 7) (5 13 12 6) (15 14 13 5)
        );
    }}
);
// ************************************************************************* //
""")
    # 0/U — parabolic Poiseuille profile at inlet for smooth entry
    # Use uniform for simplicity
    (d / "0" / "U").write_text(foam_header("volVectorField", "U") + f"""
dimensions      [0 1 -1 0 0 0 0];
internalField   uniform (0 0 0);
boundaryField
{{
    inlet        {{ type fixedValue; value uniform ({p["U_in"]} 0 0); }}
    outlet       {{ type zeroGradient; }}
    topWall      {{ type noSlip; }}
    bottomWall   {{ type noSlip; }}
    stepWall     {{ type noSlip; }}
    frontAndBack {{ type empty; }}
}}
// ************************************************************************* //
""")
    # 0/p
    (d / "0" / "p").write_text(foam_header("volScalarField", "p") + """
dimensions      [0 2 -2 0 0 0 0];
internalField   uniform 0;
boundaryField
{
    inlet        { type zeroGradient; }
    outlet       { type fixedValue; value uniform 0; }
    topWall      { type zeroGradient; }
    bottomWall   { type zeroGradient; }
    stepWall     { type zeroGradient; }
    frontAndBack { type empty; }
}
// ************************************************************************* //
""")
    (d / "constant" / "transportProperties").write_text(
        foam_header("dictionary", "transportProperties") + f"\nnu  {nu:.6g};\n// ************************************************************************* //\n")
    write_control_dict(d / "system" / "controlDict",
                       "icoFoam", p["endTime"], p["deltaT"], int(p["writeInterval"]))
    write_fv_schemes_ico(d / "system" / "fvSchemes")
    write_fv_solution_ico(d / "system" / "fvSolution")

GENERATORS = {
    "01_lid_cavity":   generate_cavity,
    "02_channel_flow": generate_channel,
    "03_backward_step":generate_bfs,
}

# ─── Status helpers ───────────────────────────────────────────────────────────

def has_results(case_id: str) -> bool:
    d = CASES_DIR / case_id
    return any(
        p.is_dir() and p.name not in ("0", "constant", "system", "processor0")
        and re.match(r"^\d", p.name)
        for p in d.iterdir()
    ) if d.exists() else False

def case_status(case_id: str) -> str:
    log = CASES_DIR / case_id / "log.icoFoam"
    if not log.exists():
        return "[dim]not run[/dim]"
    text = log.read_text()
    if "FOAM FATAL" in text or "FOAM exiting" in text:
        return "[red]ERROR[/red]"
    if "End" in text:
        return "[green]done[/green]"
    return "[yellow]incomplete[/yellow]"

def last_residuals(case_id: str) -> dict:
    """Parse final time-step residuals from the log file."""
    log_file = CASES_DIR / case_id / "log.icoFoam"
    if not log_file.exists():
        return {}
    results = {}
    current_time = None
    for line in log_file.read_text().splitlines():
        m = re.match(r"^Time = (.+)$", line)
        if m:
            current_time = m.group(1)
            results[current_time] = {}
        m = re.search(r"Solving for (\w+), Initial residual = ([\d.eE+-]+), Final residual = ([\d.eE+-]+)", line)
        if m and current_time:
            results[current_time][m.group(1)] = {
                "init": float(m.group(2)), "final": float(m.group(3))
            }
    if not results:
        return {}
    last_time = list(results.keys())[-1]
    return {"time": last_time, "fields": results[last_time]}

# ─── Run OpenFOAM ─────────────────────────────────────────────────────────────

def run_command(cmd: list[str], cwd: Path, log_file: Path) -> int:
    env = foam_env()
    console.print(f"  [dim]$ {' '.join(cmd)}[/dim]")
    with open(log_file, "a") as lf:
        lf.write(f"\n{'='*60}\nCOMMAND: {' '.join(cmd)}\n{'='*60}\n")
        proc = subprocess.Popen(
            cmd, cwd=str(cwd), env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1
        )
        residual_pat = re.compile(
            r"Solving for (\w+), Initial residual = ([\d.eE+-]+)"
        )
        time_pat    = re.compile(r"^Time = (.+)$")
        courant_pat = re.compile(r"Courant Number mean: [\d.eE+-]+ max: ([\d.eE+-]+)")
        current_time = ""
        last_cfl     = ""
        for line in proc.stdout:
            lf.write(line)
            ls = line.rstrip()
            if (tm := time_pat.match(ls)):
                current_time = tm.group(1)
            elif (cm := courant_pat.search(ls)):
                last_cfl = cm.group(1)
                cfl_col  = "green" if float(last_cfl) < 0.5 else ("yellow" if float(last_cfl) < 0.9 else "red")
                console.print(
                    f"  t=[cyan]{current_time:>10}[/cyan]  CFL=[{cfl_col}]{last_cfl}[/{cfl_col}]",
                    end="\r"
                )
            elif "FOAM FATAL" in ls or "FOAM exiting" in ls:
                console.print(f"\n  [red]{escape(ls)}[/red]")
            elif (rm := residual_pat.search(ls)):
                res    = float(rm.group(2))
                colour = "green" if res < 1e-4 else ("yellow" if res < 1e-2 else "red")
                console.print(
                    f"  t=[cyan]{current_time:>10}[/cyan]  {rm.group(1):>3} init_res=[{colour}]{res:.2e}[/{colour}]",
                    end="\r"
                )
            elif ls.strip() == "End":
                console.print(f"\n  [green]Solver finished.[/green]")
        proc.wait()
    return proc.returncode

def run_case(case_id: str, p: dict):
    meta = CASE_META[case_id]
    d    = CASES_DIR / case_id
    console.print()
    console.print(Panel(f"[bold]{meta['name']}[/bold] — generating case files…",
                        style="blue"))

    # Generate files
    GENERATORS[case_id](p)
    save_params(case_id, p)

    # blockMesh
    log_bm = d / "log.blockMesh"
    log_bm.unlink(missing_ok=True)
    console.print("\n[bold]Step 1/2 · blockMesh[/bold]")
    rc = run_command(["blockMesh"], d, log_bm)
    if rc != 0:
        console.print("[red]blockMesh failed — check log.blockMesh[/red]")
        return

    # Solver
    log_solver = d / f"log.{meta['solver']}"
    log_solver.unlink(missing_ok=True)
    console.print(f"\n[bold]Step 2/2 · {meta['solver']}[/bold]")
    rc = run_command([meta["solver"]], d, log_solver)
    console.print()

    if rc == 0:
        show_results(case_id)
    else:
        console.print("[red]Solver encountered errors.[/red]")

# ─── Results display ──────────────────────────────────────────────────────────

def show_results(case_id: str):
    meta = CASE_META[case_id]
    r    = last_residuals(case_id)
    if not r:
        console.print("[dim]No residual data found.[/dim]")
        return

    p  = load_params(case_id)
    dv = derived(case_id, p)

    t = Table(title=f"Final residuals — t = {r['time']}", box=box.SIMPLE_HEAD,
              show_header=True, header_style="bold cyan")
    t.add_column("Field",            style="cyan")
    t.add_column("Init. residual",   justify="right")
    t.add_column("Final residual",   justify="right")
    t.add_column("Converged?",       justify="center")

    for field, v in r["fields"].items():
        ok = "[green]✓[/green]" if v["final"] < 1e-5 else "[red]✗[/red]"
        t.add_row(field, f"{v['init']:.2e}", f"{v['final']:.2e}", ok)
    console.print(t)

    # Physics insights
    insights = []
    if case_id == "01_lid_cavity":
        insights.append(f"Re = {p['Re']:.0f}  (nu = {dv['nu']:.4g} m²/s)")
        insights.append(f"Convective time scale: {dv['t_conv']:.3f} s")
        re = p["Re"]
        if re <= 100:
            insights.append("Expect: single centred vortex, laminar.")
        elif re <= 1000:
            insights.append("Expect: vortex shifted right-down, small secondary corners.")
        else:
            insights.append("Expect: strong secondary vortices at lower corners.")
    elif case_id == "02_channel_flow":
        insights.append(f"Re = {p['Re']:.0f}  (nu = {dv['nu']:.4g} m²/s)")
        insights.append(f"Entry length: L_e ≈ {dv['L_entry']:.3f} m  (domain is {p['L']} m)")
        insights.append(f"Fully-developed U_max = {dv['U_max']:.4g} m/s  (= 1.5 × U_in)")
        if p["L"] > dv["L_entry"]:
            insights.append("[green]✓ Channel long enough for full development.[/green]")
        else:
            insights.append("[yellow]⚠ Increase L or reduce Re for full Poiseuille profile.[/yellow]")
    else:
        insights.append(f"Re = {p['Re']:.0f}  (nu = {dv['nu']:.4g} m²/s, based on step height h)")
        xr = dv["X_reattach"]
        insights.append(f"Expected reattachment: X_r/h ≈ {xr/p['h']:.1f}  →  X_r ≈ {xr:.3f} m")
        if xr < p["L_down"]:
            insights.append("[green]✓ Reattachment zone captured in domain.[/green]")
        else:
            insights.append("[yellow]⚠ Increase L_down to capture reattachment.[/yellow]")

    if insights:
        console.print(Panel("\n".join(insights), title="[bold]Physics insight[/bold]",
                            border_style="green"))

# ─── UI Helpers ───────────────────────────────────────────────────────────────

def header():
    console.print()
    console.print(Rule("[bold cyan]FEUP FluidosI — OpenFOAM CFD Interface[/bold cyan]"))

def param_table(case_id: str, p: dict) -> Table:
    dv  = derived(case_id, p)
    tbl = Table(box=box.SIMPLE_HEAD, show_header=True, header_style="bold")
    tbl.add_column("#",           style="dim",    width=3)
    tbl.add_column("Parameter",   style="cyan",   min_width=18)
    tbl.add_column("Value",       justify="right",min_width=12)
    tbl.add_column("Description")

    rows_def = []
    if case_id == "01_lid_cavity":
        rows_def = [
            ("Re",          f"{p['Re']:.1f}",       "Reynolds number (= U_lid·L/nu)",    True),
            ("U_lid",       f"{p['U_lid']:.3g} m/s","Lid velocity",                      True),
            ("L",           f"{p['L']:.3g} m",      "Cavity side length",                True),
            ("N",           f"{int(p['N'])}×{int(p['N'])}","Mesh cells per side",        True),
            ("endTime",     f"{p['endTime']:.3g} s", "Simulation end time",              True),
            ("deltaT",      f"{p['deltaT']:.4g} s",  "Time step",                        True),
            ("—  nu",       f"{dv['nu']:.4g} m²/s", "Kinematic viscosity [derived]",    False),
            ("—  CFL_max",  f"{dv['CFL_max']:.2f}",  "Max Courant number [derived]",     False),
        ]
    elif case_id == "02_channel_flow":
        rows_def = [
            ("Re",          f"{p['Re']:.1f}",        "Reynolds number (= U_in·H/nu)",    True),
            ("U_in",        f"{p['U_in']:.3g} m/s",  "Inlet velocity (uniform)",         True),
            ("H",           f"{p['H']:.3g} m",       "Channel height",                   True),
            ("L",           f"{p['L']:.3g} m",       "Channel length",                   True),
            ("Nx × Ny",     f"{int(p['Nx'])}×{int(p['Ny'])}","Mesh cells",              True),
            ("endTime",     f"{p['endTime']:.3g} s",  "Simulation end time",             True),
            ("deltaT",      f"{p['deltaT']:.4g} s",   "Time step",                       True),
            ("—  nu",       f"{dv['nu']:.4g} m²/s",  "Kinematic viscosity [derived]",   False),
            ("—  CFL_max",  f"{dv['CFL_max']:.2f}",   "Max Courant number [derived]",    False),
            ("—  L_entry",  f"{dv['L_entry']:.3f} m", "Estimated entry length",          False),
        ]
    else:
        rows_def = [
            ("Re",          f"{p['Re']:.1f}",         "Reynolds number (= U_in·h/nu)",   True),
            ("U_in",        f"{p['U_in']:.3g} m/s",   "Inlet velocity",                  True),
            ("h",           f"{p['h']:.3g} m",        "Step / inlet channel height",      True),
            ("L_in",        f"{p['L_in']:.3g} m",     "Inlet channel length",             True),
            ("L_down",      f"{p['L_down']:.3g} m",   "Downstream length",                True),
            ("Nx_in/down",  f"{int(p['Nx_in'])}/{int(p['Nx_down'])}","Mesh: inlet/downstream",True),
            ("Ny",          f"{int(p['Ny'])}",         "Mesh: wall-normal cells",          True),
            ("endTime",     f"{p['endTime']:.3g} s",   "Simulation end time",              True),
            ("deltaT",      f"{p['deltaT']:.4g} s",    "Time step",                        True),
            ("—  nu",       f"{dv['nu']:.4g} m²/s",   "Kinematic viscosity [derived]",    False),
            ("—  CFL_max",  f"{dv['CFL_max']:.2f}",    "Max Courant number [derived]",     False),
            ("—  X_r",      f"{dv['X_reattach']:.3f} m","Expected reattachment length",   False),
        ]

    editable_idx = 0
    for (name, val, desc, editable) in rows_def:
        if editable:
            editable_idx += 1
            tbl.add_row(str(editable_idx), name, val, desc)
        else:
            tbl.add_row("", f"[dim]{name}[/dim]", f"[dim]{val}[/dim]", f"[dim]{desc}[/dim]")
    return tbl

EDITABLE_KEYS = {
    "01_lid_cavity":   ["Re","U_lid","L","N","endTime","deltaT"],
    "02_channel_flow": ["Re","U_in","H","L","Nx","Ny","endTime","deltaT"],
    "03_backward_step":["Re","U_in","h","L_in","L_down","Nx_in","Nx_down","Ny","endTime","deltaT"],
}

INT_KEYS = {"N", "Nx", "Ny", "Nx_in", "Nx_down", "writeInterval"}

def edit_params(case_id: str, p: dict) -> dict:
    keys  = EDITABLE_KEYS[case_id]
    while True:
        console.print()
        for i, k in enumerate(keys, 1):
            console.print(f"  [{i}] [cyan]{k}[/cyan] = {p[k]}")
        console.print("  [b] Back")
        choice = Prompt.ask("  Edit", default="b").strip().lower()
        if choice == "b":
            break
        try:
            idx = int(choice) - 1
            if not (0 <= idx < len(keys)):
                raise ValueError
        except ValueError:
            console.print("[red]  Invalid choice.[/red]")
            continue
        key = keys[idx]
        current = p[key]
        try:
            raw = Prompt.ask(f"  {key}", default=str(current))
            new_val = int(raw) if key in INT_KEYS else float(raw)
        except (ValueError, KeyboardInterrupt):
            console.print("[red]  Invalid value.[/red]")
            continue
        p[key] = new_val
        # If Re changed and we have a characteristic velocity & length, sync nu hint
        console.print(f"  [green]{key} = {p[key]}[/green]")
        # Recompute writeInterval if endTime or deltaT changed
        if key in ("endTime", "deltaT"):
            steps = max(1, int(p["endTime"] / p["deltaT"]))
            p["writeInterval"] = max(1, steps // 20)
            console.print(f"  [dim]writeInterval auto-set to {p['writeInterval']}[/dim]")
    return p

# ─── Case submenu ─────────────────────────────────────────────────────────────

def case_menu(case_id: str):
    meta = CASE_META[case_id]
    p    = load_params(case_id)

    while True:
        header()
        console.print(Panel(
            f"[bold]{meta['name']}[/bold]\n[dim]{meta['physics']}[/dim]\n\n"
            + meta["description"]
            + f"\n\n[dim]Ref: {meta['refs']}[/dim]",
            title=f"[bold cyan]{case_id}[/bold cyan]",
            border_style="blue",
        ))

        console.print(param_table(case_id, p))

        status = case_status(case_id)
        console.print(f"  Status: {status}")
        console.print()
        console.print("  [bold][r][/bold] Run simulation")
        console.print("  [bold][e][/bold] Edit parameters")
        console.print("  [bold][s][/bold] Show results / residuals")
        console.print("  [bold][c][/bold] Clean (delete results)")
        console.print("  [bold][d][/bold] Reset to defaults")
        console.print("  [bold][b][/bold] Back to main menu")
        console.print()

        choice = Prompt.ask("  Choice", default="b").strip().lower()

        if choice == "r":
            if has_results(case_id):
                if not Confirm.ask("  Results exist — re-run from scratch?", default=False):
                    continue
                clean_case(case_id)
            run_case(case_id, p)
            _ = Prompt.ask("\n  [dim]Press Enter to continue[/dim]", default="")

        elif choice == "e":
            p = edit_params(case_id, p)

        elif choice == "s":
            if not has_results(case_id):
                console.print("[yellow]  No results yet — run first.[/yellow]")
                time.sleep(1)
            else:
                console.print()
                show_results(case_id)
                _ = Prompt.ask("\n  [dim]Press Enter to continue[/dim]", default="")

        elif choice == "c":
            if Confirm.ask("  Delete all result directories?", default=False):
                clean_case(case_id)
                console.print("[green]  Cleaned.[/green]")
                time.sleep(0.8)

        elif choice == "d":
            if Confirm.ask("  Reset all parameters to defaults?", default=False):
                reset_params(case_id)
                p = load_params(case_id)
                console.print("[green]  Reset.[/green]")
                time.sleep(0.8)

        elif choice == "b":
            break

def clean_case(case_id: str):
    d = CASES_DIR / case_id
    for item in d.iterdir():
        if item.is_dir() and re.match(r"^\d", item.name) and item.name != "0":
            shutil.rmtree(item)
    for log in d.glob("log.*"):
        log.unlink(missing_ok=True)

# ─── Main menu ────────────────────────────────────────────────────────────────

CASE_ORDER = ["01_lid_cavity", "02_channel_flow", "03_backward_step"]

def main_menu():
    console.clear()
    while True:
        header()
        console.print()
        console.print("  [bold]Select a case to explore:[/bold]\n")

        tbl = Table(box=box.SIMPLE, show_header=False, padding=(0, 2))
        tbl.add_column("#",      style="bold cyan", width=4)
        tbl.add_column("Case",   min_width=28)
        tbl.add_column("Solver", style="dim", width=12)
        tbl.add_column("Re",     justify="right", width=8)
        tbl.add_column("Status", justify="right")

        for i, cid in enumerate(CASE_ORDER, 1):
            meta = CASE_META[cid]
            p    = load_params(cid)
            tbl.add_row(
                str(i),
                meta["name"],
                meta["solver"],
                str(int(p["Re"])),
                case_status(cid),
            )
        console.print(tbl)

        console.print()
        console.print("  [bold][q][/bold] Quit")
        console.print()
        choice = Prompt.ask("  Select", default="q").strip().lower()

        if choice == "q":
            console.print("\n[dim]Goodbye.[/dim]\n")
            break
        try:
            idx = int(choice) - 1
            if 0 <= idx < len(CASE_ORDER):
                case_menu(CASE_ORDER[idx])
            else:
                console.print("[red]  Invalid choice.[/red]")
        except ValueError:
            console.print("[red]  Invalid choice.[/red]")

# ─── Entry point ──────────────────────────────────────────────────────────────

def bootstrap():
    CASES_DIR.mkdir(parents=True, exist_ok=True)
    for cid in CASE_ORDER:
        (CASES_DIR / cid / "0").mkdir(parents=True, exist_ok=True)
        (CASES_DIR / cid / "constant").mkdir(parents=True, exist_ok=True)
        (CASES_DIR / cid / "system").mkdir(parents=True, exist_ok=True)
        if not config_path(cid).exists():
            save_params(cid, dict(DEFAULT_PARAMS[cid]))

if __name__ == "__main__":
    bootstrap()

    # CLI shortcut: python3 foamrun.py --run 1  (or 2, 3)
    if len(sys.argv) >= 3 and sys.argv[1] == "--run":
        try:
            idx  = int(sys.argv[2]) - 1
            cid  = CASE_ORDER[idx]
            p    = load_params(cid)
            clean_case(cid)
            run_case(cid, p)
        except (IndexError, ValueError):
            console.print(f"[red]Usage: foamrun.py --run [1|2|3][/red]")
            sys.exit(1)
    elif len(sys.argv) >= 2 and sys.argv[1] in ("--help", "-h"):
        console.print(Panel(
            "[bold]Usage:[/bold]\n"
            "  python3 foamrun.py            → interactive TUI\n"
            "  python3 foamrun.py --run N    → run case N directly (1=cavity, 2=channel, 3=step)\n\n"
            "[bold]Cases:[/bold]\n"
            "  1  Lid-Driven Cavity     (icoFoam)\n"
            "  2  Planar Poiseuille     (icoFoam)\n"
            "  3  Backward-Facing Step  (icoFoam)\n\n"
            "[bold]Results:[/bold]\n"
            "  OpenFOAM output written to cases/<case>/  — open with ParaView for 3D viz.",
            title="foamrun.py — FEUP FluidosI", border_style="cyan"
        ))
    else:
        main_menu()
