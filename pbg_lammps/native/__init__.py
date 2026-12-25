"""Opt-in C ABI provider for existing LAMMPS model scripts, fixed atom IDs.

Build on demand against the installed LAMMPS library and process-bigraph ABI.
No alternate MD implementation. Python is only used before native launch.
"""
from pathlib import Path
import json, subprocess, re

def build_module(output):
    import lammps, process_bigraph.native as abi
    root=Path(lammps.__file__).parent
    output=Path(output).resolve();output.parent.mkdir(parents=True,exist_ok=True)
    subprocess.run(["g++","-std=c++17","-O3","-fPIC","-shared",str(Path(__file__).with_name("module.cpp")),
      "-I",str(Path(abi.__file__).parent),"-I",str(root/"include"),"-L",str(root),f"-Wl,-rpath,{root}","-llammps","-o",str(output)],check=True)
    return output

def prepare_manifest(path,script,*,count,dt,bounds,controls):
    """Trusted script must integrate a fixed atom count, periodic 2D/3D box.
    Control names are declared equal-style numeric LAMMPS variables.
    """
    script=Path(script).resolve();path=Path(path).resolve()
    if not script.is_file() or count<1 or dt<=0 or len(bounds) not in (2,3) or not controls:
        raise ValueError("invalid native LAMMPS manifest")
    if any(not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,63}",c) for c in controls):raise ValueError("invalid control name")
    if len(set(controls))!=len(controls) or any(hi<=lo for lo,hi in bounds):raise ValueError("invalid variables or box")
    path.write_text(f"{json.dumps(str(script))} {count} {len(bounds)} {dt:.17g} {len(controls)}\n"+
       " ".join(f"{lo:.17g} {hi-lo:.17g}" for lo,hi in bounds)+"\n"+" ".join(controls)+"\n")
    return path
