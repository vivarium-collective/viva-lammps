from pathlib import Path
import importlib.util
import pytest
def leaf():
    path=Path(__file__).resolve().parents[1]/"pbg_lammps/native/__init__.py"
    s=importlib.util.spec_from_file_location("native_provider",path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def test_manifest(tmp_path):
    script=tmp_path/"model.in";script.touch();m=leaf()
    p=m.prepare_manifest(tmp_path/"md.cfg",script,count=64,dt=.005,bounds=[(0,8),(0,8)],controls=["ax","bx"])
    assert p.read_text().splitlines()[-1]=="ax bx"
    with pytest.raises(ValueError):m.prepare_manifest(p,script,count=64,dt=.005,bounds=[(0,8),(0,8)],controls=["bad;command"])
    with pytest.raises(ValueError):m.prepare_manifest(p,script,count=64,dt=.005,bounds=[(0,8),(0,8)],controls=["ax","ax"])
