"""Compile the optional native statistical kernels beside their historical callers."""
import subprocess
from pathlib import Path

ROOT=Path(__file__).resolve().parent

def main():
    for source,destination in [
        ("training/saip6/boot.c","training/saip6/r6boot.so"),
        ("results/round8_unified_maintable/stat.c","results/round8_unified_maintable/bootstrap8.so"),
        ("safeproj_gate_audit/code/weighted_auc.cpp","safeproj_gate_audit/runtime/weighted_auc.so"),
        ("safeproj_gate_audit/code/legacy_metrics.cpp","safeproj_gate_audit/runtime/legacy_metrics.so"),
    ]:
        target=ROOT/destination
        target.parent.mkdir(parents=True,exist_ok=True)
        compiler="c++" if source.endswith("cpp") else "cc"
        subprocess.run([compiler,"-O3","-fPIC","-shared",str(ROOT/source),"-o",str(target),"-lm"],check=True)

if __name__=="__main__":
    main()
