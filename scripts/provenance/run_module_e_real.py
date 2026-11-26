"""Single registered real-data run of Module E (Q5). Writes aggregate files only."""
import hashlib, resource, sys, time
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
from pnstudy import module_e as me
from pnstudy.module_b import completers

ROOT = Path("/home/luiztakahashi/projects/research/person-normal-study")
DER = ROOT / "data" / "derived"
OUT = Path(sys.argv[1])
REG = {"person_week.parquet": "a3f959e6801084da742f463d82119bf423eeba448bb6596f25eb3ec383f7103b",
       "person_day.parquet": "56311df8a21a26deb51d4f7142bd05a385a583dc0f57b6cb76a274ddebcdc62a"}

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

t0 = datetime.now(timezone.utc)
checks = {k: sha(DER / k) == v for k, v in REG.items()}
assert all(checks.values()), checks
code_sha = sha(me.__file__)
pw = pd.read_parquet(DER / "person_week.parquet", columns=me.PW_COLUMNS)
pdd = pd.read_parquet(DER / "person_day.parquet", columns=me.PD_COLUMNS)
comp = completers(pw)
out = me.run_module_e(pw, pdd, n_boot=me.N_BOOT, seed=me.SEED, completer_ids=comp)
t1 = datetime.now(timezone.utc)
info = (f"Real-data run: started {t0:%Y-%m-%dT%H:%M:%SZ}, finished {t1:%Y-%m-%dT%H:%M:%SZ}; "
        f"module_e.py sha256 {code_sha}; input hashes match the registration: {all(checks.values())}; "
        f"n_boot {me.N_BOOT}, seed {me.SEED}, r(one week) {me.R_ONE_WEEK}.")
paths = me.write_outputs(out, str(OUT), info)
meta_lines = ["# Module E run log", "", info, "",
              f"Completers (B5) among all IDs: {len(comp)} (count only).", "",
              "| Run | People | B16 SD (pooled pre-remote first-of-week answers) |", "|---|---|---|"]
for k, v in out["meta"].items():
    meta_lines.append(f"| {k} | {v['n_people']} | {v['sd_b16']:.4f} |")
nb = out["meta"]["main"]["n_base_dist"]
meta_lines += ["", "Valid winter-2020 pre-remote baseline weeks per evaluable person-feature (place features, main common set): "
               + ", ".join(f"{int(k)} weeks: {v}" for k, v in sorted(nb.items())), "",
               f"Peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024:.0f} MB."]
(OUT / "run_log.md").write_text("\n".join(meta_lines) + "\n")
print(info)
print("\n".join(meta_lines[4:]))
