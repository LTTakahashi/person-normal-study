"""Check this repository against its registration. Uses the standard library only, so it runs before installation.

1. The registered protocol files match the hashes registered on OSF.
2. The code manifest in section 9 of the registration hashes to the value printed there, and every file it lists still
   matches.
3. Each module that ran on the real data, registered or exploratory (Amendment 2), matches the hash it was frozen
   at before its run. module_b.py is the one
   exception: a change to two output labels was made after its run (docs/provenance.md, section 3). The frozen run
   version is in the git history.

Usage:  python scripts/verify_registration.py          (exit code 0 = all checks pass)
"""
from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PROTOCOL = {  # OSF r346m (2026-11-22 21:32:14 UTC), 92kws (2026-11-26 18:31:45 UTC), rf97d (2026-11-27 00:54:32 UTC)
    "prereg/preregistration.md": "787410d6b4eede94a97257cc15fbe4d348668f9edefcac9b67a34ed719e8c5bd",
    "prereg/amendment_01_gala.md": "1004f21f1b776bb6c8fc8c0f9e39ec6e3f70cfa87ab61cfed247c4c32b19651e",
    "prereg/open_definitions_for_signoff.md": "e3eed6139b59ce4c188119852daf86a7219e1550b2daa42804208149feb1fddc",
    "prereg/amendments.md": "91b267af84a441662819193fcf4d181f0d7ae10976a8a734a5835eb4f9c2fd7d",
    "prereg/amendment_02_exploratory.md": "2431c8cdba107d944c6afbced142364ca625d6637f1bbe4bc7cc6924ca6c589f",   # OSF rf97d
}
MANIFEST_SHA = "60ee62788357d4186453d9410330fbf0084a51fd4e19988700f1bd94b1a34935"

FREEZES = {  # file: (hash at the real run, where the freeze is recorded)
    "src/pnstudy/module_a.py": ("9670a4d0db037868104d11d9385a4ca12f519238250e77bcae2660b7b9c36f85", "docs/moduleA/methods.md"),
    "src/pnstudy/feng_sample.py": ("af4458d5ee29016aa1eeda88bfa8465a23ee8ddc778256a6a079aa936d72e30f", "docs/moduleA/methods.md"),
    "src/pnstudy/sensing_models.py": ("359faa32a52a8d7f2f981609a22de56e8c1d93a7917639cff146fbc271db11e0", "docs/moduleA/methods.md"),
    "src/pnstudy/gala_sample.py": ("a4130abf167c71453d21d27aa105f12b1ee74b0e523869d366f14cf915166374", "results/moduleA/gala/q1_gala_verdict.md"),
    "src/pnstudy/module_a_gala.py": ("c6335e0e2e1fe6f55a0429455cfc269f186de36ab963f661d2f04819113f8b31", "results/moduleA/gala/q1_gala_verdict.md"),
    "src/pnstudy/module_c.py": ("4d5375927824f5f9913b21c5bbe7aa34f25836dc83f70dc29754a88b5e279439", "results/moduleC/q3_verdict.md"),
    "src/pnstudy/module_d.py": ("2154f7a903d7cdc79b422d693d5d70f61265ed6d6c8e61582dee68132e68c4c6", "results/moduleD/run_info.csv"),
    "src/pnstudy/module_e.py": ("2ef8de876754e0e26e25f9a52c971a7336b3635323091aff92ae01a87fb0e720", "results/moduleE/q5_verdict.md"),
    "src/pnstudy/module_f.py": ("0d8ede6e0538f6a395f1b37dc7ad7c30b6229cdd00e4e5ead7fc5f03cdcb7485", "results/moduleF/q6_verdict.md"),
}
EXPLORATORY_FREEZES = {  # Amendment 2 (OSF rf97d): frozen before the single real run of each analysis
    "src/pnstudy/explore_expiry.py": ("81082340cf635944e90acdd2fe7df02cd3c055b08bbd29e7ad3ddefdae0b5c80", "docs/exploratory/expiry/methods.md"),
    "src/pnstudy/explore_crossover.py": ("66e2c3ac2f49b36fff2c1e4210d0d262787936284f14eef50451da78acb4fc86", "docs/exploratory/crossover/methods.md"),
    "src/pnstudy/explore_ladder.py": ("fdd8fa9cfdbb734ac262eb640687a6785d8d60005098795f27fd6e95f4186c1c", "docs/exploratory/ladder/methods.md"),
    "src/pnstudy/explore_feng.py": ("5b3bd95b4a66c7cf2cdbc754dce4e8a2a249e1ea991ed0bd1f544c9581d5bb63", "docs/exploratory/feng/methods.md"),
    "scripts/feng/run_n7.py": ("4f755064a365e8bb3ae556f9366ded249886cbf40ebf5756bfd58c128b9b0034", "docs/exploratory/feng/methods.md"),
    "scripts/feng/run_released.py": ("31f863220b8d0a06a68b7413abe6f368b91721a9042adf905879fb12b289c4ce", "docs/exploratory/feng/methods.md"),
}
MODULE_B = ("src/pnstudy/module_b.py",
            "972bfad24eaa6a4bdebf0e0a3057e1726e8f427840debb96e52fbbbc18c9bd7b",   # frozen, ran on the real data
            "27f3af4acb0315bdcfaa7f8ad917ccbb729f2e61b521420a499087038ecde8f2")   # after the label-only change


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    fails = []

    def check(ok: bool, label: str):
        print(("ok    " if ok else "FAIL  ") + label)
        if not ok:
            fails.append(label)

    for rel, h in PROTOCOL.items():
        check(sha(ROOT / rel) == h, f"protocol  {rel}")

    text = (ROOT / "prereg/preregistration.md").read_text(encoding="utf-8")
    sec = text.split("## 9. Code", 1)[1]
    block = re.search(r"```\n(.*?)```", sec, re.S).group(1)
    check(hashlib.sha256(block.encode()).hexdigest() == MANIFEST_SHA, "manifest  section 9 block hashes to the registered value")
    lines = [ln.split(None, 1) for ln in block.strip().splitlines()]
    for h, rel in lines:
        check(sha(ROOT / rel.strip()) == h, f"manifest  {rel.strip()}")

    for rel, (h, where) in FREEZES.items():
        recorded = h[:8] in (ROOT / where).read_text(encoding="utf-8")
        check(sha(ROOT / rel) == h and recorded, f"freeze    {rel} (recorded in {where})")
    for rel, (h, where) in EXPLORATORY_FREEZES.items():
        recorded = h[:8] in (ROOT / where).read_text(encoding="utf-8")
        check(sha(ROOT / rel) == h and recorded, f"freeze    {rel} (exploratory; recorded in {where})")
    rel, frozen, current = MODULE_B
    check(frozen[:8] in (ROOT / "docs/moduleB/methods.md").read_text(encoding="utf-8"),
          f"freeze    {rel} run version {frozen[:8]} (recorded in docs/moduleB/methods.md)")
    check(sha(ROOT / rel) == current, f"freeze    {rel} is the label-only revision {current[:8]}")

    print(f"\n{len(lines)} manifest files; {len(fails)} failure(s)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
