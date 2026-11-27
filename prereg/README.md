# Pre-registration and amendments

These files are the study's protocol. Each is **byte-identical** to the copy registered on OSF, so its SHA-256 can be checked against the registration.

| File | What it is | Registered | SHA-256 |
|---|---|---|---|
| [`preregistration.md`](preregistration.md) | The pre-registration: predictions Q1–Q6, definitions, analyses, verdict rules | [osf.io/r346m](https://osf.io/r346m), 2026-11-22 21:32 UTC | `787410d6b4eede94a97257cc15fbe4d348668f9edefcac9b67a34ed719e8c5bd` |
| [`preregistration_sha256.txt`](preregistration_sha256.txt) | Hash and time the pre-registration was frozen | osf.io/r346m | `9756e462fbacbe56d0ca8c9851a474022e2dcdc8edaa2760fdbc0da94f5696b8` |
| [`open_definitions_for_signoff.md`](open_definitions_for_signoff.md) | Operational definitions A1–A5 and B1–B21, signed off before registration | osf.io/r346m | `e3eed6139b59ce4c188119852daf86a7219e1550b2daa42804208149feb1fddc` |
| [`amendment_01_gala.md`](amendment_01_gala.md) | Amendment 1: the Gala et al. (2026) task in Q1, written 22 Nov before any Gala sample existed | [osf.io/92kws](https://osf.io/92kws), 2026-11-26 18:31 UTC | `1004f21f1b776bb6c8fc8c0f9e39ec6e3f70cfa87ab61cfed247c4c32b19651e` |
| [`amendments.md`](amendments.md) | Decision log: operational choices fixed before each real-data run | osf.io/92kws | `91b267af84a441662819193fcf4d181f0d7ae10976a8a734a5835eb4f9c2fd7d` |
| [`amendment_02_exploratory.md`](amendment_02_exploratory.md) | Amendment 2: seven exploratory analyses (N1–N7) of what sensing adds beyond identity, calendar and answer history. Written after all registered results were read; it changes no registered verdict | [osf.io/rf97d](https://osf.io/rf97d), 2026-11-27 00:54 UTC | `2431c8cdba107d944c6afbced142364ca625d6637f1bbe4bc7cc6924ca6c589f` |

To check a file, run `sha256sum prereg/*.md prereg/*.txt` and compare with the table and with the files on OSF.

## Links inside the registered files

`open_definitions_for_signoff.md` and `amendments.md` were written in the analysis workspace. They link to other documents through workspace references of the form `{{artifact:<id>}}`. These references do not resolve on GitHub. They are left as written so the files stay identical to the registered copies. The table maps each reference to its file in this repository.

| In file | Reference id | Repository file | Note |
|---|---|---|---|
| `open_definitions_for_signoff.md` | `0be6b6c6-0346-42e8-a142-bfa739b32691` | [`docs/benchmarks/plan_claims_check.csv`](../docs/benchmarks/plan_claims_check.csv) | earlier version of this file; the repository holds the current one |
| `open_definitions_for_signoff.md` | `5495504c-c9c6-4cfa-9ba1-033352282d61` | [`docs/benchmarks/benchmark_specs.md`](../docs/benchmarks/benchmark_specs.md) | earlier version of this file; the repository holds the current one |
| `open_definitions_for_signoff.md` | `8a56075b-fdf6-4684-8277-01af196b6e66` | [`docs/stage0/stage0_verification.md`](../docs/stage0/stage0_verification.md) | identical file |
| `open_definitions_for_signoff.md` | `cfc8a081-1aef-4408-a227-b83a1eff5b59` | [`results/simulation/pdf_table_check.csv`](../results/simulation/pdf_table_check.csv) | identical file |
| `open_definitions_for_signoff.md` | `f203a2bc-9e8f-4dc0-a566-30955bc4a09f` | [`docs/methods/methods_code.md`](../docs/methods/methods_code.md) | identical file |
| `open_definitions_for_signoff.md` | `f21389f4-da50-42b9-8d23-d9eaeca7ecc4` | [`docs/stage0/derivation_rules.md`](../docs/stage0/derivation_rules.md) | identical file |
| `open_definitions_for_signoff.md` | `f21b8fa8-89e6-4738-afb1-79a451f0eb35` | [`results/simulation/recovery_summary.csv`](../results/simulation/recovery_summary.csv) | identical file |
| `amendments.md` | `33d68eaa-b9d4-44f0-b473-1d100e09ef19` | [`docs/moduleB/methods.md`](../docs/moduleB/methods.md) | identical file |
| `amendments.md` | `626e48c2-8a66-4ac8-ac54-823a23c95e90` | [`docs/moduleA/methods.md`](../docs/moduleA/methods.md) | earlier version of this file; the repository holds the current one |
| `amendments.md` | `e061d2f8-45dc-4adc-ae8a-3c5a55199619` | [`docs/moduleA/deviations.md`](../docs/moduleA/deviations.md) | earlier version of this file; the repository holds the current one |
| `amendments.md` | `ed28db02-d049-4662-9949-98b3158cec4e` | [`docs/moduleB/deviations.md`](../docs/moduleB/deviations.md) | identical file |
