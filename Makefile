# Reproduction pipeline. Every real-data target needs the Kaggle archive (see data/README.md).
#   make install          install the package and pinned dependencies
#   make test             test suite (simulated data only)
#   make data             check the archive hash, rebuild the analysis tables
#   make check-data       rebuilt tables against the registered hashes (data/SHA256SUMS)
#   make simulations      simulation-only outputs (no participant data)
#   make reproduce        data + every registered module, into $(OUT)
PYTHON  ?= python
ARCHIVE ?= archive.zip
DERIVED ?= data/derived
OUT     ?= results

.PHONY: exploratory-expiry exploratory-crossover exploratory-ladder exploratory-feng posthoc posthoc-coverage install test globem-dry verify-protocol check-archive check-data simulations data module-a module-a-gala module-b module-c module-d module-e module-f reproduce

install:
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install -e . --no-deps

test:
	MPLBACKEND=Agg $(PYTHON) -m pytest tests

globem-dry:
	$(PYTHON) -m pnstudy.globem --simulate --out /tmp/globem_dry --n-boot 200

verify-protocol:
	$(PYTHON) scripts/verify_registration.py

check-archive:
	grep ' archive.zip$$' data/SHA256SUMS | sha256sum -c -

check-data:
	grep ' data/derived/' data/SHA256SUMS | sha256sum -c -

simulations:
	$(PYTHON) scripts/run_simulations.py --out $(OUT)

data: check-archive
	$(PYTHON) -m pnstudy.data.build_person_week --archive $(ARCHIVE) --out $(DERIVED) --calendar $(DERIVED)/calendar_terms.csv

module-a:
	$(PYTHON) scripts/run_module_a.py --root . --out $(OUT)/moduleA

module-a-gala:
	$(PYTHON) -m pnstudy.module_a_gala --root . --out $(OUT)/moduleA/gala --stage full

module-b:
	$(PYTHON) scripts/run_module_b.py --derived $(DERIVED) --out $(OUT)/moduleB

module-c:
	$(PYTHON) -m pnstudy.module_c --derived $(DERIVED) --out $(OUT)/moduleC

module-d:
	$(PYTHON) -m pnstudy.module_d --data $(DERIVED) --out $(OUT)/moduleD

module-e:
	$(PYTHON) scripts/run_module_e.py --derived $(DERIVED) --out $(OUT)/moduleE

module-f:
	$(PYTHON) -m pnstudy.module_f --data $(DERIVED) --out $(OUT)/moduleF

# --- Amendment 2 (exploratory; OSF rf97d). Each analysis was run once on the real data. ---
XOUT      ?= results/exploratory
FENG_DATA ?= healthcare_data.csv
FENG_CODE ?= ../Study_MentalHealth_Forecasting
FENG_WORK ?= ../n7_private_work

exploratory-expiry:
	$(PYTHON) -m pnstudy.explore_expiry --derived $(DERIVED) --out $(XOUT)

exploratory-crossover:
	$(PYTHON) -m pnstudy.explore_crossover --derived $(DERIVED) --out $(XOUT)

exploratory-ladder:
	$(PYTHON) -m pnstudy.explore_ladder --derived $(DERIVED) --out $(XOUT)

# needs scikit-learn 1.6.1 and PyTorch; the work folder holds participant-level copies: keep it outside the repository
exploratory-feng:
	$(PYTHON) scripts/feng/run_n7.py --data $(FENG_DATA) --code $(FENG_CODE) --calendar $(DERIVED)/calendar_terms.csv --work $(FENG_WORK) --out $(XOUT)/N7_feng

posthoc:
	$(PYTHON) scripts/posthoc/n6_followup.py --derived $(DERIVED) --out results/posthoc/N6_followup

# needs the Feng data file
posthoc-coverage:
	$(PYTHON) scripts/posthoc/benchmark_coverage.py --derived $(DERIVED) --feng $(FENG_DATA) --out results/posthoc/benchmark_coverage

reproduce: data check-data module-a module-a-gala module-b module-c module-d module-e module-f
