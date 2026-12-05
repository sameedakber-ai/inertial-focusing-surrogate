# One command reproduces everything: `make all` (data download, experiments, report).
# The Su et al. (2021) ESI archive may need a one-time browser download; see
# scripts/download_data.py and docs/DECISIONS.md.

UV      ?= uv
IFS     := $(UV) run --frozen ifs
CONFIG  ?= configs/default.yaml
ARGS    := --config $(CONFIG)

.PHONY: all sync download data e0 e1 e2 e3 e4 report check-docs test lint format

all: data e0 e1 e2 e3 e4 report

sync:
	$(UV) sync --frozen

download: sync      ## fetch and verify the Su et al. databases and the MF-lift checkpoints
	$(UV) run --frozen python scripts/download_data.py --config $(CONFIG)

data: download      ## features from the duct solver, converted lift coefficients
	$(IFS) data $(ARGS)

e0: sync            ## duct-solver verification and reproduction
	$(IFS) e0 $(ARGS)

e1: sync            ## deep ensembles, calibration, out-of-distribution test
	$(IFS) e1 $(ARGS)

e2: sync            ## equivariance, extra features, log-magnitude loss, drift matrix
	$(IFS) e2 $(ARGS)
	$(IFS) e2-posthoc $(ARGS)   # post hoc: baseline with a longer training budget

e3: sync            ## focusing positions with uncertainty
	$(IFS) e3 $(ARGS)

e4: sync            ## uncertainty-aware inverse design
	$(IFS) e4 $(ARGS)

report: sync        ## figures, results/summary.json, README and RESULTS_SUMMARY, consistency check
	$(IFS) report $(ARGS)
	$(IFS) check-docs $(ARGS)

check-docs: sync
	$(IFS) check-docs $(ARGS)

test: sync
	$(UV) run --frozen pytest

lint: sync
	$(UV) run --frozen ruff check .
	$(UV) run --frozen ruff format --check .

format: sync
	$(UV) run --frozen ruff format .
