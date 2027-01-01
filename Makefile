.PHONY: check demo research
check:
	ruff check .
	ruff format --check .
	OMP_NUM_THREADS=1 python -m pytest -q
demo:
	python -m volume study --out runs/demo
research:
	for seed in 17 23 41; do python -m volume study --seed $$seed --out runs/seed-$$seed || exit 1; done
	python -m volume.report runs/seed-17 runs/seed-23 runs/seed-41 --out runs/report

# Local replay only. Explicit acquisition and training are separate steps.
MRI_ROOT ?= data/real
SITE17 ?= runs/site17
SITE23 ?= runs/site23
AUDIT_DIR ?= runs/mri-validation

.PHONY: validate-mri validate-phantoms
validate-mri:
	@test -f "$(MRI_ROOT)/blocks/split.json" && test -f "$(SITE17)/aggregate.json" && test -f "$(SITE23)/aggregate.json" || { echo "Prepare both trials as described in docs/transfer.md"; exit 1; }
	mkdir -m 700 "$(AUDIT_DIR)"
	python -m volume.geometry "$(MRI_ROOT)" "$(SITE17)" > "$(AUDIT_DIR)/seed-17.json"
	python -m volume.geometry "$(MRI_ROOT)" "$(SITE23)" > "$(AUDIT_DIR)/seed-23.json"
	python -m volume.calibration "$(MRI_ROOT)" "$(SITE17)/combined.pt" "$(AUDIT_DIR)/calibration"
	python -m volume.calibration_plot "$(AUDIT_DIR)/calibration"

validate-phantoms:
	python -m volume.stress runs/seed-17/combined.pt --out runs/stress
	cp results/stress/legacy.json runs/stress/
	python -m volume.stress_plot runs/stress
