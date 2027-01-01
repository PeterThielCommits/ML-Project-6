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
