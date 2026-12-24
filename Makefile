.PHONY: smoke test stats audit all

smoke:
	python scripts/run_smoke.py

test:
	python -m unittest discover -s tests -v

stats:
	python analysis/recompute_stats.py

audit:
	python analysis/audit_tables.py

all: test stats audit smoke
