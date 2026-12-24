.PHONY: smoke test stats audit bench exact all

smoke:
	python scripts/run_smoke.py

test:
	python -m unittest discover -s tests -v

stats:
	python analysis/recompute_stats.py

audit:
	python analysis/audit_tables.py

bench:
	python scripts/run_benchmarks.py --suite all --mode fast

exact:
	python scripts/run_exact_scalability.py --mode fast

all: test stats audit smoke bench exact
