# Usage:  make help
PY ?= python3
.PHONY: help verify test reanalyze parse-pathb all-checks
help:
	@echo "make verify       check every shipped file against MANIFEST.sha256"
	@echo "make test         27 checks of the numbers the paper quotes against the shipped results (about 3 s)"
	@echo "make reanalyze    re-run scripts/calc.py into a scratch folder and compare every table byte for byte (about 1 min)"
	@echo "make parse-pathb  re-parse results/pathb/pathb_cell139_stdout.txt into the Path B CSVs"
	@echo "make all-checks   verify + test + reanalyze"
verify:
	sha256sum -c MANIFEST.sha256 --quiet && echo "all files match MANIFEST.sha256"
test:
	$(PY) tests/test_repo.py
reanalyze:
	RUN_SLOW=1 $(PY) tests/test_repo.py Reproduce -v
parse-pathb:
	$(PY) scripts/parse_pathb_log.py
all-checks: verify test reanalyze
