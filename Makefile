# One-command tasks. Run `make setup` once, then e.g. `make test` or `make notebook`.
# The challenge is complete (13 rounds); `suggest` and `log` are how each week's queries were produced.
PY ?= python
WEEK ?=

.PHONY: setup setup-lock test notebook suggest log check

setup:          ## install the package (editable) with test and notebook tools
	$(PY) -m pip install -e '.[dev]'

setup-lock:     ## install the exact tested versions
	$(PY) -m pip install -r requirements-lock.txt && $(PY) -m pip install -e . --no-deps

test:           ## run the test suite
	$(PY) -m pytest -q

notebook:       ## re-execute the analysis notebook in place (also refreshes figures/progress.png)
	cd notebooks && $(PY) -m jupyter nbconvert --to notebook --execute --inplace bbo_capstone.ipynb

suggest:        ## print the queries for week N from the data before it: make suggest WEEK=N
	@test -n "$(WEEK)" || (echo "usage: make suggest WEEK=N" && exit 1)
	$(PY) scripts/suggest_next.py --week $(WEEK)

log:            ## print and log week N's queries to data/predictions_log.csv
	@test -n "$(WEEK)" || (echo "usage: make log WEEK=N" && exit 1)
	$(PY) scripts/suggest_next.py --week $(WEEK) --log

check: test notebook   ## everything CI runs
