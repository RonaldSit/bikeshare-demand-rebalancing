# One command: `make all` (after `make data`) rebuilds every number in the README.
RAW_DIR ?= data/raw
INTERIM ?= data/interim
CITIES  ?= nyc toronto
PY      ?= python

.PHONY: all data ingest models analysis figures dashboard test ci clean

all: ingest models analysis figures dashboard

data:                ## download 2024 trips (both cities) and NOAA weather into $(RAW_DIR)
	RAW_DIR=$(RAW_DIR) bash scripts/fetch_data.sh

ingest:              ## raw trips -> station-hour parquet; NOAA -> hourly/daily weather
	@for c in $(CITIES); do \
	  if ls $(RAW_DIR)/$$c/* >/dev/null 2>&1; then \
	    $(PY) -m bikeshare.ingest  --city $$c --raw $(RAW_DIR)/$$c --out $(INTERIM)/$$c && \
	    $(PY) -m bikeshare.weather --city $$c --raw $(RAW_DIR)/weather --out $(INTERIM)/$$c ; \
	  else echo "skip $$c: no raw files in $(RAW_DIR)/$$c"; fi; done

models:              ## dbt build: staging -> intermediate -> marts, with data tests
	cd dbt && dbt build --profiles-dir . --vars '{interim_dir: "$(abspath $(INTERIM))"}'

analysis:            ## back-tests, policy evaluation, statistics -> outputs/
	$(PY) analysis/run_analysis.py

figures:             ## README charts
	$(PY) analysis/make_figures.py

dashboard:           ## single-file interactive dashboard
	$(PY) dashboard/build_dashboard.py

test:                ## unit tests
	$(PY) -m pytest -q

ci:                  ## what GitHub Actions runs: unit tests + full pipeline on synthetic fixtures
	$(PY) -m pytest -q
	rm -rf /tmp/bsr-ci && $(PY) tests/make_fixtures.py --out /tmp/bsr-ci/raw
	$(MAKE) ingest RAW_DIR=/tmp/bsr-ci/raw INTERIM=/tmp/bsr-ci/interim
	cd dbt && BIKESHARE_DUCKDB=/tmp/bsr-ci/ci.duckdb dbt build --profiles-dir . --vars '{interim_dir: "/tmp/bsr-ci/interim"}'
	$(PY) analysis/run_analysis.py --db /tmp/bsr-ci/ci.duckdb --quick --out /tmp/bsr-ci/outputs
	$(PY) analysis/make_figures.py --out /tmp/bsr-ci/outputs
	$(PY) dashboard/build_dashboard.py --out /tmp/bsr-ci/outputs --target /tmp/bsr-ci/index.html

clean:
	rm -rf $(INTERIM) warehouse/*.duckdb dbt/target dbt/logs
