EXTRAS ?= dev
PYTHON ?= python3
RUN = $(if $(wildcard .venv/bin/python),.venv/bin/python,$(PYTHON))
export PATH := $(CURDIR)/.venv/bin:$(PATH)
export PYTHONPATH := src:$(PYTHONPATH)
export MPLBACKEND := Agg
export OMP_NUM_THREADS ?= 1
.PHONY: setup data train evaluate forecast eval app api test all notebooks
setup:
	$(PYTHON) -m venv .venv
	.venv/bin/python -m pip install -e '.[$(EXTRAS)]'
data:
	$(RUN) scripts/download_data.py
train: data
	$(RUN) -m uplift.run
evaluate: train
	$(RUN) -c 'import json; print(json.dumps(json.load(open("reports/results.json"))["metrics"], indent=2))'
eval forecast: evaluate
notebooks: train
	$(RUN) scripts/execute_notebooks.py
app:
	$(RUN) -m streamlit run app/dashboard.py
api:
	$(RUN) -m uvicorn app.api:app
test:
	$(RUN) -m pytest -q
all: notebooks test
