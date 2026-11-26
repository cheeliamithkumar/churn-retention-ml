PY ?= python3
export PYTHONPATH := src

.PHONY: install data train test lint serve docker score web all

install:            ## install pinned dependencies
	$(PY) -m pip install -r requirements-dev.txt

data:               ## download the raw dataset (idempotent)
	$(PY) -c "import yaml; from churn.data import download; c=yaml.safe_load(open('config.yaml'))['data']; download(c['url'], c['raw_path'])"

train: data         ## CV model selection, calibration, threshold tuning, report + figures
	$(PY) -m churn.train

test:               ## unit + API tests
	$(PY) -m pytest -q

lint:
	ruff check src tests

serve:              ## real-time API on http://localhost:8000/docs
	uvicorn churn.api:app --app-dir src --host 0.0.0.0 --port 8000

score:              ## batch-score a CSV:  make score IN=new.csv OUT=scored.csv
	$(PY) -m churn.predict $(IN) $(OUT)

web:                ## export the model for the browser demo in docs/
	$(PY) -m churn.export_web

docker:
	docker build -t churn-retention-api .

all: install train test
