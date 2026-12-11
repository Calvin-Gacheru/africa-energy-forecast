.PHONY: data backtest forecast dashboard install test lint all clean gate repro mlflow-ui monitor

install:
	pip install -e ".[dev,mlops]"

data:
	python -m energy.data

backtest:
	python -m energy.backtest

forecast:
	python -m energy.forecast

dashboard:
	python -m energy.dashboard

all: data backtest forecast dashboard

gate:
	python -m energy.quality_gate

repro:
	dvc repro

mlflow-ui:
	mlflow ui --backend-store-uri sqlite:///mlflow.db

monitor:
	python -m energy.monitoring

test:
	pytest -q

lint:
	ruff check src tests

clean:
	rm -rf data models logs mlruns mlflow.db reports/*.json reports/*.png reports/*.html .pytest_cache
