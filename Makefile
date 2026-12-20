.PHONY: test eval backtest decision export app all

test:
	uv run pytest tests/test_features_leakage.py -v

eval:
	uv run python -m src.evaluate_headline_metrics

backtest:
	uv run python -m src.rolling_backtest

decision:
	uv run python -m src.decision_layer

export:
	uv run python -m src.export_app_data

app:
	uv run streamlit run app/app.py

all: test eval backtest decision export