.PHONY: setup check data experiments evaluate report serve

JOBS ?= 3
export OMP_NUM_THREADS ?= 4

setup:            ## Install everything, including the GRU and API extras
	uv sync --all-extras

check:            ## Everything CI runs
	uv run ruff format --check .
	uv run ruff check .
	uv run mypy
	uv run pytest

data:             ## Raw CSVs -> labelled episodes and features (set LTOT_RAW_DIR)
	uv run ltot ingest
	uv run ltot features

experiments:      ## Cross-validate every model and ablation, JOBS at a time
	xargs -P $(JOBS) -L 1 uv run ltot cv < configs/experiments.txt

evaluate:         ## Score the locked test set, fit the final model, score the holdout
	uv run ltot test
	uv run ltot train
	uv run ltot submit

report:           ## Rebuild docs/results.md and its charts
	uv run ltot report

serve:            ## Run the scoring API on http://localhost:8000
	uv run uvicorn ltot.serving.api:create_app --factory --port 8000
