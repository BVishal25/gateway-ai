.PHONY: install run dashboard test test-unit test-integration lint benchmark up down logs clean

UV := uv

install:
	$(UV) sync --extra dev --extra dashboard --python 3.12

run:
	$(UV) run uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

dashboard:
	$(UV) run streamlit run dashboard/app.py --server.port 8501

test:
	$(UV) run pytest -v

test-unit:
	$(UV) run pytest tests/unit -v

test-integration:
	$(UV) run pytest tests/integration -v

lint:
	$(UV) run ruff check app benchmarks dashboard tests

benchmark:
	$(UV) run python -m benchmarks.run_benchmark

up:
	docker compose up --build -d

down:
	docker compose down

logs:
	docker compose logs -f

clean:
	rm -rf .pytest_cache .ruff_cache data/*.db benchmarks/results/*.json
