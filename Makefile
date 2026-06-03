.PHONY: test test-unit test-integration smoke eval-dry lint install clean help

PYTHON := python
PYTEST := $(PYTHON) -m pytest

help:
	@echo "NEXUS Development Tasks"
	@echo "  make install      Install dependencies"
	@echo "  make test         Run all tests"
	@echo "  make test-unit    Unit tests only"
	@echo "  make test-integ   Integration tests only"
	@echo "  make smoke        Smoke test (no API key needed)"
	@echo "  make eval-dry     Eval harness dry run"
	@echo "  make lint         Import + registry audit"
	@echo "  make research Q='...'  Run a research question (needs ANTHROPIC_API_KEY)"
	@echo "  make serve        Start API server"

install:
	pip install anthropic fastapi "uvicorn[standard]" pydantic pydantic-settings \
	    httpx tenacity structlog numpy rich typer \
	    beautifulsoup4 lxml markdownify aiofiles \
	    pytest pytest-asyncio pytest-cov

test:
	ANTHROPIC_API_KEY=sk-ant-stub $(PYTEST) tests/ -v --no-header --no-cov

test-unit:
	ANTHROPIC_API_KEY=sk-ant-stub $(PYTEST) tests/unit/ -v --no-header --no-cov

test-integ:
	ANTHROPIC_API_KEY=sk-ant-stub $(PYTEST) tests/integration/ -v --no-header --no-cov

smoke:
	ANTHROPIC_API_KEY=sk-ant-stub $(PYTHON) scripts/smoke_test.py

eval-dry:
	ANTHROPIC_API_KEY=sk-ant-stub $(PYTHON) -m evals.harness --dry-run

eval:
	$(PYTHON) -m evals.harness --questions 1 --max-calls 40

lint:
	ANTHROPIC_API_KEY=sk-ant-stub $(PYTHON) -c "\
from nexus.core.registry import build_registry; \
reg = build_registry(); \
assert len(reg) >= 50; \
print(f'OK: {len(reg)} tools')"

research:
	$(PYTHON) -m nexus.cli research "$(Q)"

serve:
	$(PYTHON) -m uvicorn nexus.api.app:app --host 0.0.0.0 --port 8000 --reload

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
	rm -rf .pytest_cache htmlcov .coverage
	rm -rf artifacts/*.md artifacts/*.json artifacts/*.csv artifacts/*.html
	rm -rf .nexus_sessions/*.jsonl
