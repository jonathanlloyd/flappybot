.PHONY: run_ui playtest test

run_ui:
	uv run ./bin/ui

playtest:
	uv run ./bin/playtest

test:
	uv run pytest
