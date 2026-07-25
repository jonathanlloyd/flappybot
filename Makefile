.PHONY: run_ui playtest replay test

run_ui:
	uv run ./bin/ui

playtest:
	uv run ./bin/playtest

replay:
	uv run ./bin/replay

test:
	uv run pytest
