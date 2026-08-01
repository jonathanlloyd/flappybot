.PHONY: run_ui playtest replay standalone test

run_ui:
	uv run ./bin/ui

playtest:
	uv run ./bin/playtest

replay:
	uv run ./bin/replay

standalone:
	cd standaloneplayer && python3 -m http.server 5173

test:
	uv run pytest
