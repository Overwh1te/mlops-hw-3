CONFIG ?= baseline
CONCURRENCY ?= 4

.PHONY: up health seed test eval load down clean

up:
	AGENT_CONFIG=$(CONFIG) docker compose up -d --build

health:
	@echo "=== Agent & Dependencies Health ==="
	@curl -s http://localhost:8080/health | python3 -m json.tool

seed:
	docker compose exec -T agent-api python3 -m app.agent_api.seed

test:
	docker compose exec -T agent-api python3 -m pytest -v tests/

eval:
	mkdir -p artifacts/eval
	docker compose exec -T -e AGENT_CONFIG=$(CONFIG) agent-api python3 -m scripts.run_eval --config $(CONFIG)

load:
	mkdir -p artifacts/load
	docker compose exec -T -e AGENT_CONFIG=$(CONFIG) agent-api python3 -m scripts.run_load --config $(CONFIG) --concurrency $(CONCURRENCY) --requests 30

down:
	docker compose stop

clean:
	docker compose down -v --remove-orphans
	rm -rf artifacts/eval/* artifacts/load/* artifacts/traces/*
