COMPOSE_FILE := docker/docker-compose.yml
COMPOSE_PROFILES ?= cpu
export COMPOSE_PROFILES

up:
	docker compose -f $(COMPOSE_FILE) up -d --build --wait

up-gpu:
	COMPOSE_PROFILES=gpu docker compose -f $(COMPOSE_FILE) up -d --build --wait
# host needs nvidia-container-toolkit to run the gpu profile

down:
	docker compose -f $(COMPOSE_FILE) --profile "*" down --remove-orphans

logs:
	docker compose -f $(COMPOSE_FILE) logs -f --tail=100

reset:
	docker compose -f $(COMPOSE_FILE) --profile "*" down -v --remove-orphans
