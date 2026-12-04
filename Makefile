COMPOSE_FILE := docker/docker-compose.yml
ifeq ($(origin COMPOSE_PROFILES), undefined)
_ENV_COMPOSE_PROFILES := $(strip $(if $(wildcard docker/.env),$(shell sed -n 's/^[[:space:]]*COMPOSE_PROFILES[[:space:]]*=[[:space:]]*//p' docker/.env | tail -n 1 | sed 's/[[:space:]]*#.*//' | tr -d '"'\'' ')))
ifneq ($(_ENV_COMPOSE_PROFILES),)
COMPOSE_PROFILES := $(_ENV_COMPOSE_PROFILES)
endif
endif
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
