.PHONY: up run test ingest demo

up:        ## start the service in Docker (one command)
	docker compose up --build

run:       ## start locally without Docker
	./run.sh

test:      ## run the tests (no API keys needed)
	python -m pytest -v

ingest:    ## ingest the demo corpus for tenant acme
	curl -s -X POST localhost:8000/tenants/acme/ingest -H 'Content-Type: application/json' -d @data/acme_corpus.json | python -m json.tool

demo:      ## run the demo requests from the video script
	./scripts/demo.sh
