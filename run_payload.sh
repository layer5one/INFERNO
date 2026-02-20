#!/bin/bash
PAYLOAD=$(jq '{model: "local", messages: ., max_tokens: 4096}' orchestrator_payload.json)
curl -s http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d "$PAYLOAD" | jq .
