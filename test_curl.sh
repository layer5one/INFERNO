#!/bin/bash
curl -s http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "local",
    "messages": [
      {"role": "system", "content": "You are a test. Respond with the world hello."},
      {"role": "user", "content": "Testing."}
    ],
    "max_tokens": 100
  }' | jq .
