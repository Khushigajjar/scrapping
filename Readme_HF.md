---
title: Issy Chatbot
emoji: 🏙️
colorFrom: blue
colorTo: teal
sdk: docker
app_port: 7860
pinned: false
---

# Issy-les-Moulineaux Chatbot

A RAG-based chatbot that answers questions about the city of Issy-les-Moulineaux (France),
built from scraped content from issy.com.

## How it works

1. User sends a question to `POST /chat`
2. Question is embedded using `all-MiniLM-L6-v2`
3. Top 5 most relevant chunks are retrieved from ChromaDB
4. Chunks + question are sent to Mistral-7B via HF Inference API
5. Answer is returned as JSON

## API usage

```bash
curl -X POST https://YOUR-SPACE-URL/chat \
     -H "Content-Type: application/json" \
     -d '{"question": "What are the parks in Issy?"}'
```

## Stack

- Flask (API)
- ChromaDB (vector database)
- sentence-transformers (embeddings)
- Mistral-7B-Instruct via HF Inference API (answer generation)