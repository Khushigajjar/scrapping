ISSY CHATBOT - SETUP GUIDE
===========================

FOLDER STRUCTURE
-----------------
your_project/
  issy_data_bilingual/          <-- your scraped + translated .txt files
    decouvrir_issy_bilingual.txt
    equipements_services_bilingual.txt
    vivre_issy_bilingual.txt
    vie_citoyenne_bilingual.txt
  chunker.py                    <-- Step 1: split text into chunks
  embedder.py                   <-- Step 2: embed chunks into ChromaDB
  app.py                        <-- Step 3: Flask chatbot API
  test_chatbot.py               <-- Step 4: test the chatbot


STEP 0 - INSTALL DEPENDENCIES
-------------------------------
  pip install flask chromadb sentence-transformers requests

  Install Ollama:
    Windows/Mac: https://ollama.com/download
    After installing, open a terminal and run:
      ollama pull mistral


STEP 1 - CHUNK YOUR TEXT
--------------------------
  python chunker.py

  This reads your .txt files and splits them into 500-word chunks.
  Output: chunks.json (~1000+ chunks depending on data size)


STEP 2 - EMBED CHUNKS INTO CHROMADB
--------------------------------------
  python embedder.py

  This converts every chunk into a vector and stores it in ChromaDB.
  First run downloads the embedding model (~90MB, cached after that).
  Output: chroma_db/ folder


STEP 3 - START THE CHATBOT API
--------------------------------
  Terminal 1 (keep running):
    ollama serve

  Terminal 2:
    python app.py

  API is now running at http://localhost:5000


STEP 4 - TEST IT
-----------------
  Terminal 3:
    python test_chatbot.py

  Or test manually with curl:
    curl -X POST http://localhost:5000/chat \
         -H "Content-Type: application/json" \
         -d "{\"question\": \"What is IssyGPT?\"}"

  Or in Python:
    import requests
    r = requests.post("http://localhost:5000/chat",
                      json={"question": "What are the parks in Issy?"})
    print(r.json()["answer"])


API ENDPOINTS
--------------
  POST /chat
    Body:     { "question": "your question here" }
    Response: {
                "answer": "Mistral's answer",
                "sources": [...retrieved chunks...],
                "question": "your question"
              }

  GET /health
    Response: { "status": "ok", "model": "mistral", "db_chunks": 1234 }

  GET /stats
    Response: info about the database


TUNING TIPS
------------
  - In app.py, set TOP_K = 3 for faster answers (fewer chunks retrieved)
  - In app.py, set temperature = 0.1 for more factual/conservative answers
  - In chunker.py, set CHUNK_SIZE = 300 for more precise retrieval
  - In app.py, change OLLAMA_MODEL = "mistral:7b-instruct" for better answers


COMMON ERRORS
--------------
  "Cannot connect to Ollama"
    --> Make sure you ran 'ollama serve' in a separate terminal

  "ChromaDB not found"
    --> Run embedder.py before app.py

  "No .txt files found"
    --> Make sure issy_data_bilingual/ folder exists with your .txt files

  Slow responses
    --> Normal on CPU. Mistral 7B takes 30-60s per answer on CPU.
        Consider using mistral with GPU, or switch to a smaller model:
        ollama pull phi3:mini   (much faster on CPU)
        Then set OLLAMA_MODEL = "phi3:mini" in app.py