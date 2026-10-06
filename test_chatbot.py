# -*- coding: utf-8 -*-
"""
Test Script - Verify your chatbot works
=========================================
Run this while app.py is running in another terminal.

Usage:
  python test_chatbot.py
"""

import sys
import json
import requests

sys.stdout.reconfigure(encoding="utf-8")

API_URL = "http://localhost:5000"

TEST_QUESTIONS = [
    "What is IssyGPT?",
    "What are the opening hours of the parks?",
    "How can I recycle my waste in Issy?",
    "What is the Low Emission Zone?",
    "Comment contacter la mairie?",       # French question
    "Quels sont les marches a Issy?",     # French question
]


def test_health():
    print("[*] Testing /health endpoint...")
    try:
        r = requests.get(f"{API_URL}/health", timeout=5)
        data = r.json()
        print(f"    Status   : {data.get('status')}")
        print(f"    Model    : {data.get('model')}")
        print(f"    DB chunks: {data.get('db_chunks')}")
        print("[+] Health check passed\n")
        return True
    except Exception as e:
        print(f"[X] Health check failed: {e}")
        print("    Make sure app.py is running!\n")
        return False


def test_question(question):
    print(f"[Q] {question}")
    try:
        r = requests.post(
            f"{API_URL}/chat",
            json    = {"question": question},
            timeout = 120,
        )
        data = r.json()

        if "error" in data:
            print(f"[X] Error: {data['error']}\n")
            return

        print(f"[A] {data['answer']}\n")
        print("    Sources used:")
        for s in data.get("sources", []):
            print(f"      - [{s['score']}] {s['category']} / {s['section'][:40]}")
        print()

    except requests.exceptions.Timeout:
        print("[X] Request timed out (Mistral might be slow on CPU)\n")
    except Exception as e:
        print(f"[X] Request failed: {e}\n")


def main():
    print("\n[START] Chatbot Test")
    print("=" * 60)

    if not test_health():
        return

    print("=" * 60)
    print("Testing questions...")
    print("=" * 60 + "\n")

    for question in TEST_QUESTIONS:
        test_question(question)
        print("-" * 60)


if __name__ == "__main__":
    main()