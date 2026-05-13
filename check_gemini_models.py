"""
Gemini Free Tier Model Checker
Run: python check_gemini_models.py
Paste your Gemini API key when prompted.
"""

import urllib.request
import urllib.error
import json

MODELS_TO_TEST = [
    "gemini-2.0-flash",
    "gemini-2.0-flash-lite",
    "gemini-1.5-flash",
    "gemini-1.5-flash-8b",
    "gemini-1.5-pro",
    "gemini-embedding-exp-03-07",
    "text-embedding-004",
    "gemini-2.5-flash"
]

EMBEDDING_MODELS = {
    "gemini-embedding-exp-03-07",
    "text-embedding-004",
}

def test_generative_model(api_key: str, model: str) -> dict:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    payload = json.dumps({
        "contents": [{"parts": [{"text": "Say OK"}]}]
    }).encode()
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read())
            text = data["candidates"][0]["content"]["parts"][0]["text"]
            return {"status": "✅ WORKS", "response": text.strip()[:60]}
    except urllib.error.HTTPError as e:
        body = e.read().decode()
        if "quota" in body.lower() or "429" in str(e.code):
            return {"status": "⚠️  QUOTA EXCEEDED (but model exists)", "response": ""}
        if "403" in str(e.code) or "not found" in body.lower():
            return {"status": "❌ NOT AVAILABLE", "response": ""}
        return {"status": f"❌ HTTP {e.code}", "response": body[:80]}
    except Exception as ex:
        return {"status": f"❌ ERROR: {ex}", "response": ""}


def test_embedding_model(api_key: str, model: str) -> dict:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:embedContent?key={api_key}"
    payload = json.dumps({
        "model": f"models/{model}",
        "content": {"parts": [{"text": "test embedding"}]}
    }).encode()
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read())
            vec = data.get("embedding", {}).get("values", [])
            return {"status": "✅ WORKS", "response": f"Embedding dim: {len(vec)}"}
    except urllib.error.HTTPError as e:
        body = e.read().decode()
        if "quota" in body.lower() or "429" in str(e.code):
            return {"status": "⚠️  QUOTA EXCEEDED (but model exists)", "response": ""}
        if "403" in str(e.code) or "not found" in body.lower():
            return {"status": "❌ NOT AVAILABLE", "response": ""}
        return {"status": f"❌ HTTP {e.code}", "response": body[:80]}
    except Exception as ex:
        return {"status": f"❌ ERROR: {ex}", "response": ""}


def main():
    print("=" * 60)
    print("   GEMINI FREE TIER MODEL CHECKER")
    print("=" * 60)
    api_key = input("\nPaste your Gemini API Key: ").strip()
    if not api_key:
        print("No API key provided. Exiting.")
        return

    print("\nTesting models...\n")
    results = {}
    for model in MODELS_TO_TEST:
        print(f"  Testing: {model}...", end=" ", flush=True)
        if model in EMBEDDING_MODELS:
            result = test_embedding_model(api_key, model)
        else:
            result = test_generative_model(api_key, model)
        results[model] = result
        print(result["status"])
        if result["response"]:
            print(f"           → {result['response']}")

    print("\n" + "=" * 60)
    print("   SUMMARY — USE THESE IN YOUR PROJECT")
    print("=" * 60)
    working = [m for m, r in results.items() if "✅" in r["status"]]
    if working:
        for m in working:
            tag = "[EMBEDDING]" if m in EMBEDDING_MODELS else "[GENERATIVE]"
            print(f"  {tag}  {m}")
    else:
        print("  No working models found. Check your API key.")

    print("\n  Copy the model names above into your .env file:")
    print("  GEMINI_GENERATIVE_MODEL=<generative model name>")
    print("  GEMINI_EMBEDDING_MODEL=<embedding model name>")
    print("=" * 60)


if __name__ == "__main__":
    main()
