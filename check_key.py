"""Quick connection test. Run:  python check_key.py   (never prints your full key)."""
import os

from dotenv import load_dotenv

load_dotenv()
key = (os.getenv("LLM_API_KEY") or "").strip().strip("\"'")
model = (os.getenv("LLM_MODEL") or "").strip()

print("Key found:", bool(key), "| length:", len(key), "| starts with:", key[:5] or "-")
print("Model:", model or "(LLM_MODEL not set)")
if not key or not model:
    raise SystemExit("Fill in LLM_API_KEY and LLM_MODEL in .env first.")

from graph import create_client, detect_provider

print("Provider:", detect_provider(key, model))
try:
    client = create_client(key, model)
    print("SUCCESS:", client.generate_text("Reply with one word.", "Say OK"))
except Exception as exc:  # noqa: BLE001
    print("FAILED:", exc)