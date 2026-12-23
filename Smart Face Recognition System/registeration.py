"""Registration requirements and entry point (original repository spelling)."""
from database import add_profile

def register_participant(name, result, consent, duplicate_threshold=0.50):
    if not consent:
        raise ValueError("Explicit participant consent is required.")
    if result.get("status") != "READY" or result.get("embedding") is None:
        raise ValueError("Registration requires exactly one face, adequate quality and a passed anti-spoofing check.")
    return add_profile(name, result["embedding"], consent, duplicate_threshold)
