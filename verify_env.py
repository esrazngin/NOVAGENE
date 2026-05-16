#!/usr/bin/env python3
"""
verify_env.py
=============
Novagen — pre-flight environment check.

Run before executing the pipeline to catch SDK conflicts, missing keys,
and wrong package versions before they cause cryptic runtime errors.

Usage
-----
    python verify_env.py
    python verify_env.py --fix     # attempt auto-fix of SDK conflict
"""
from __future__ import annotations

import argparse
import importlib
import os
import subprocess
import sys
from pathlib import Path

# ── Colours (graceful fallback on Windows) ────────────────────────────────────
try:
    import shutil
    _tty = shutil.get_terminal_size().columns > 0
except Exception:
    _tty = False

RED  = "\033[0;31m"  if _tty else ""
GRN  = "\033[0;32m"  if _tty else ""
YLW  = "\033[1;33m"  if _tty else ""
BLD  = "\033[1m"     if _tty else ""
RST  = "\033[0m"     if _tty else ""

def ok(msg):    print(f"  {GRN}✓{RST}  {msg}")
def fail(msg):  print(f"  {RED}✗{RST}  {msg}")
def warn(msg):  print(f"  {YLW}!{RST}  {msg}")
def info(msg):  print(f"     {msg}")


def section(title: str) -> None:
    print(f"\n{BLD}{title}{RST}")
    print("  " + "─" * (len(title) + 2))


# ══════════════════════════════════════════════════════════════════════════════
# Checks
# ══════════════════════════════════════════════════════════════════════════════

def check_python_version() -> bool:
    section("Python version")
    major, minor = sys.version_info[:2]
    ver = f"{major}.{minor}"
    if (major, minor) >= (3, 10):
        ok(f"Python {ver} — meets requirement (3.10+)")
        return True
    else:
        fail(f"Python {ver} — requires 3.10+. Please upgrade.")
        return False


def check_scientific_stack() -> bool:
    section("Core scientific packages")
    packages = {
        "pandas":     "2.0.0",
        "numpy":      "1.24.0",
        "scipy":      "1.11.0",
        "matplotlib": "3.7.0",
        "seaborn":    "0.12.0",
    }
    all_ok = True
    for pkg, min_ver in packages.items():
        try:
            mod = importlib.import_module(pkg)
            ver = getattr(mod, "__version__", "?")
            ok(f"{pkg} {ver}")
        except ImportError:
            fail(f"{pkg} not installed  →  pip install {pkg}>={min_ver}")
            all_ok = False
    return all_ok


def check_dotenv() -> bool:
    section("python-dotenv")
    try:
        import dotenv
        ok(f"python-dotenv {getattr(dotenv, '__version__', '?')}")
        return True
    except ImportError:
        fail("python-dotenv not installed  →  pip install python-dotenv>=1.0.0")
        return False


def check_google_sdk() -> tuple[bool, str]:
    """
    Returns (is_ok, status_message).

    The critical invariant:
      - google-genai (new SDK) must be importable AND have genai.Client
      - google.generativeai (old SDK) must NOT be importable
    """
    section("Google GenAI SDK (critical)")

    errors = []

    # ── Check old SDK is gone ──────────────────────────────────────────────
    try:
        import google.generativeai as old_genai
        old_ver = getattr(old_genai, "__version__", "?")
        fail(
            f"google-generativeai v{old_ver} is still installed — "
            f"this WILL cause 404 / FutureWarning errors."
        )
        info("Fix:  pip uninstall google-generativeai -y")
        errors.append("old-sdk-present")
    except ImportError:
        ok("google-generativeai is NOT installed (conflict-free)")

    # ── Check new SDK is present ───────────────────────────────────────────
    try:
        from google import genai
        new_ver = getattr(genai, "__version__", "?")

        if hasattr(genai, "Client"):
            ok(f"google-genai v{new_ver} installed with Client API")
        else:
            fail(
                f"google-genai v{new_ver} is too old — missing genai.Client. "
                f"Run: pip install --upgrade google-genai>=1.0.0"
            )
            errors.append("sdk-too-old")

    except ImportError:
        fail("google-genai not installed  →  pip install google-genai>=1.0.0")
        errors.append("new-sdk-missing")

    return len(errors) == 0, errors


def check_other_llm_backends() -> None:
    section("Other LLM backends (optional)")
    for pkg, label in [("anthropic", "Anthropic Claude"), ("openai", "OpenAI GPT-4o")]:
        try:
            mod = importlib.import_module(pkg)
            ok(f"{label} ({pkg} {getattr(mod, '__version__', '?')})")
        except ImportError:
            warn(f"{label} not installed (optional)  →  pip install {pkg}")


def check_env_keys() -> None:
    section("API keys (.env / environment)")

    # Load .env if present
    env_path = Path(__file__).parent / ".env"
    if env_path.exists():
        try:
            from dotenv import load_dotenv
            load_dotenv(dotenv_path=env_path, override=False)
            ok(f".env file found at {env_path}")
        except ImportError:
            warn(".env file exists but python-dotenv not installed — keys not loaded")
    else:
        warn(f"No .env file at {env_path}  →  cp .env.example .env")

    keys = {
        "GOOGLE_API_KEY":    "Google Gemini (primary)",
        "GEMINI_API_KEY":    "Google Gemini (alias)",
        "ANTHROPIC_API_KEY": "Anthropic Claude",
        "OPENAI_API_KEY":    "OpenAI GPT-4o",
    }
    found_any = False
    for key, label in keys.items():
        val = os.getenv(key, "")
        if val and not val.startswith("your_"):
            # Show only first 8 chars + mask
            masked = val[:8] + "…" + val[-4:] if len(val) > 12 else "****"
            ok(f"{key} set ({label})  [{masked}]")
            found_any = True
        else:
            info(f"{key} not set  ({label})")

    if not found_any:
        fail("No valid API key found — LLM step will not work.")
        info("Set at least one key in your .env file.")


def check_data_files() -> bool:
    section("Data files")
    data_dir = Path(__file__).parent / "data"
    files = [
        "expression_matrix.csv",
        "metadata.csv",
        "drug_signatures.csv",
    ]
    all_ok = True
    for fname in files:
        p = data_dir / fname
        if p.exists():
            size_kb = p.stat().st_size // 1024
            ok(f"{fname}  ({size_kb} KB)")
        else:
            fail(f"{fname} missing at {p}")
            all_ok = False
    return all_ok


# ══════════════════════════════════════════════════════════════════════════════
# Auto-fix
# ══════════════════════════════════════════════════════════════════════════════

def auto_fix_google_sdk() -> None:
    print(f"\n{BLD}Auto-fix: Google GenAI SDK conflict{RST}")
    print("  " + "─" * 38)

    pip = [sys.executable, "-m", "pip"]

    # Uninstall old
    result = subprocess.run(
        [*pip, "show", "google-generativeai"],
        capture_output=True, text=True
    )
    if result.returncode == 0:
        print("  Uninstalling google-generativeai …")
        subprocess.run([*pip, "uninstall", "google-generativeai", "-y"], check=True)
        ok("google-generativeai removed.")
    else:
        ok("google-generativeai not present — nothing to remove.")

    # Also remove transitive dep
    result2 = subprocess.run(
        [*pip, "show", "google-ai-generativelanguage"],
        capture_output=True, text=True
    )
    if result2.returncode == 0:
        subprocess.run([*pip, "uninstall", "google-ai-generativelanguage", "-y"], check=True)
        ok("google-ai-generativelanguage removed.")

    # Install new
    print("  Installing google-genai>=1.0.0 …")
    subprocess.run([*pip, "install", "--upgrade", "google-genai>=1.0.0"], check=True)
    ok("google-genai installed.")
    print(f"\n  {GRN}Re-run verify_env.py to confirm the fix.{RST}\n")


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Novagen pre-flight environment check",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--fix", action="store_true",
        help="Attempt to auto-fix the google-generativeai → google-genai SDK conflict",
    )
    args = parser.parse_args()

    print(f"\n{'═' * 56}")
    print(f"  {BLD}Novagen — Environment Verification{RST}")
    print(f"{'═' * 56}")

    if args.fix:
        auto_fix_google_sdk()
        return 0

    issues = []

    if not check_python_version():
        issues.append("python-version")

    if not check_scientific_stack():
        issues.append("scientific-stack")

    if not check_dotenv():
        issues.append("dotenv")

    sdk_ok, sdk_errors = check_google_sdk()
    if not sdk_ok:
        issues.extend(sdk_errors)

    check_other_llm_backends()
    check_env_keys()

    if not check_data_files():
        issues.append("data-files")

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'═' * 56}")
    if not issues:
        print(f"  {GRN}{BLD}✓  All checks passed. Environment is ready.{RST}")
        print(f"\n  Run the pipeline:")
        print(f"    python Novagen.py")
        print(f"    python Novagen.py --llm --provider gemini")

    else:
        print(f"  {RED}{BLD}✗  {len(issues)} issue(s) found:{RST}")
        for issue in issues:
            print(f"    • {issue}")
        if any(e in issues for e in ("old-sdk-present", "new-sdk-missing", "sdk-too-old")):
            print(f"\n  {YLW}Quick fix for SDK conflict:{RST}")
            print(f"    python verify_env.py --fix")
            print(f"  or manually:")
            print(f"    pip uninstall google-generativeai -y")
            print(f"    pip install --upgrade google-genai>=1.0.0")
    print(f"{'═' * 56}\n")

    return 0 if not issues else 1


if __name__ == "__main__":
    sys.exit(main())