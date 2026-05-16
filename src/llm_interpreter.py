"""
llm_interpreter.py
==================
LLM Interpretation Layer for the Novagen Drug Repurposing Pipeline.

Transforms raw statistical outputs (gene signatures + ranked drugs) into a
structured Scientific Executive Summary explaining the Mechanism of Action
(MoA) between the top candidate drug and the identified disease signature.

Supported backends
------------------
  - Google Gemini    (gemini-2.0-flash  — via google-genai SDK v1.0+)
  - Anthropic Claude (claude-sonnet-4-20250514)
  - OpenAI GPT       (gpt-4o)

Provider fallback chain
-----------------------
If the primary provider fails due to quota / rate-limit (LLMTimeoutError),
the module automatically tries the next available provider in priority order:

    gemini → anthropic → openai

A LLMConfigError (bad key, package not installed) skips that provider
immediately without retrying. Only the first provider with a valid key and
a passing call is used; the result is the same regardless of which one
responds.

If ALL configured providers are exhausted, a rule-based summary is returned
instead of raising an exception. The rule-based summary contains only the
numbers from the pipeline — no hallucinated biology — and is clearly marked
with provider_used="rule_based".

Backend resolution order (primary provider)
--------------------------------------------
  1. Explicit `provider` argument to generate_moa_summary()
  2. NOVAGEN_LLM_PROVIDER env var  ("gemini" | "anthropic" | "openai")
  3. First key found: GOOGLE_API_KEY → ANTHROPIC_API_KEY → OPENAI_API_KEY
  4. If no key found, rule-based fallback is used directly

IMPORTANT — Google SDK migration note
--------------------------------------
This module uses the NEW `google-genai` SDK (pip install google-genai>=1.0.0).
The old `google-generativeai` package is deprecated, routes via the unstable
v1beta endpoint, and raises 404 model-not-found errors for Gemini 1.5 models.

API keys are loaded via python-dotenv from a .env file at the project root.
Never hard-code credentials.

Output format
-------------
The LLM is instructed to return a strict JSON object parsed into an
InterpretationResult dataclass. All fields are plain prose — no Markdown.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

# Load .env before anything touches os.environ
try:
    from dotenv import load_dotenv
    _env_path = Path(__file__).parent.parent / ".env"
    load_dotenv(dotenv_path=_env_path, override=False)
except ImportError:
    pass  # python-dotenv optional; keys can come directly from the shell

sys.path.insert(0, str(Path(__file__).parent))
from signature_extraction import GeneSignature


# ==============================================================================
# Custom exceptions
# ==============================================================================

class LLMConfigError(RuntimeError):
    """Raised when a provider cannot be configured (bad key, missing package).
    This error is NOT retried — it means the provider is permanently unavailable."""

class LLMTimeoutError(RuntimeError):
    """Raised when all retry attempts for one provider are exhausted."""

class LLMResponseError(RuntimeError):
    """Raised when the LLM returns an unparseable or structurally invalid response."""


# ==============================================================================
# Result container
# ==============================================================================

@dataclass
class InterpretationResult:
    """
    Structured scientific executive summary produced by the LLM (or rule-based
    fallback when no LLM is available).

    All text fields are plain English prose (no Markdown formatting).
    When provider_used == "rule_based", the content is generated from pipeline
    numbers only — no LLM inference and no hallucinated biology.
    """
    drug_name:           str
    reversal_score:      float
    executive_summary:   str
    mechanism_of_action: str
    key_gene_targets:    list[dict[str, str]] = field(default_factory=list)
    clinical_relevance:  str = ""
    caveats:             str = ""
    confidence_level:    str = ""
    provider_used:       str = ""
    model_used:          str = ""
    tokens_used:         int = 0

    def to_dict(self) -> dict:
        return asdict(self)

    def pretty_print(self) -> None:
        """Render the summary to stdout with clean ASCII borders."""
        w    = 68
        bar  = "═" * w
        thin = "─" * w

        print(f"\n{bar}")
        print(f"  NOVAGEN — SCIENTIFIC EXECUTIVE SUMMARY")
        print(f"  Drug: {self.drug_name}   |   Reversal Score: {self.reversal_score:.4f}")
        print(f"  Model: {self.provider_used} / {self.model_used}")
        print(bar)

        print(f"\n  EXECUTIVE SUMMARY")
        print(thin)
        print(_wrap(self.executive_summary, width=w - 4, indent="  "))

        print(f"\n  MECHANISM OF ACTION")
        print(thin)
        print(_wrap(self.mechanism_of_action, width=w - 4, indent="  "))

        if self.key_gene_targets:
            print(f"\n  KEY GENE TARGETS")
            print(thin)
            for entry in self.key_gene_targets:
                gene   = entry.get("gene", "?")
                role   = entry.get("role_in_disease", "")
                effect = entry.get("drug_effect", "")
                print(f"  > {gene}")
                if role:
                    print(_wrap(f"    Disease role : {role}", w - 4, "    "))
                if effect:
                    print(_wrap(f"    Drug effect  : {effect}", w - 4, "    "))

        if self.clinical_relevance:
            print(f"\n  CLINICAL RELEVANCE")
            print(thin)
            print(_wrap(self.clinical_relevance, width=w - 4, indent="  "))

        if self.caveats:
            print(f"\n  CAVEATS & LIMITATIONS")
            print(thin)
            print(_wrap(self.caveats, width=w - 4, indent="  "))

        if self.confidence_level:
            print(f"\n  CONFIDENCE LEVEL")
            print(thin)
            print(_wrap(self.confidence_level, width=w - 4, indent="  "))

        print(f"\n{bar}\n")


# ==============================================================================
# Public API
# ==============================================================================

def generate_moa_summary(
    signature:    GeneSignature,
    ranked_drugs: pd.DataFrame,
    top_n_drugs:  int = 5,
    provider:     str | None = None,
    max_retries:  int = 3,
    retry_delay:  float = 5.0,
    cancer_type:  str = "the uploaded cancer type",
) -> InterpretationResult:
    """
    Call the configured LLM to generate a Scientific Executive Summary.

    Falls back through all configured providers automatically.  If no provider
    succeeds, returns a rule-based summary containing only pipeline numbers
    (no hallucinated biology).

    Parameters
    ----------
    signature    : GeneSignature from signature_extraction
    ranked_drugs : DataFrame from drug_ranking.rank_drugs()
    top_n_drugs  : number of top drugs to include in the prompt context
    provider     : "gemini" | "anthropic" | "openai" | None (auto-detect)
    max_retries  : retry attempts per provider on transient errors
    retry_delay  : initial wait between retries (doubles each attempt)
    cancer_type  : disease context string injected into the prompt.
                   Pass the TCGA project code or "breast cancer (TCGA-BRCA)"
                   etc.  Defaults to generic phrasing so no disease is assumed.

    Returns
    -------
    InterpretationResult — from LLM or rule-based fallback, never raises.
    """
    payload = _build_payload(signature, ranked_drugs, top_n_drugs, cancer_type)

    # Determine provider cascade
    providers_to_try = _cascade_providers(provider)

    if not providers_to_try:
        print("[llm_interpreter] No API keys found — using rule-based fallback.")
        return _rule_based_summary(payload, signature)

    print(f"[llm_interpreter] Provider cascade: {' -> '.join(p.upper() for p in providers_to_try)}")
    print(f"[llm_interpreter] Top drug : {ranked_drugs.iloc[0]['drug_name']}")
    print(f"[llm_interpreter] Generating MoA summary ...")

    _caller = {"gemini": _call_gemini, "anthropic": _call_anthropic, "openai": _call_openai}

    for prov in providers_to_try:
        delay = retry_delay
        last_exc: Exception | None = None

        for attempt in range(1, max_retries + 1):
            try:
                print(f"[llm_interpreter] Trying {prov.upper()} (attempt {attempt}/{max_retries}) ...")
                result = _caller[prov](payload)
                if len(providers_to_try) > 1 and prov != providers_to_try[0]:
                    print(f"[llm_interpreter] Success via fallback provider: {prov.upper()}")
                return result

            except LLMConfigError as exc:
                # Provider not configured (no key / package missing) — skip entirely
                print(f"[llm_interpreter] {prov.upper()} not available: {exc}")
                break  # do not retry this provider

            except (LLMTimeoutError, LLMResponseError) as exc:
                last_exc = exc
                if attempt < max_retries:
                    print(f"[llm_interpreter] {prov.upper()} attempt {attempt} failed: {exc}. "
                          f"Retrying in {delay:.0f}s ...")
                    time.sleep(delay)
                    delay *= 2
                else:
                    print(f"[llm_interpreter] {prov.upper()} exhausted after "
                          f"{max_retries} attempt(s). Last error: {exc}")

    # All providers failed — return honest rule-based summary
    print("[llm_interpreter] All providers failed — using rule-based fallback.")
    return _rule_based_summary(payload, signature)


# ==============================================================================
# Provider cascade
# ==============================================================================

# Priority order when auto-detecting from available keys
_PROVIDER_PRIORITY = ["gemini", "anthropic", "openai"]
_VALID_PROVIDERS   = set(_PROVIDER_PRIORITY)

_KEY_MAP = {
    "gemini":    lambda: os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"),
    "anthropic": lambda: os.getenv("ANTHROPIC_API_KEY"),
    "openai":    lambda: os.getenv("OPENAI_API_KEY"),
}


def _cascade_providers(provider: str | None) -> list[str]:
    """
    Return an ordered list of providers to try.

    If a specific provider was requested, put it first and append any others
    that have keys configured (so they act as automatic fallbacks).
    If no specific provider was requested, use all configured providers in
    priority order.

    A provider is included only if it has an API key set — this avoids
    attempting a call that will immediately raise LLMConfigError.
    """
    # Resolve explicit or env-specified primary
    primary: str | None = None
    if provider:
        p = provider.lower().strip()
        if p not in _VALID_PROVIDERS:
            print(f"[llm_interpreter] Unknown provider '{provider}' — ignoring.")
        else:
            primary = p

    if primary is None:
        env_pref = os.getenv("NOVAGEN_LLM_PROVIDER", "").lower().strip()
        if env_pref in _VALID_PROVIDERS:
            primary = env_pref

    # Build cascade: primary first, then remaining in priority order
    if primary:
        others = [p for p in _PROVIDER_PRIORITY if p != primary]
        ordered = [primary] + others
    else:
        ordered = list(_PROVIDER_PRIORITY)

    # Keep only providers that have an API key (or no key check — they will
    # fail fast with LLMConfigError which we already handle gracefully)
    # We include all here; the caller handles LLMConfigError as "skip"
    return ordered


# ==============================================================================
# Rule-based fallback summary (no LLM required)
# ==============================================================================

def _rule_based_summary(
    payload:   dict[str, Any],
    signature: GeneSignature,
) -> InterpretationResult:
    """
    Generate a minimal, honest summary from pipeline numbers alone.

    This function produces NO hallucinated biology. It only restates what
    the pipeline measured.  When deployed, users should be clearly informed
    that this is a statistical summary, not an LLM interpretation.
    """
    top_drug      = payload["top_drug_name"]
    rev_score     = float(payload.get("reversal_score", float("nan")))
    nes_up        = payload.get("nes_up",   float("nan"))
    nes_down      = payload.get("nes_down", float("nan"))
    n_overlap     = payload.get("n_overlap", 0)
    wcs           = payload.get("wcs", float("nan"))
    cancer_type   = payload.get("cancer_type", "the uploaded cancer type")

    up_genes_str   = ", ".join(signature.upregulated[:10])
    down_genes_str = ", ".join(signature.downregulated[:10])

    def _fmt(v) -> str:
        try:
            return f"{float(v):.3f}"
        except (TypeError, ValueError):
            return "N/A"

    summary = (
        f"{top_drug} is the top-ranked drug repurposing candidate for "
        f"{cancer_type} based on transcriptomic reversal scoring. "
        f"Reversal score: {_fmt(rev_score)} "
        f"(NES_up = {_fmt(nes_up)}, NES_down = {_fmt(nes_down)}, "
        f"wCS = {_fmt(wcs)}, gene overlap = {n_overlap}). "
        f"No LLM interpretation was available. "
        f"Mechanistic interpretation requires manual review by a domain expert."
    )

    moa = (
        f"The reversal score of {_fmt(rev_score)} indicates that {top_drug}'s "
        f"known drug-gene interactions are enriched in the direction opposite "
        f"to the disease signature. "
        f"NES_up = {_fmt(nes_up)}: the drug's inhibited targets are enriched "
        f"among the tumor-upregulated genes "
        f"(top examples: {up_genes_str}). "
        f"NES_down = {_fmt(nes_down)}: the drug's activated targets are enriched "
        f"among the tumor-downregulated genes "
        f"(top examples: {down_genes_str}). "
        f"This statistical pattern is consistent with a transcriptomic reversal "
        f"effect, but does not imply clinical efficacy without further validation."
    )

    caveats = (
        "This summary was generated without LLM assistance because all configured "
        "providers were unavailable or quota-exhausted. "
        "The gene-level mechanisms, clinical precedents, and drug-target "
        "descriptions that would normally appear here have NOT been generated. "
        "Do not interpret this output as a mechanistic claim. "
        "Validate candidate drugs against literature and databases such as "
        "DrugBank, ChEMBL, and ClinicalTrials.gov before any further action."
    )

    confidence = (
        "N/A — rule-based summary only. "
        "LLM-based confidence assessment was not performed."
    )

    return InterpretationResult(
        drug_name           = top_drug,
        reversal_score      = rev_score,
        executive_summary   = summary,
        mechanism_of_action = moa,
        key_gene_targets    = [],
        clinical_relevance  = "Not assessed — LLM unavailable.",
        caveats             = caveats,
        confidence_level    = confidence,
        provider_used       = "rule_based",
        model_used          = "none",
        tokens_used         = 0,
    )


# ==============================================================================
# Prompt construction
# ==============================================================================

_SYSTEM_PROMPT_TEMPLATE = """\
You are an Expert Computational Biologist and Translational Bioinformatician \
specialising in transcriptomic drug repurposing.

The dataset under analysis is: {cancer_type}.

Your task is to interpret the outputs of a transcriptomic drug repurposing \
pipeline and produce a rigorous, evidence-grounded Scientific Executive Summary.

RULES:
1. Ground every claim in the gene and drug data provided. Do NOT invent gene \
functions or drug mechanisms that are not supported by established biology.
2. When a gene name matches a well-characterised oncogene or tumour suppressor \
(e.g. ESR1, ERBB2, TP53, MKI67, CDH1, PIK3CA, KRAS, MYC), cite its canonical \
role explicitly and connect it to the specific drug mechanism.
3. If gene names are synthetic placeholders (e.g. GENE_0001), acknowledge this \
and describe the mechanistic logic that WOULD apply to real homologs.
4. Interpret the GSEA-like scores correctly:
   - reversal_score = NES_up - NES_down (higher is better for reversal)
   - NES_up > 0 means the drug's INHIBITED targets are enriched among \
TUMOR-UPREGULATED genes (the drug suppresses what the tumor overexpresses)
   - NES_down < 0 means the drug's ACTIVATED targets are enriched among \
TUMOR-DOWNREGULATED genes (the drug rescues what the tumor suppresses)
   - wCS (Weighted Connectivity Score) is a complementary direction-weighted score
5. Maintain strict epistemic hygiene: distinguish expression-level evidence \
(what this pipeline measured) from protein/functional evidence (literature).
6. Calibrate confidence explicitly: low gene overlap (<10), low NES magnitude \
(<1.0), or small dataset (stated in caveats) all reduce confidence.
7. Flag all assumptions and analytical limitations honestly.
8. Write for a biotech scientific audience — precise, no marketing language.

OUTPUT FORMAT:
Return ONLY a single valid JSON object. No markdown fences. No preamble. \
No text outside the JSON. The object must conform exactly to this schema:

{{
  "executive_summary": "<3-5 sentence plain-English summary of the finding>",
  "mechanism_of_action": "<detailed paragraph: how the top drug reverses the \
disease signature via specific gene targets and known pharmacology>",
  "key_gene_targets": [
    {{
      "gene": "<gene symbol>",
      "role_in_disease": "<how this gene drives the cancer>",
      "drug_effect": "<how the drug modulates this gene and why that is \
therapeutically relevant>"
    }}
  ],
  "clinical_relevance": "<approved indications, active trials, clinical \
precedent for this indication>",
  "caveats": "<limitations of this analysis, what wet-lab or clinical \
validation is required before acting on this result>",
  "confidence_level": "<High|Medium|Low> — <1-2 sentence rationale>"
}}
"""


def _build_payload(
    signature:    GeneSignature,
    ranked_drugs: pd.DataFrame,
    top_n_drugs:  int,
    cancer_type:  str = "the uploaded cancer type",
) -> dict[str, Any]:
    """
    Assemble the structured LLM prompt from pipeline outputs.

    Changes from previous version
    -----------------------------
    1. cancer_type is injected into both system prompt and user message —
       no hard-coded disease assumption.
    2. is_v6 branch now includes reversal_score, nes_up, nes_down in both the
       display table and the top-drug stats block — the LLM previously only
       received wcs, which is a weaker and less interpretable score.
    3. The payload dict now carries nes_up, nes_down, n_overlap, wcs as scalar
       keys so _rule_based_summary() can use them without re-parsing the DataFrame.
    """
    top_row  = ranked_drugs.iloc[0]
    top_drug = str(top_row["drug_name"])
    cols     = ranked_drugs.columns.tolist()
    is_v6    = "wcs" in cols

    # System prompt with cancer type injected
    system_prompt = _SYSTEM_PROMPT_TEMPLATE.format(cancer_type=cancer_type)

    if is_v6:
        # Include GSEA scores — reversal_score, NES_up, NES_down are the
        # primary signals; wcs and n_overlap are supporting context.
        display_cols = [c for c in [
            "rank", "drug_name", "reversal_score",
            "nes_up", "nes_down", "wcs", "p_adj",
            "n_overlap", "direction_ratio",
        ] if c in cols]

        rev   = float(top_row.get("reversal_score", float("nan")))
        nes_u = float(top_row.get("nes_up",         float("nan")))
        nes_d = float(top_row.get("nes_down",        float("nan")))
        wcs   = float(top_row.get("wcs",             0.0))
        ov    = int(top_row.get("n_overlap",         0))
        padj  = float(top_row.get("p_adj",           1.0))

        def _fs(v) -> str:
            try:    return f"{float(v):.4f}"
            except: return "N/A"

        extra_stats = (
            f"Reversal score   : {_fs(rev)}  "
            f"(NES_up - NES_down; higher = stronger reversal)\n"
            f"NES_up           : {_fs(nes_u)}  "
            f"(>0: drug inhibits tumor-upregulated genes)\n"
            f"NES_down         : {_fs(nes_d)}  "
            f"(<0: drug activates tumor-downregulated genes)\n"
            f"wCS              : {_fs(wcs)}  "
            f"(direction-weighted connectivity score [-1, +1])\n"
            f"Gene overlap     : {ov} genes\n"
            f"FDR adj p-value  : {_fs(padj)}"
        )
    else:
        # Legacy v0.5 schema — unchanged for backward compatibility
        display_cols = [c for c in [
            "rank", "drug_name", "reversal_score",
            "n_hits_up", "n_hits_down", "n_associations",
        ] if c in cols]
        rev   = float(top_row.get("reversal_score", 0.0))
        nes_u = float("nan")
        nes_d = float("nan")
        wcs   = float("nan")
        ov    = int(top_row.get("n_associations", 0))
        padj  = float("nan")
        extra_stats = (
            f"Reversal Score   : {rev:.4f}\n"
            f"Hits (up genes)  : {int(top_row.get('n_hits_up',      0))}\n"
            f"Hits (down genes): {int(top_row.get('n_hits_down',     0))}\n"
            f"Total assoc.     : {int(top_row.get('n_associations',  0))}"
        )

    drugs_ctx  = ranked_drugs.head(top_n_drugs)[display_cols].to_string(index=False)
    up_genes   = ", ".join(signature.upregulated[:25])
    down_genes = ", ".join(signature.downregulated[:25])

    user_message = (
        f"PIPELINE OUTPUTS — {cancer_type} "
        f"Differential Expression + Drug Repurposing\n\n"
        f"DISEASE GENE SIGNATURE\n"
        f"Upregulated in tumour   ({len(signature.upregulated)} genes, top 25 shown):\n"
        f"  {up_genes}\n\n"
        f"Downregulated in tumour ({len(signature.downregulated)} genes, top 25 shown):\n"
        f"  {down_genes}\n\n"
        f"RANKED CANDIDATE DRUGS (top {top_n_drugs})\n"
        f"{drugs_ctx}\n\n"
        f"PRIMARY ANALYSIS TARGET\n"
        f"Top-ranked drug  : {top_drug}\n"
        f"{extra_stats}\n\n"
        f"Generate a Scientific Executive Summary for {top_drug} as the top "
        f"repurposing candidate for {cancer_type}. "
        f"Interpret all four scores (reversal_score, NES_up, NES_down, wCS) "
        f"in your mechanism_of_action section. "
        f"Return ONLY the JSON object described in the system instructions."
    )

    return {
        "system":         system_prompt,
        "user":           user_message,
        "top_drug_name":  top_drug,
        "reversal_score": rev,
        "nes_up":         nes_u,
        "nes_down":       nes_d,
        "wcs":            wcs,
        "n_overlap":      ov,
        "cancer_type":    cancer_type,
    }


# ==============================================================================
# Backend: Google Gemini  (google-genai SDK v1.0+)
# ==============================================================================
#
# MIGRATION NOTE
# ──────────────
# Old (deprecated) pattern — causes 404 on Gemini 1.5+ models:
#   import google.generativeai as genai       # package: google-generativeai
#   genai.configure(api_key=api_key)
#   model = genai.GenerativeModel("gemini-1.5-flash")
#
# New (correct) pattern — google-genai SDK v1.0+:
#   from google import genai
#   client = genai.Client(api_key=api_key)
#   response = client.models.generate_content(model=..., contents=..., config=...)

_GEMINI_MODEL = "gemini-2.0-flash"


def _call_gemini(payload: dict[str, Any]) -> InterpretationResult:
    """Call Google Gemini via the new google-genai SDK (v1.0+)."""
    try:
        from google import genai
        from google.genai import types as genai_types
    except ImportError:
        raise LLMConfigError(
            "google-genai package not installed or not importable.\n"
            "Fix: pip install google-genai>=1.0.0\n"
            "Do NOT use the old 'google-generativeai' package — it is deprecated."
        )

    if not hasattr(genai, "Client"):
        sdk_ver = getattr(genai, "__version__", "unknown")
        raise LLMConfigError(
            f"google-genai SDK is too old (version: {sdk_ver}). "
            f"Upgrade: pip install --upgrade google-genai>=1.0.0"
        )

    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise LLMConfigError(
            "No Google API key found. Set GOOGLE_API_KEY (or GEMINI_API_KEY) "
            "in your .env file.  Get a key at: https://aistudio.google.com/app/apikey"
        )

    client = genai.Client(api_key=api_key)
    config = genai_types.GenerateContentConfig(
        system_instruction=payload["system"],
        temperature=0.2,
        max_output_tokens=2048,
    )

    try:
        response = client.models.generate_content(
            model=_GEMINI_MODEL,
            contents=payload["user"],
            config=config,
        )
    except Exception as exc:
        exc_str = str(exc).lower()
        if any(kw in exc_str for kw in ("timeout", "deadline")):
            raise LLMTimeoutError(f"Gemini API timeout: {exc}") from exc
        if any(kw in exc_str for kw in ("quota", "rate", "429", "resource exhausted")):
            raise LLMTimeoutError(f"Gemini rate limit / quota exceeded: {exc}") from exc
        if any(kw in exc_str for kw in ("404", "not found", "model not found")):
            raise LLMConfigError(
                f"Gemini model '{_GEMINI_MODEL}' not found (404). "
                f"Run: pip uninstall google-generativeai -y && "
                f"pip install --upgrade google-genai>=1.0.0. "
                f"Original: {exc}"
            ) from exc
        if any(kw in exc_str for kw in ("401", "403", "api key", "permission denied", "unauthenticated")):
            raise LLMConfigError(
                f"Gemini authentication failed. "
                f"Check that GOOGLE_API_KEY in your .env is valid. "
                f"Original: {exc}"
            ) from exc
        raise LLMResponseError(f"Gemini API error ({type(exc).__name__}): {exc}") from exc

    raw_text = _extract_gemini_text(response)

    tokens_used = 0
    try:
        if hasattr(response, "usage_metadata") and response.usage_metadata:
            meta = response.usage_metadata
            tokens_used = (
                getattr(meta, "total_token_count", 0)
                or (getattr(meta, "prompt_token_count", 0)
                    + getattr(meta, "candidates_token_count", 0))
            )
    except Exception:
        pass

    parsed = _parse_json_response(raw_text)
    return InterpretationResult(
        drug_name=payload["top_drug_name"],
        reversal_score=payload["reversal_score"],
        provider_used="Google Gemini",
        model_used=_GEMINI_MODEL,
        tokens_used=tokens_used,
        **parsed,
    )


def _extract_gemini_text(response: Any) -> str:
    """Robustly extract the text string from a Gemini GenerateContentResponse."""
    try:
        text = response.text
        if text:
            return text
    except (AttributeError, ValueError):
        pass

    try:
        candidates = response.candidates or []
        if not candidates:
            raise LLMResponseError(
                "Gemini returned no candidates. The request may have been "
                "blocked by the safety filter."
            )
        parts = candidates[0].content.parts or []
        texts = [p.text for p in parts if hasattr(p, "text") and p.text]
        if texts:
            return "\n".join(texts)
    except (AttributeError, IndexError, TypeError):
        pass

    raw = str(response)
    if raw:
        return raw

    raise LLMResponseError(
        f"Could not extract text from Gemini response. "
        f"Type: {type(response).__name__}"
    )


# ==============================================================================
# Backend: Anthropic Claude
# ==============================================================================

_ANTHROPIC_MODEL = "claude-sonnet-4-20250514"


def _call_anthropic(payload: dict[str, Any]) -> InterpretationResult:
    try:
        import anthropic
    except ImportError:
        raise LLMConfigError(
            "anthropic package not installed. Run: pip install anthropic>=0.40.0"
        )

    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise LLMConfigError(
            "ANTHROPIC_API_KEY not set. Add it to your .env file. "
            "Get a key at: https://console.anthropic.com/"
        )

    client = anthropic.Anthropic(api_key=api_key)

    try:
        response = client.messages.create(
            model=_ANTHROPIC_MODEL,
            max_tokens=2048,
            system=payload["system"],
            messages=[{"role": "user", "content": payload["user"]}],
            timeout=60.0,
        )
    except anthropic.APITimeoutError as exc:
        raise LLMTimeoutError(f"Anthropic API timeout: {exc}") from exc
    except anthropic.RateLimitError as exc:
        raise LLMTimeoutError(f"Anthropic rate limit: {exc}") from exc
    except anthropic.APIError as exc:
        raise LLMResponseError(f"Anthropic API error: {exc}") from exc

    raw_text    = response.content[0].text
    tokens_used = response.usage.input_tokens + response.usage.output_tokens
    parsed      = _parse_json_response(raw_text)

    return InterpretationResult(
        drug_name=payload["top_drug_name"],
        reversal_score=payload["reversal_score"],
        provider_used="Anthropic",
        model_used=_ANTHROPIC_MODEL,
        tokens_used=tokens_used,
        **parsed,
    )


# ==============================================================================
# Backend: OpenAI GPT
# ==============================================================================

_OPENAI_MODEL = "gpt-4o"


def _call_openai(payload: dict[str, Any]) -> InterpretationResult:
    try:
        import openai
    except ImportError:
        raise LLMConfigError(
            "openai package not installed. Run: pip install openai>=1.0.0"
        )

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise LLMConfigError(
            "OPENAI_API_KEY not set. Add it to your .env file. "
            "Get a key at: https://platform.openai.com/api-keys"
        )

    client = openai.OpenAI(api_key=api_key)

    try:
        response = client.chat.completions.create(
            model=_OPENAI_MODEL,
            max_tokens=2048,
            timeout=60.0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": payload["system"]},
                {"role": "user",   "content": payload["user"]},
            ],
        )
    except openai.APITimeoutError as exc:
        raise LLMTimeoutError(f"OpenAI API timeout: {exc}") from exc
    except openai.RateLimitError as exc:
        raise LLMTimeoutError(f"OpenAI rate limit: {exc}") from exc
    except openai.APIError as exc:
        raise LLMResponseError(f"OpenAI API error: {exc}") from exc

    raw_text    = response.choices[0].message.content or ""
    tokens_used = response.usage.total_tokens if response.usage else 0
    parsed      = _parse_json_response(raw_text)

    return InterpretationResult(
        drug_name=payload["top_drug_name"],
        reversal_score=payload["reversal_score"],
        provider_used="OpenAI",
        model_used=_OPENAI_MODEL,
        tokens_used=tokens_used,
        **parsed,
    )


# ==============================================================================
# JSON parsing
# ==============================================================================

_REQUIRED_FIELDS = {
    "executive_summary",
    "mechanism_of_action",
    "key_gene_targets",
    "clinical_relevance",
    "caveats",
    "confidence_level",
}


def _parse_json_response(raw: str) -> dict[str, Any]:
    """
    Extract and validate the JSON object from the raw LLM response string.

    Handles: markdown code fences, leading prose, trailing text, missing
    optional fields, and key_gene_targets not being a list.
    """
    text = raw.strip()
    text = re.sub(r"^```[a-zA-Z]*\n?", "", text).rstrip("`").strip()

    start = text.find("{")
    end   = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        text = text[start : end + 1]

    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise LLMResponseError(
            f"LLM response could not be parsed as JSON.\n"
            f"JSON error : {exc}\n"
            f"Raw text (first 600 chars):\n{raw[:600]}"
        ) from exc

    if not isinstance(data, dict):
        raise LLMResponseError(
            f"Expected a JSON object, got {type(data).__name__}."
        )

    for f in _REQUIRED_FIELDS:
        if f not in data:
            data[f] = [] if f == "key_gene_targets" else ""

    if not isinstance(data.get("key_gene_targets"), list):
        data["key_gene_targets"] = []

    normalised_targets = []
    for entry in data["key_gene_targets"]:
        if isinstance(entry, dict):
            normalised_targets.append({
                "gene":            str(entry.get("gene",            "")),
                "role_in_disease": str(entry.get("role_in_disease", "")),
                "drug_effect":     str(entry.get("drug_effect",     "")),
            })
    data["key_gene_targets"] = normalised_targets

    return {
        "executive_summary":   str(data.get("executive_summary",   "")),
        "mechanism_of_action": str(data.get("mechanism_of_action", "")),
        "key_gene_targets":    data["key_gene_targets"],
        "clinical_relevance":  str(data.get("clinical_relevance",  "")),
        "caveats":             str(data.get("caveats",             "")),
        "confidence_level":    str(data.get("confidence_level",    "")),
    }


# ==============================================================================
# Formatting utility
# ==============================================================================

def _wrap(text: str, width: int = 64, indent: str = "") -> str:
    """Word-wrap text for clean terminal rendering."""
    import textwrap
    return textwrap.fill(
        text, width=width,
        initial_indent=indent,
        subsequent_indent=indent,
    )