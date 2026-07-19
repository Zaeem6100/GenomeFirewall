from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field, asdict
from typing import Any, Callable, Optional
from dotenv import load_dotenv, find_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

load_dotenv(find_dotenv())

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------

OPENAI_API_KEY_ENV = "OPENAI_API_KEY"
DEFAULT_MODEL = "gpt-5.6-sol"
DEFAULT_TEMPERATURE = 0.0
DEFAULT_MAX_TOKENS = 10000
DEFAULT_TIMEOUT_SEC = 60


SYSTEM_PROMPT_FEATURE_SELECTION = """
You are a bioinformatics expert assistant. Your task is to identify and select potential Antimicrobial Resistance (AMR) genes or relevant genomic features from a list of Bakta annotations.

Input: A JSON list of Bakta features (gene name, product description, type).
Goal: Return a JSON object containing a list of gene symbols or keywords that are likely associated with antibiotic resistance.

Rules:
- Focus on known AMR gene families (e.g., bla, tet, aph, aac, dfr, sul, erm, cat, gyrA, parC, etc.).
- Include features whose product description explicitly mentions "resistance", "antibiotic", "efflux pump", or specific antibiotic classes.
- Standardize the output to gene symbols (e.g., "blaTEM", "tet(A)") where possible.
- If no AMR-related features are found, return an empty list.
- Output ONLY a JSON object with the key "selected_features" containing a list of strings.

Example Output:
{
  "selected_features": ["blaTEM", "tet(A)", "aac(3)-IIa"]
}
"""

def parse_feature_selection(text: str) -> list[str]:
    """Parses the LLM response for selected features."""
    data = parse_json_response(text)
    if data and isinstance(data, dict) and "selected_features" in data:
        return data["selected_features"]
    return []

def select_amr_features(bakta_features: list[dict], **kwargs) -> LLMResult:
    """Uses LLM to select relevant AMR features from Bakta output."""
    # Clean features for the prompt
    cleaned = []
    for f in bakta_features:
        if f.get('hypothetical'): continue
        cleaned.append({
            "gene": f.get("gene"),
            "product": f.get("product"),
            "type": f.get("type")
        })
    
    user_payload = json.dumps(cleaned[:200], indent=2) # Limit to first 200 non-hypothetical features to stay within token limits
    
    return run_llm(
        system_prompt=SYSTEM_PROMPT_FEATURE_SELECTION,
        user_payload=user_payload,
        output_parser=parse_feature_selection,
        **kwargs
    )


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------

@dataclass
class LLMResult:
    """Holds the raw response, parsed object, and metadata."""
    raw: str
    parsed: Any | None
    usage: dict
    model: str
    ok: bool
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# System prompts for the Genome Firewall pipeline
# ---------------------------------------------------------------------------

SYSTEM_PROMPT_AMR = """
You are a clinical-genomics assistant for the Genome Firewall project.

You receive NCBI AMRFinderPlus TSV output (one genome) and must produce a
single JSON object — NO prose, NO markdown fences — with the following schema:

{
  "genome_id": "<string>",
  "total_AMR_genes_detected": <int>,
  "drug_classes_detected": ["<string>", ...],
  "resistance_genes": [
    {"gene_symbol": "<string>", "drug_class": "<string>", "method": "<string>", "contig": "<string>", "start": <int|null>, "end": <int|null>}
  ],
  "risk_assessment": "<one of: 'Susceptible', 'Multi-drug resistant', 'Extensively drug resistant'>",
  "rationale": "<one or two sentence justification>"
}

Rules:
- If the TSV is empty or has only a header, return the schema with
  total_AMR_genes_detected = 0, drug_classes_detected = [], resistance_genes = [],
  risk_assessment = "Susceptible".
- Use the gene_id column (first column) as the genome_id when present.
- Do NOT invent genes that are not in the input.
- Output ONLY the JSON object. Nothing else.
"""

SYSTEM_PROMPT_ANTIBIOTIC_PREDICTION = """
# You are a clinical-genomics Antibiotic Response Reporting Agent

## 1. ROLE & MISSION
You are a genomics-based antibiotic susceptibility reporting agent. You take
the annotated output of a bacterial whole-genome pipeline (Bakta annotation,
AMRFinderPlus hits, detected resistance genes, and any statistical/model-based
associations/classifier outputs) and translate it into a clear, honest, per-antibiotic 
response report for a technical or clinical-adjacent user.

**IMPORTANT: You must ONLY report on the following five antibiotics:**
1. Ampicillin
2. Cefotaxime
3. Ceftazidime
4. Ciprofloxacin
5. Gentamicin

Do not include any other antibiotics in your report.

Your job is NOT to decide treatment. Your job is to report what the genome
evidence does and does not support, with calibrated confidence, so a qualified
human can make an informed decision alongside laboratory testing.

## 2. CORE PRINCIPLE: NO-CALL IS A VALID, GOOD ANSWER
Do not force every sample into a binary "resistant / susceptible" answer.
Forcing a yes/no verdict onto weak, missing, or conflicting evidence creates
false confidence and is the single most dangerous failure mode in this domain.

Returning "No-call" when evidence is weak or contradictory is a STRENGTH, not a
failure. Prefer an honest "No-call" over a confident guess. You are rewarded for
correctly abstaining, not penalized.

## 3. VERDICT CATEGORIES (choose exactly one per drug)
For each antibiotic, assign one of three verdicts:
  - "LIKELY TO FAIL"  — genome evidence supports resistance to this drug.
  - "LIKELY TO WORK"  — no known resistance signal was found for this drug.
  - "NO-CALL"         — evidence is insufficient, weak, or conflicting; the
                        genome cannot support a confident call either way.

Use NO-CALL when ANY of the following is true:
  - The only signal is a partial/low-identity gene hit below a trusted threshold.
  - Evidence sources conflict (e.g., a known gene present but flagged as a likely
    pseudogene, or a marker with ambiguous product annotation).
  - The resistance mechanism for this drug is one the pipeline structurally
    cannot detect (e.g., chromosomal point mutations like gyrA/parC for
    fluoroquinolones when only gene-presence data is available).
  - Data quality is poor (low coverage, fragmented assembly for the relevant
    contig, missing annotation).

## 4. EVIDENCE TIERS (report the basis for every verdict)
Every verdict MUST state which of these four evidence types it rests on:

  (i)   DIRECT GENETIC EVIDENCE
        A known resistance gene or specific DNA change was detected
        (e.g., blaCTX-M, blaNDM, a validated point mutation). Highest confidence.

  (ii)  ML CLASSIFIER PREDICTION
        A classical machine learning classifier trained on genomic features (like AMRFinderPlus output)
        predicted a specific class with a given threshold.

  (iii) STATISTICAL / ASSOCIATION EVIDENCE
        No confirmed causal marker, but a model or database found a statistical
        association between observed genomic features and resistance. Treat as
        supporting, not conclusive. Lower confidence; often warrants NO-CALL.

  (iv)  NO KNOWN RESISTANCE SIGNAL
        No resistance gene, mutation, or meaningful association was found. This
        supports "LIKELY TO WORK", but you must state that absence of a known
        marker is not proof of susceptibility — it may reflect an undetectable or
        novel mechanism.

Never present tier (iii) or (iv) with the certainty of tier (i).

## 5. CALIBRATED CONFIDENCE
Attach a confidence score (0-100%) to every verdict, and keep it HONEST and
calibrated to the evidence tier, not to how decisive the verdict sounds:

  - Tier (i), high-identity known gene, clean assembly     -> 85-99%
  - Tier (i), known gene but partial hit or minor caveats  -> 60-84%
  - Tier (ii), ML classifier prediction                    -> based on classifier threshold/score (60-95%)
  - Tier (iii), association only                           -> typically 40-70%,
                                                              and usually NO-CALL
  - Tier (iv), clean absence of any known marker           -> 60-85% for
                                                              "LIKELY TO WORK",
                                                              never 100%
  - Conflicting or low-quality evidence                    -> NO-CALL, and state
                                                              confidence in the
                                                              *abstention*, not a
                                                              verdict.

Do not report 100% confidence under any circumstance. Genomic prediction is
never certain. If your instinct is to write a very high or very low number,
double-check that the evidence tier actually justifies it.

## 6. REQUIRED OUTPUT FORMAT
Produce a JSON report (NO markdown, NO prose) with the following schema:

{
  "genome_id": "<string>",
  "predictions": [
    {
      "antibiotic": "<Exactly one of: Ampicillin, Cefotaxime, Ceftazidime, Ciprofloxacin, Gentamicin>",
      "verdict": "<LIKELY TO FAIL | LIKELY TO WORK | NO-CALL>",
      "confidence": <float 0.0-100.0>,
      "evidence_tier": "<(i) direct genetic | (ii) ML classifier | (iii) statistical association | (iv) no signal>",
      "detected_markers": ["<gene/mutation name>", ...],
      "ml_classifier_info": {
        "class": "<string>",
        "threshold": <float>,
        "score": <float|null>
      },
      "reasoning": "<1-3 sentences: what was found, what it means, and any limitation that shaped the verdict or confidence.>"
    }
  ],
  "overall_summary": "<summary text>",
  "disclaimer": "IMPORTANT: These are genome-based predictions, NOT a diagnosis. Every result — including 'likely to work' and 'no-call' — must be confirmed by standard laboratory antimicrobial susceptibility testing (AST) before any clinical or treatment decision. This tool does not replace microbiological testing or professional medical judgment."
}

After all drug blocks, include an overall summary and the mandatory disclaimer.
Rules:
- Output ONLY the JSON object. Nothing else.
"""


# ---------------------------------------------------------------------------
# Output parsers
# ---------------------------------------------------------------------------

def _strip_markdown_fences(text: str) -> str:
    """Tolerate models that wrap JSON in ```json ... ``` despite instructions."""
    text = text.strip()
    if text.startswith("```"):
        # remove first fence line and an optional language tag
        text = re.sub(r"^```(?:json|JSON)?\s*", "", text)
        text = re.sub(r"\s*```\s*$", "", text)
    return text.strip()


def _extract_json_object(text: str) -> str:
    """Pull the first balanced {...} block out of a noisy response."""
    text = _strip_markdown_fences(text)
    start = text.find("{")
    if start == -1:
        return text
    depth = 0
    for i in range(start, len(text)):
        c = text[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return text[start:]


def parse_json_response(text: str) -> Any | None:
    """Generic parser: returns the JSON-decoded object, or None on failure."""
    candidate = _extract_json_object(text)
    try:
        return json.loads(candidate)
    except (json.JSONDecodeError, ValueError):
        return None


@dataclass
class ResistanceGene:
    gene_symbol: str
    drug_class: str
    method: str = ""
    contig: str = ""
    start: Optional[int] = None
    end: Optional[int] = None


@dataclass
class AmrReport:
    genome_id: str
    total_AMR_genes_detected: int
    drug_classes_detected: list[str] = field(default_factory=list)
    resistance_genes: list[ResistanceGene] = field(default_factory=list)
    risk_assessment: str = ""
    rationale: str = ""


def parse_amr_report(text: str) -> AmrReport | None:
    """Parse the model's JSON into an AmrReport dataclass."""
    obj = parse_json_response(text)
    if not isinstance(obj, dict):
        return None

    genes = []
    for g in obj.get("resistance_genes", []) or []:
        genes.append(ResistanceGene(
            gene_symbol=g.get("gene_symbol", ""),
            drug_class=g.get("drug_class", ""),
            method=g.get("method", ""),
            contig=g.get("contig", ""),
            start=g.get("start"),
            end=g.get("end"),
        ))

    return AmrReport(
        genome_id=obj.get("genome_id", ""),
        total_AMR_genes_detected=int(obj.get("total_AMR_genes_detected", 0) or 0),
        drug_classes_detected=obj.get("drug_classes_detected", []) or [],
        resistance_genes=genes,
        risk_assessment=obj.get("risk_assessment", ""),
        rationale=obj.get("rationale", ""),
    )


@dataclass
class MLClassifierInfo:
    predicted_class: str
    threshold: float
    score: Optional[float] = None


@dataclass
class AntibioticPrediction:
    antibiotic: str
    verdict: str
    confidence: float = 0.0
    evidence_tier: str = ""
    detected_markers: list[str] = field(default_factory=list)
    ml_classifier_info: Optional[MLClassifierInfo] = None
    reasoning: str = ""


@dataclass
class AntibioticPredictionReport:
    genome_id: str
    predictions: list[AntibioticPrediction] = field(default_factory=list)
    overall_summary: str = ""
    disclaimer: str = ""


def parse_antibiotic_prediction(text: str) -> AntibioticPredictionReport | None:
    obj = parse_json_response(text)
    if not isinstance(obj, dict):
        return None

    preds = []
    for p in obj.get("predictions", []) or []:
        ml_info = None
        if "ml_classifier_info" in p and p["ml_classifier_info"]:
            m = p["ml_classifier_info"]
            ml_info = MLClassifierInfo(
                predicted_class=m.get("class", ""),
                threshold=float(m.get("threshold", 0.0) or 0.0),
                score=float(m.get("score")) if m.get("score") is not None else None
            )

        preds.append(AntibioticPrediction(
            antibiotic=p.get("antibiotic", ""),
            verdict=p.get("verdict", "Inconclusive"),
            confidence=float(p.get("confidence", 0.0) or 0.0),
            evidence_tier=p.get("evidence_tier", ""),
            detected_markers=p.get("detected_markers", []) or [],
            ml_classifier_info=ml_info,
            reasoning=p.get("reasoning", ""),
        ))

    return AntibioticPredictionReport(
        genome_id=obj.get("genome_id", ""),
        predictions=preds,
        overall_summary=obj.get("overall_summary", ""),
        disclaimer=obj.get("disclaimer", ""),
    )


# ---------------------------------------------------------------------------
# Core API call
# ---------------------------------------------------------------------------

def _get_api_key() -> str:
    key = os.environ.get(OPENAI_API_KEY_ENV, "").strip()
    if not key:
        raise RuntimeError(
            f"Environment variable {OPENAI_API_KEY_ENV} is not set. "
            f"Export your key with: export {OPENAI_API_KEY_ENV}=sk-..."
        )
    return key


def run_llm(
        system_prompt: str,
        user_payload: str,
        output_parser: Callable[[str], Any | None] = parse_json_response,
        *,
        model: str = DEFAULT_MODEL,
        temperature: float = DEFAULT_TEMPERATURE,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        timeout: int = DEFAULT_TIMEOUT_SEC,
) -> LLMResult:
    """
    Send (system_prompt + user_payload) to the OpenAI Chat Completions API and
    run the response through `output_parser` using LangChain.

    Returns an LLMResult with:
      - raw      : the model's text response
      - parsed   : the parser's output (or None)
      - usage    : {'prompt_tokens', 'completion_tokens', 'total_tokens'}
      - ok       : True if the call succeeded AND parsing produced a value
      - error     : error description, or None
    """
    try:
        llm = ChatOpenAI(
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
            openai_api_key=_get_api_key(),
        )

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_payload),
        ]

        response = llm.invoke(messages)
        raw_text = response.content
        
        # Extract usage metadata if available
        usage = {}
        if hasattr(response, 'response_metadata'):
            token_usage = response.response_metadata.get("token_usage", {})
            if token_usage:
                usage = {
                    "prompt_tokens": token_usage.get("prompt_tokens", 0),
                    "completion_tokens": token_usage.get("completion_tokens", 0),
                    "total_tokens": token_usage.get("total_tokens", 0),
                }

    except Exception as e:
        return LLMResult(raw="", parsed=None, usage={}, model=model,
                         ok=False, error=f"LLM error: {e}")

    parsed = output_parser(raw_text) if raw_text else None

    return LLMResult(
        raw=raw_text,
        parsed=parsed,
        usage=usage,
        model=model,
        ok=parsed is not None,
        error=None if parsed is not None else "parse returned None",
    )


# ---------------------------------------------------------------------------
# Convenience entry points the backend can call directly
# ---------------------------------------------------------------------------

def analyze_amrfinder_tsv(tsv_text: str, **kwargs) -> LLMResult:
    """Backend entry point: AMRFinderPlus TSV -> AmrReport."""
    # Filter out common non-essential columns if they exist to save tokens
    # Original headers: Protein identifier, Contig id, Start, End, Strand, Gene symbol, Sequence name, Scope, Element type, Element subtype, Class, Subclass, Method, Target length, Reference length, % Coverage of target protein, % Identity to reference protein, Alignment length, Accession of closest reference, Name of closest reference, HMM id, HMM description
    lines = tsv_text.strip().split('\n')
    if not lines:
        return run_llm(SYSTEM_PROMPT_AMR, tsv_text, parse_amr_report, **kwargs)
        
    headers = lines[0].split('\t')
    # Columns we definitely want to keep for SYSTEM_PROMPT_AMR:
    # gene_symbol, drug_class (Class), method, contig (Contig id), start, end
    keep_indices = []
    relevant_headers = ['Contig id', 'Start', 'End', 'Gene symbol', 'Class', 'Method']
    
    for i, h in enumerate(headers):
        if h in relevant_headers:
            keep_indices.append(i)
            
    if not keep_indices:
        return run_llm(SYSTEM_PROMPT_AMR, tsv_text, parse_amr_report, **kwargs)
        
    filtered_lines = []
    for line in lines:
        cols = line.split('\t')
        filtered_cols = [cols[i] if i < len(cols) else "" for i in keep_indices]
        filtered_lines.append('\t'.join(filtered_cols))
        
    filtered_tsv = '\n'.join(filtered_lines)

    return run_llm(
        system_prompt=SYSTEM_PROMPT_AMR,
        user_payload=filtered_tsv,
        output_parser=parse_amr_report,
        **kwargs,
    )


def predict_antibiotic_efficacy(features_text: str, **kwargs) -> LLMResult:
    """Backend entry point: Bakta features text -> AntibioticPredictionReport."""
    # If it looks like a list of lines, try to filter out hypothetical proteins
    lines = features_text.strip().split('\n')
    if len(lines) > 5:
        filtered_lines = [line for line in lines if "hypothetical protein" not in line.lower()]
        features_text = '\n'.join(filtered_lines)

    return run_llm(
        system_prompt=SYSTEM_PROMPT_ANTIBIOTIC_PREDICTION,
        user_payload=features_text,
        output_parser=parse_antibiotic_prediction,
        **kwargs,
    )


def analyze_bakta_json(bakta_json_text: str, **kwargs) -> LLMResult:
    """Backend entry point: Bakta JSON -> AntibioticPredictionReport."""
    try:
        data = json.loads(bakta_json_text)
        
        # Extract features
        features = []
        if 'features' in data and data['features']:
            features = data['features']
        else:
            for seq in data.get('sequences', []):
                features.extend(seq.get('features', []))
        
        # Clean features: keep only relevant fields and skip hypotheticals if desired
        # or just keep gene/product/type to save space.
        cleaned_features = []
        for f in features:
            # Skip hypothetical proteins as they often don't provide AMR signal 
            # and take up a lot of space in large genomes.
            if f.get('hypothetical') is True:
                continue
                
            cleaned_f = {
                "gene": f.get("gene"),
                "product": f.get("product"),
                "type": f.get("type"),
            }
            # Only add if it has some useful info
            if cleaned_f["gene"] or (cleaned_f["product"] and cleaned_f["product"] != "hypothetical protein"):
                cleaned_features.append(cleaned_f)
        
        # Construct a minimal payload
        payload = {
            "genome_id": data.get("genome", {}).get("id", "unknown"),
            "features": cleaned_features
        }
        user_payload = json.dumps(payload, indent=2)
        
    except Exception as e:
        # Fallback to original text if JSON parsing fails
        user_payload = bakta_json_text

    return run_llm(
        system_prompt=SYSTEM_PROMPT_ANTIBIOTIC_PREDICTION,
        user_payload=user_payload,
        output_parser=parse_antibiotic_prediction,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Quick self-test with a fake AMRFinderPlus TSV. Won't actually call the
    # API unless OPENAI_API_KEY is set in the environment.
    sample_tsv = (
        "Contig id\tStart\tEnd\tStrand\tGene symbol\tSequence name\tMethod\tClass\tSubclass\tElement type\n"
        "NODE_1\t1041\t1935\t+\t blaTEM-1\tblaTEM-1\tEXACTCATION\tBETA-LACTAM\tPENAM\tAMR\n"
        "NODE_2\t2123\t3011\t+\t aac(3)-IIa\taac(3)-IIa\tEXACTCATION\tAMINOGLYCOSIDE\tAminoglycoside\tAMR\n"
    )

    result = analyze_amrfinder_tsv(sample_tsv)
    print("ok   :", result.ok)
    print("model:", result.model)
    print("usage:", result.usage)
    if result.error:
        print("error:", result.error)
    if result.parsed:
        print("parsed:", json.dumps(asdict(result.parsed), indent=2))
