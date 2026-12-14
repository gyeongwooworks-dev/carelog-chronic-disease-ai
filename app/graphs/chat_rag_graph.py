"""ChatRAGGraph — LangGraph-based synchronous chatbot RAG graph.

API contract: `RAG/LangGraph_API계약_chat_v1.md`, stage 1 (mode=rag).
Design doc: `RAG/LangGraph_마이그레이션_계획.md`, chapter 5, stage 1.

Node flow:
    classify_intent
        ├── intent=medical_inquiry/service_guide/general
        └── classifies needs_health_data
    decide_after_classify
        ├── needs_health_data=true → fetch_health_data
        └── otherwise              → retrieve (general)
    fetch_health_data — DB lookup: UserHealthInfo + latest HealthRecord + latest DiseaseRisk
    decide_after_fetch_health
        ├── has_data=true  → retrieve (personalized: injects health snapshot into generate context)
        └── has_data=false → final_missing_info (prompts user to go to the data-entry page)
    retrieve → generate → evaluate (2-stage: 1st rule-based → 2nd LLM-based, 3-way classification + revision-count gate)
        ├── pass                                            → final_ok            (case 1)
        ├── generation_problem + revision_count<MAX         → generate            (case 2: regenerate)
        ├── retrieval_problem  + revision_count<MAX         → rewrite_query       (case 3: re-retrieve)
        └── revision_count >= MAX                           → final_fallback      (case 4)
    rewrite_query
        └── original question + prior eval feedback → new search query → re-enters retrieve

Inside evaluate (a single node, two stages):
    Stage 1, rule-based (deterministic, no LLM call)
        R1. No retrieval results          → retrieval_problem
        R2. Answer length < 30 chars       → generation_problem
        R3. Assertive/direct drug recommendation phrasing → generation_problem
        R4. medical_inquiry but missing advice to consult a doctor → generation_problem
    Stage-1 fail → classification ends immediately, LLM evaluation is skipped.
    Stage-1 pass → stage 2, LLM-based (6 criteria):
        1) Answers the question directly  2) Grounded in evidence  3) Accurate numeric interpretation
        4) Whether risk is overstated  5) Specificity of recommendations  6) Need for contraindication/caution notes

State: `ChatState` TypedDict — user_id/thread_id/original_question/intent/
    needs_health_data/missing_fields/health_data/retrieval_query/retrieved_docs/
    draft_answer/eval_result/eval_stage/eval_revision_count/eval_feedback/
    final_answer/sources/is_fallback/action_hint/disclaimer.
"""

from __future__ import annotations

import functools
import json
import logging
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from openai import AsyncOpenAI

from app.core import config
from app.graphs._shared.medical_evaluator import (
    _MEDICAL_TOPIC_KEYWORDS,
    EvalInput,
    EvalResultLiteral,
    EvalStageLiteral,
    extract_user_numbers,  # noqa: F401 — kept for external compatibility (preserves the old import location)
)
from app.graphs._shared.medical_evaluator import (
    evaluate as run_evaluator,
)
from app.graphs._shared.medical_evaluator import (
    format_context as _format_context,
)
from app.models.health import (
    DiseaseRisk,
    DiseaseType,
    HealthRecord,
    RecordType,
    UserHealthInfo,
)
from app.services.ml.retrieval import RetrievedChunk, SourceType, retrieve

_logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# Constants / policy
# ─────────────────────────────────────────────
MAX_REVISIONS = 2  # Combined cap for re-retrieval + regeneration (API contract eval_revision_count 0~2)
RETRIEVE_TOP_K = 7  # Default for general/service (raised 5→7 for extra chunks to offset BM25 synonym misses)
# medical_inquiry answers need all 4 facets — lifestyle, medication, follow-up, risk — captured at once for completeness.
# Cross-topic questions (smoking, complications, kidneys, etc.) span 3+ relevant sections, so expand 8→12.
RETRIEVE_TOP_K_MEDICAL = 12
# MIN_ANSWER_LEN and other evaluator rule constants have moved to app/graphs/_shared/medical_evaluator.py.

MEDICAL_DISCLAIMER = "본 답변은 의학적 진단을 대체하지 않습니다."
SERVICE_DISCLAIMER = ""
GENERAL_DISCLAIMER = MEDICAL_DISCLAIMER

MISSING_INFO_MESSAGE = "개인화된 답변을 드리려면 건강 정보가 필요해요. 건강 정보 입력 페이지로 이동하시겠습니까?"
# Immediate greeting reply — skips retrieve/generate/evaluate entirely for a <0.5s response.
GREETING_REPLY = (
    "안녕하세요! 무엇을 도와드릴까요? 건강 관련 질문이나 챗봇·챌린지 사용법이 궁금하시면 편하게 말씀해 주세요."
)
# Per-intent fallback message — branches because a medical disclaimer feels out of place on a service-guide answer.
FALLBACK_MEDICAL = (
    "현재 해당 질문에 대해 신뢰할 수 있는 답변을 생성하기 어려워요. "
    "구체적인 의료 사항은 담당 의사 또는 약사와 상담하시기를 권장합니다."
)
FALLBACK_SERVICE = (
    "찾으시는 기능 안내를 정확히 드리기 어려워요. 잠시 후 다시 시도하시거나 고객 지원/도움말 페이지에서 확인해 주세요."
)
# Backward compat: keeps the old import path (`from app.graphs.chat_rag_graph import FALLBACK_MESSAGE`) working.
FALLBACK_MESSAGE = FALLBACK_MEDICAL

# Stage-1 rule (R1~R5) constants, regexes, and drug-recommendation patterns have all moved to
# app/graphs/_shared/medical_evaluator.py.

# classify_intent prefilter — a conservative pattern that skips the LLM call for obvious greetings/short replies.
# The prefilter only applies when all match conditions are satisfied (any medical/service keyword falls through to the LLM).
# Also covers spacing variants like `좋은\s*아침`. Ending variations (`~이야`/`~이에요`/`~예요`) are
# absorbed by the trailing `[\s가-힣\w!?.,~]*`.
_GREETING_PATTERN = re.compile(
    r"^(안녕|안뇽|하이|hi|hello|반가|반갑|"
    r"좋은\s*(아침|오후|저녁|밤|하루)|"
    r"잘\s*(지내|있|있어|있나|있었)|오랜만|처음\s*뵙|"
    r"고마|감사|땡큐|thanks?|thank|"
    r"잘가|잘자|굿\s*모닝|굿\s*나잇|"
    r"수고|수고하|좋은\s*하루)"
    r"[\s가-힣\w!?.,~^]*[?.!~^]?$",
    re.IGNORECASE,
)
# Upper bound on prefilter-eligible length — longer input makes intent ambiguous, so defer to the LLM.
# 30 chars covers phrases up to roughly "좋은 아침이에요 오늘도 잘 부탁드려요".
_PREFILTER_MAX_LEN = 30

# Forced guard for self-status queries — even if the classify LLM mistakenly sets needs_health_data=False,
# an unambiguous first-person status question forces it back to true (protective guard for stage-2 review, N1).
# e.g. "나 어때?", "내 상태 어때?", "나는?", "나 괜찮아?", "저는 어때요" — true on regex match.
#
# False-positive prevention (security review H-1):
#   - A bare noun ("건강"/"상태"/"컨디션") alone can't be distinguished from a general medical question, so it doesn't match.
#     (blocks false positives on general questions like "내 건강식단" / "나 건강검진" / "저 건강관리법")
#   - Only recognized as a self-status evaluation when combined with an evaluative verb/adjective (어때/괜찮/평가/봐줘).
_PERSONAL_STATUS_PATTERN = re.compile(
    r"^(나|저|내|제)\s*(는|도|만)?\s*"
    # Only evaluative verbs/adjectives allowed — bare "건강/상태/컨디션" nouns are excluded
    r"(어때|어떤가|어떻|괜찮|괜찮은가)"
    r"[\s가-힣\w!?.,~]*[?.!~]?$"
)
# "내/제/나의/저의 + 상태/건강/컨디션 + evaluative verb" — the verb combination is required.
_PERSONAL_STATUS_NOUN_PATTERN = re.compile(
    r"^(내|제|나의|저의)\s*(상태|건강|건강\s*상태|컨디션)\s+"
    r"(어때|어떤가|어떻|괜찮|평가|봐줘|봐주세요)"
    r"[\s가-힣\w!?.,~]*[?.!~]?$"
)
# Bare first-person questions — "나는?", "저는?", "내가?" (only 2+ char first-person forms; M-2: single-char "나?"/"저?" excluded).
_PERSONAL_BARE_PATTERN = re.compile(r"^(나는|저는|내가|제가)\s*\?\s*$")

# Detects health-status summary requests — routes to a direct DB-data summary path without RAG.
# "내 건강상태 어때?", "내 건강 알려줘", "제 컨디션 어떤가요?"
_HEALTH_SUMMARY_PATTERN = re.compile(
    r"^(?:내|제|나의|저의)?\s*(건강|건강\s*상태|컨디션|상태)\s*"
    r"(어때|어떤가|어떻|괜찮|평가|봐줘|봐주세요|알려줘|알려주세요)"
    r"[\s가-힣\w!?.,~]*[?.!~]?$"
)

# N2 guard: drug names / medication storage-and-usage or hospital/care-referral questions → always force medical_inquiry.
# Blocks cases where the LLM misclassifies as service_guide on the grounds that diseases=[].
_DRUG_KEYWORD_PATTERN = re.compile(
    r"인슐린|스타틴|와파린|메트포르민|티카그렐러|아스피린|"
    r"혈압약|당뇨약|고지혈증약|이뇨제|베타차단제|"
    r"보관\s*(방법|온도|기간|법)|용법|용량|복용\s*(방법|법)|처방전",
    re.IGNORECASE,
)
_HOSPITAL_KEYWORD_PATTERN = re.compile(
    r"어느\s*(병원|과|진료과)|병원\s*(가야|추천|선택)|진료\s*(과|받을|예약)|처방\s*(받을|전)",
)

# N3 guard: detects inline numeric values in the query → forces needs_health_data to False.
# Prevents the LLM from misclassifying a query that already contains numbers as "needs the user's own DB data",
# which would otherwise fall through fetch_health_data → has_health_data=False → final_missing_info.
# Pattern: medical value units or risk-score-style numbers (decimals included)
# e.g. "공복혈당 145", "HbA1c 7.8%", "위험도 0.12", "혈압 142/91", "LDL 95 mg/dL"
_INLINE_NUMERIC_PATTERN = re.compile(
    r"\d+\.?\d*\s*%"  # percentage values (HbA1c 7.8%, 위험도 12%)
    r"|\d+\.?\d*\s*(mg/dL|mmHg|kg|cm|kcal)"  # values with units
    r"|위험도\s*\d+\.?\d*"  # risk score (0.12, 0.35, etc.)
    r"|혈압\s*\d+/\d+"  # blood pressure value (130/85)
    r"|(공복혈당|혈당|LDL|HDL|중성지방|HbA1c|당화혈색소|콜레스테롤)\s*\d+",  # lab item + value
)


# Prefilter extension: unambiguous service-question patterns — length-independent, skips the LLM when no medical keyword is present
# Questions about app features like password/login/sign-up/account deletion
_SERVICE_PREFILTER_PATTERN = re.compile(
    r"비밀번호\s*(변경|찾기|재설정|초기화|설정|잊|까먹)"
    r"|로그인\s*(방법|이?\s*안|못|문제|오류|에러|안\s*되)"
    r"|회원\s*(가입|탈퇴|정보\s*수정|등록)"
    r"|아이디\s*(찾기|변경|잊)"
    r"|앱\s*(설치|다운|업데이트|오류|버그|삭제)"
    r"|알림\s*(설정|끄기|켜기|받기|안\s*와)"
    r"|탈퇴\s*(방법|하고\s*싶|하려)",
    re.IGNORECASE,
)

# N4 guard pattern: general drug-information questions (side effects, efficacy, mechanism, dosing schedule, etc.)
# These are answerable without the user's own numbers/data → forces needs_health_data to False
_DRUG_GENERAL_INFO_PATTERN = re.compile(
    r"부작용|이상반응|근육통|근육통증|횡문근융해|두통|어지럼"
    r"|약\s*(끊|중단|바꿔|바꾸|그냥\s*먹|먹어도\s*되)"
    r"|효과|효능|작용|기전|원리"
    r"|언제\s*먹|어떻게\s*먹|같이\s*먹|함께\s*먹",
    re.IGNORECASE,
)

# Detects pediatric-related questions — sets is_pediatric=True so retrieval includes pediatric_only sections
_PEDIATRIC_PATTERN = re.compile(
    r"소아|어린이|아이(?!디)|청소년|소년|소녀"
    r"|\d{1,2}\s*세\s*(?:아이|아동|어린|소아|청소년|남아|여아)",
    re.IGNORECASE,
)

# Prefilter extension: unambiguous personal-info questions — handled immediately as out of scope
_PERSONAL_INFO_PREFILTER_PATTERN = re.compile(
    r"^(내|제|나의|저의)?\s*(이름|나이|생년월일|전화번호|주소|성별)\s*(이\s*뭐야|이\s*뭐에요|뭐야|뭐에요|알아요?\??|알려줘|뭔가요\??|뭐예요\??)\s*\??$",
    re.IGNORECASE,
)

# ── Code-based classification patterns (replace LLM judgment) ───────────────────────────────────
# Detects first-person health questions — used to decide needs_health_data=True.
# Avoids false positives like "내일"/"내용"/"내과": only allows a particle/space after (내|제).
_FIRST_PERSON_PATTERN = re.compile(
    r"(나|저)(는|도|의|가|에게|한테|를|을|\s|$)"
    r"|(내|제)(가|는|도|의|\s)"
    r"|본인"
)

# Detects challenge recommendation requests — used to decide needs_challenge_catalog=True.
_CHALLENGE_CATALOG_PATTERN = re.compile(
    r"(챌린지|운동\s*프로그램|생활습관\s*프로그램).{0,20}(추천|맞는|적합|좋은|어떤|골라|알려)"
    r"|(추천|맞는|적합|어떤).{0,20}(챌린지|운동\s*프로그램)"
    r"|챌린지\s*(추천|맞는|골라|알려줘|알려주)",
    re.DOTALL,
)

# Detects diseases — used to decide diseases.
_DISEASE_PATTERNS: dict[str, re.Pattern[str]] = {
    "diabetes": re.compile(
        r"당뇨|혈당|HbA1c|당화혈색소|인슐린|저혈당|고혈당|공복혈당|식후혈당"
        r"|메트포르민|SGLT.?2억제제|GLP.?1|당뇨약|인슐린\s*펜"
    ),
    "hypertension": re.compile(r"고혈압|혈압|수축기|이완기|DASH\s*식단"),
    "dyslipidemia": re.compile(
        r"이상지질혈증|고지혈증|콜레스테롤|LDL|HDL|중성지방|TG\b|스타틴|동맥경화"
        r"|심혈관\s*(환자|질환|위험|관리)|금연.*위험|위험.*금연"
    ),
}

# Detects topics — used to decide topics. Order doesn't matter; all matching patterns apply.
_TOPIC_PATTERNS: dict[str, re.Pattern[str]] = {
    "medication": re.compile(
        r"약물|약제|약품|복용|처방|부작용|이상반응|보관|용법|용량|혈압약|당뇨약|고지혈증약"
        r"|인슐린|스타틴|와파린|메트포르민|티카그렐러|아스피린|이뇨제|베타차단제"
    ),
    "exercise": re.compile(r"운동|신체활동|유산소|근력|걷기|달리기|조깅|스트레칭"),
    "diet": re.compile(r"식단|식이|식사|영양|저염|저지방|저당|음식|먹는|먹어|먹을|먹고|섭취|칼로리|DASH"),
    "weight": re.compile(r"체중|비만|BMI|살|다이어트|허리둘레|과체중"),
    "smoking": re.compile(r"금연|흡연|담배"),
    "alcohol": re.compile(r"음주|절주|술"),
    "complication": re.compile(r"합병증|신장|망막|신경병증|알부민뇨|단백뇨|뇌졸중|심근경색|심부전|말초혈관"),
    "risk": re.compile(r"위험도|위험인자|위험군|심혈관\s*위험|위험\s*평가|위험\s*분석"),
    "monitoring": re.compile(r"측정|모니터링|목표\s*수치|추적|자가\s*측정|혈압\s*재|혈당\s*재|관리\s*목표"),
    "diagnosis": re.compile(r"진단|기준|분류|선별|검사|수치\s*해석|정상\s*범위"),
    "lifestyle": re.compile(r"생활습관|수면|스트레스|자기관리|일상|관리\s*(방법|전략|개선|지침)"),
    "challenge": re.compile(r"챌린지|챌린지\s*참여|챌린지\s*인증"),
    "service": re.compile(
        r"사용법|기능|포인트|인증|로그인|회원|알림|앱|서비스\s*안내|이용\s*방법"
        r"|비밀번호|아이디|패스워드|탈퇴|가입"
    ),
}


def _detect_diseases(question: str) -> list[str]:
    """Detects relevant diseases in the question via code (pattern matching)."""
    return [d for d, pat in _DISEASE_PATTERNS.items() if pat.search(question)]


def _detect_topics(question: str, intent: str) -> list[str]:
    """Detects relevant topics in the question via code (pattern matching)."""
    if intent == "general":
        return []
    return [t for t, pat in _TOPIC_PATTERNS.items() if pat.search(question)]


def _looks_like_personal_status_question(text: str) -> bool:
    """Supplements LLM classification — heuristic check for an unambiguous self-status evaluation request."""
    stripped = text.strip()
    if len(stripped) > 20:  # Too long risks other keywords mixing in the intent → defer to the LLM
        return False
    return bool(
        _PERSONAL_STATUS_PATTERN.match(stripped)
        or _PERSONAL_STATUS_NOUN_PATTERN.match(stripped)
        or _PERSONAL_BARE_PATTERN.match(stripped)
    )


IntentLiteral = Literal["medical_inquiry", "service_guide", "general"]
# EvalResultLiteral / EvalStageLiteral are re-exported from _shared.medical_evaluator.
# Disease key that classify_intent produces and passes through to the retrieve.disease filter.
DiseaseLiteral = Literal["diabetes", "hypertension", "dyslipidemia", "general"]


# ─────────────────────────────────────────────
# State
# ─────────────────────────────────────────────
class ChatState(TypedDict, total=False):
    """Shared state passed between ChatRAGGraph nodes."""

    # Input
    # user_id is typed Any because it spans the project's still-in-progress User PK int → UUID
    # migration. Tortoise's filter handles it according to the actual column type.
    user_id: Any
    thread_id: str
    original_question: str

    # classify_intent
    intent: IntentLiteral
    # diseases — supports multi-disease routing. A single entry means one disease; two means an OR match.
    # e.g. "당뇨병 환자의 이상지질혈증" → ["diabetes", "dyslipidemia"]
    diseases: list[DiseaseLiteral]
    topics: list[str]  # Topic list extracted by classify_intent (used as a retrieve filter)
    needs_health_data: bool
    needs_challenge_catalog: bool  # Also search the challenge catalog (mixed medical+service case)
    missing_fields: list[str]
    action_hint: str | None
    is_greeting: bool  # Prefilter-hit signal — skips both retrieve/generate and goes to final_greeting
    is_health_summary: bool  # Health-status summary request — formats DB data directly, no RAG

    # fetch_health_data
    health_data: dict[str, Any] | None
    # Distinct from needs_health_data: whether the user actually has meaningful health data in the DB.
    # Branch matrix: needs=true & has=false → MISSING_INFO, needs=true & has=true → personalized,
    # needs=false → general RAG (has doesn't matter).
    has_health_data: bool

    # retrieve
    retrieval_query: str
    retrieved_docs: list[RetrievedChunk]

    # generate / evaluate loop
    draft_answer: str
    eval_result: EvalResultLiteral
    eval_stage: EvalStageLiteral  # Which stage (rule/llm) made the decision (for debugging/auditing)
    eval_revision_count: int
    eval_feedback: str

    # final
    final_answer: str
    sources: list[RetrievedChunk]
    is_fallback: bool
    disclaimer: str
    model_version: str
    confidence: float

    error: str | None
    # Evaluation-mode flag — when True, skips fetch_health_data (DB lookup) and goes straight to retrieve.
    # Injected by ragas_eval.py on the ainvoke call.
    eval_mode: bool
    # Whether the question is pediatric-related — when True, retrieve includes pediatric_only sections.
    is_pediatric: bool


# ─────────────────────────────────────────────
# Result type (returned to callers outside the graph)
# ─────────────────────────────────────────────
@dataclass(slots=True)
class ChatRAGResult:
    answer: str
    sources: list[RetrievedChunk] = field(default_factory=list)
    intent: IntentLiteral = "general"
    needs_health_data: bool = False
    has_health_data: bool = False  # Whether the user has meaningful health data in the DB
    missing_fields: list[str] = field(default_factory=list)
    action_hint: str | None = None
    is_fallback: bool = False
    eval_revision_count: int | None = None
    disclaimer: str = MEDICAL_DISCLAIMER
    confidence: float = 0.0
    model_version: str = "chatragraph-v1"


# ─────────────────────────────────────────────
# OpenAI client
# ─────────────────────────────────────────────
_client: AsyncOpenAI | None = None


def _get_client() -> AsyncOpenAI:
    global _client
    if _client is None:
        if not config.OPENAI_API_KEY:
            raise RuntimeError("OPENAI_API_KEY 가 비어 있어 ChatRAGGraph 를 실행할 수 없습니다.")
        # Production stability: the SDK's default 600s timeout would tie up a FastAPI worker for
        # minutes if OpenAI stalls. Use config's shorter timeout + fewer retries so the graph falls
        # through to the fallback node instead.
        _client = AsyncOpenAI(
            api_key=config.OPENAI_API_KEY,
            timeout=config.OPENAI_REQUEST_TIMEOUT,
            max_retries=config.OPENAI_MAX_RETRIES,
        )
    return _client


def _safe_err_repr(e: BaseException) -> str:
    head = str(e).splitlines()[0] if str(e) else ""
    return f"{type(e).__name__}: {head[:160]}"


def _timed_node(func: Callable[[ChatState], Awaitable[dict[str, Any]]]) -> Any:
    """Node-function decorator — logs start/end time plus elapsed ms at INFO level.

    During REPL/local debugging with logging level INFO or above, per-node elapsed time becomes visible.
    In production it's effectively disabled by turning the log level down.

    return Any: the wrapper's type is exposed as Any to stay compatible with LangGraph's broad generic
    union signature for `StateGraph.add_node` (exact type matching happens inside the library).
    """

    @functools.wraps(func)
    async def wrapper(state: ChatState) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            return await func(state)
        finally:
            elapsed_ms = (time.perf_counter() - t0) * 1000
            _logger.info("[node:%s] %.0fms", func.__name__, elapsed_ms)

    return wrapper


# ─────────────────────────────────────────────
# Node 1: classify_intent
# ─────────────────────────────────────────────
_CLASSIFY_PROMPT = """당신은 만성질환(고혈압·당뇨·이상지질혈증) 생활습관 관리 챗봇의 라우터입니다.
사용자의 질문을 분석해 아래 JSON 형식으로만 응답하세요. JSON 외 텍스트는 절대 포함하지 마세요.

{{
  "intent": "medical_inquiry" | "service_guide" | "general",
  "rationale": "한 줄 설명"
}}

== intent ==
- "medical_inquiry": 의학 정보 질문 (증상·진단 기준·약물·식이·운동·합병증·검사 등)
- "service_guide": 앱 사용법·챌린지·포인트·인증·로그인 등 기능 안내 질문. AI 위험도 예측 기능·결과 의미·예측 대상 질환·예측 방식 등 서비스 AI 기능 설명도 포함. 이름·나이·전화번호·주소·생년월일·성별 등 본인 개인정보를 챗봇에 직접 묻는 질문도 포함 (예: "내 이름이 뭐야?", "내 전화번호 알려줘", "나이 몇살이야?", "내 정보 보여줘").
- "general": 위 둘에 명확히 안 맞거나 인사·잡담
- 둘 다 관련된 혼합형(예: "내 상태에 맞는 식단·챌린지")은 medical_inquiry 우선.

== topics (list) ==
질문이 해당하는 의료 주제 카테고리. intent=medical_inquiry 일 때 retrieve 필터로 사용.
- "diagnosis"   : 진단 기준·선별검사·분류·수치 해석
- "medication"  : 약물치료·처방·부작용·약물 상호작용·보관·용법·용량
- "lifestyle"   : 복합 생활습관 (자기관리·수면·스트레스·환자중심치료 등 단일 서브토픽으로 분류 불가한 경우)
- "exercise"    : 운동요법 (유산소·근력·신체활동 권고)
- "diet"        : 식사요법·영양 (저염·저지방·저당·식이패턴 포함)
- "weight"      : 체중/비만 관리
- "smoking"     : 금연
- "alcohol"     : 절주
- "complication": 합병증·동반질환·장기 손상
- "risk"        : 위험도 평가·위험인자·심혈관 위험
- "monitoring"  : 혈압/혈당 측정·추적관리·목표 수치·모니터링
- "service"     : 서비스 이용안내·기능설명 (intent=service_guide 일 때)
- "challenge"   : 챌린지 참여·인증·추천 (needs_challenge_catalog=true 일 때)
예시:
- "당뇨 식단 어떻게 해야 해?" → ["diet"]
- "스타틴 자몽이랑 먹어도 돼?" → ["medication"]
- "인슐린 펜 보관 방법" → ["medication"]
- "당뇨 합병증 예방" → ["complication", "exercise", "diet"]
- "혈압 목표 수치" → ["monitoring", "diagnosis"]
- "챌린지 추천해줘" → ["challenge", "service"]
- "비밀번호 변경" → ["service"]
- "금연하면 혈압에 좋나요?" → ["smoking", "risk"]
- "고혈압 운동 추천" → ["exercise"]
- "비만인데 혈당 관리" → ["weight", "diet"]
intent=general 이면 [].

== needs_challenge_catalog ==
질문이 **챌린지/운동 프로그램/생활습관 추천 또는 위험도 기반 식단 추천**을 요구하는지.
- true: "어떤 챌린지", "챌린지 추천", "운동 프로그램 추천", "식단·챌린지", "생활습관 챌린지" 등
- true: 위험도 점수(예: "위험도 45%", "위험도 점수 88%")와 함께 "식단 추천"을 묻는 질문
  예: "당뇨 위험도 점수가 88%이고 공복혈당 98, HbA1c 8.3%입니다. 어떤 식단이 좋을까요?" → true
  예: "심혈관 위험도 점수가 78%, LDL 80인데 어떤 식단이 좋을까요?" → true
- false: 위험도 점수 없이 일반 의학 질문 / 서비스 사용법 질문
true 면 retrieve 가 의료 진료지침과 함께 CHALLENGE_CATALOG 도 함께 검색해 답변 근거로 사용.

== diseases (list) ==
질문이 관련된 질환들을 list 로 (1개 또는 여러 개). 빈 list 면 질환 비특화 / 서비스 질문.
- "diabetes": 당뇨·혈당·HbA1c·당화혈색소·인슐린·당뇨병 합병증
- "hypertension": 고혈압·혈압 (수축기/이완기)·DASH 식단
- "dyslipidemia": 이상지질혈증·콜레스테롤·LDL·HDL·중성지방·스타틴·동맥경화
예시:
- "당뇨병 진단 기준" → ["diabetes"]
- "당뇨병 환자의 이상지질혈증 관리" → ["diabetes", "dyslipidemia"] (multi-disease 라우팅)
- "운동 권고" → [] (질환 비특화)
- "챌린지 인증 방법" → [] (서비스 질문)
- "인슐린 펜 보관 방법" → ["diabetes"] (의약품 보관·관리는 medical_inquiry)
- "고혈압인데 어떤 병원 가야 하나요" → ["hypertension"] (진료 안내도 medical_inquiry)

== intent 혼동 방지 ==
다음은 반드시 medical_inquiry (service_guide 아님):
- 약품명·의약품이 포함된 보관/용법/복용 질문: "인슐린", "스타틴", "와파린", "메트포르민" 등
- 병원·진료·처방 안내 질문: "어느 병원", "진료과", "처방"
- 증상·진단·합병증 질문 (service_guide 로 분류 절대 금지)
- **위험도 점수/수치가 포함돼도 식단·운동·생활습관·약물 정보를 묻는 질문은 medical_inquiry**
  예: "당뇨 위험도 점수가 45%이고 공복혈당 85, HbA1c 7.8%입니다. 어떤 식단이 좋을까요?" → medical_inquiry, diseases=["diabetes"], topics=["diet"]
  예: "위험도 88%, 혈압 148/94mmHg입니다. 식단 추천 부탁드립니다." → medical_inquiry, diseases=["hypertension"], topics=["diet"]
  예: "심혈관 위험도 점수가 78%, LDL 80, HDL 52 mg/dL인데 어떤 식단이 좋을까요?" → medical_inquiry, diseases=["dyslipidemia"], topics=["diet"]
  예: "여성인데 심혈관 위험도 34%, LDL 110이면 식단 추천해줘." → medical_inquiry, diseases=["dyslipidemia"], topics=["diet"]

질문: {question}
"""


def _heuristic_prefilter(question: str) -> dict[str, Any] | None:
    """Handles cases that can be decided immediately without an LLM call.

    Three paths:
      A. Unambiguous service-feature question (password/login/account, etc.) → returns service_guide immediately
      B. Unambiguous personal-info question (name/age, etc.) → returns general (out of scope) immediately
      C. Greeting/thanks/farewell (30 chars or fewer, no medical/service keywords) → returns general immediately

    Returns None on no match, deferring to the LLM.
    """
    stripped = question.strip()

    # A. Unambiguous service-feature question → returns service_guide immediately, no LLM call
    # Only when no medical keyword is present (guards against edge cases like "당뇨 환자 비밀번호")
    # is_greeting=False: this isn't a greeting reply — retrieve/generate still produce a real answer.
    if _SERVICE_PREFILTER_PATTERN.search(stripped):
        has_medical = any(kw.lower() in stripped.lower() for kw in _MEDICAL_TOPIC_KEYWORDS)
        if not has_medical:
            _logger.info("classify_intent prefilter SERVICE hit: %s", stripped[:30])
            return {
                "intent": "service_guide",
                "diseases": [],
                "topics": ["service"],
                "needs_health_data": False,
                "needs_challenge_catalog": False,
                "missing_fields": [],
                "action_hint": None,
                "is_greeting": False,
            }

    # B. Greeting/thanks/farewell (unchanged logic) — personal-info questions are handled once, at the top of classify_intent
    if len(stripped) > _PREFILTER_MAX_LEN:
        return None
    lowered = stripped.lower()
    for kw in _MEDICAL_TOPIC_KEYWORDS:
        if kw.lower() in lowered:
            return None
    for kw in ("챌린지", "포인트", "인증", "로그인", "회원", "알림", "예측"):
        if kw in stripped:
            return None
    if not _GREETING_PATTERN.match(stripped):
        return None

    return {
        "intent": "general",
        "diseases": [],
        "topics": [],
        "needs_health_data": False,
        "needs_challenge_catalog": False,
        "missing_fields": [],
        "action_hint": None,
        "is_greeting": True,
    }


async def classify_intent(state: ChatState) -> dict[str, Any]:  # noqa: C901
    # Personal-info questions (name/age, etc.) → route to service_guide so service_system.txt rule 5 applies.
    # is_greeting=False, so it still flows through retrieve/generate.
    if _PERSONAL_INFO_PREFILTER_PATTERN.match(state["original_question"].strip()):
        _logger.info("classify_intent prefilter PERSONAL_INFO hit: %s", state["original_question"][:30])
        return {
            "intent": "service_guide",
            "diseases": [],
            "topics": ["service"],
            "needs_health_data": False,
            "needs_challenge_catalog": False,
            "missing_fields": [],
            "action_hint": None,
            "is_greeting": False,
        }

    # A conservative heuristic resolves unambiguous greetings/short replies immediately, without an LLM call.
    # When is_greeting=True, decide_after_classify branches straight to final_greeting, skipping both retrieve/generate.
    prefilter = _heuristic_prefilter(state["original_question"])
    if prefilter is not None:
        _logger.info("classify_intent prefilter hit (skip LLM, skip retrieve/generate)")
        return prefilter

    try:
        client = _get_client()
        resp = await client.chat.completions.create(
            model=config.OPENAI_CHAT_MODEL,
            messages=[
                {"role": "system", "content": "한국어로 분류만 수행하는 JSON 응답기."},
                {"role": "user", "content": _CLASSIFY_PROMPT.format(question=state["original_question"])},
            ],
            temperature=0.0,
            response_format={"type": "json_object"},
        )
        data = json.loads(resp.choices[0].message.content or "{}")
    except Exception as e:  # noqa: BLE001
        _logger.warning("classify_intent 실패, general 폴백: %s", _safe_err_repr(e))
        return {
            "intent": "general",
            "disease": None,
            "needs_health_data": False,
            "missing_fields": [],
            "action_hint": None,
        }

    intent = data.get("intent")
    if intent not in ("medical_inquiry", "service_guide", "general"):
        intent = "general"

    # N2 guard: drug-name/storage/usage/hospital keywords → force medical_inquiry unconditionally.
    # Corrects cases where the LLM misclassifies as service_guide on the grounds that diseases=[].
    # (e.g. "인슐린 펜 보관 방법", "고혈압인데 어느 병원 가야 하나요")
    if intent != "medical_inquiry" and (
        _DRUG_KEYWORD_PATTERN.search(state["original_question"])
        or _HOSPITAL_KEYWORD_PATTERN.search(state["original_question"])
    ):
        _logger.info("classify_intent N2 guard hit — 약품/병원 질문 강제 medical_inquiry")
        intent = "medical_inquiry"

    # Code-based: needs_challenge_catalog — decided by challenge/exercise-program recommendation keywords.
    needs_challenge = bool(_CHALLENGE_CATALOG_PATTERN.search(state["original_question"]))

    # First-person + challenge-recommendation combination → must be medical_inquiry.
    # Corrects, via code, the LLM's error of classifying "챌린지 = service feature" as service_guide.
    if needs_challenge and bool(_FIRST_PERSON_PATTERN.search(state["original_question"])):
        intent = "medical_inquiry"

    # Code-based: needs_health_data — decided by the combination of intent=medical_inquiry + first-person phrasing.
    # Decided by code rather than LLM judgment to remove non-determinism.
    is_health_summary = bool(_HEALTH_SUMMARY_PATTERN.match(state["original_question"].strip()))
    needs = is_health_summary or (
        intent == "medical_inquiry" and bool(_FIRST_PERSON_PATTERN.search(state["original_question"]))
    )
    missing = ["profile"] if needs else []

    # Code-based: diseases / topics — decided by keyword patterns.
    diseases = _detect_diseases(state["original_question"])
    topics = _detect_topics(state["original_question"], intent)

    is_pediatric = bool(_PEDIATRIC_PATTERN.search(state["original_question"]))

    return {
        "intent": intent,
        "diseases": diseases,
        "topics": topics,
        "needs_health_data": needs,
        "is_health_summary": is_health_summary,
        "needs_challenge_catalog": needs_challenge,
        "missing_fields": missing if needs else [],
        "action_hint": "navigate_to_health_info" if needs else None,
        "is_pediatric": is_pediatric,
    }


def decide_after_classify(state: ChatState) -> Literal["final_greeting", "fetch_health_data", "retrieve"]:
    if state.get("is_greeting"):
        return "final_greeting"
    # In eval_mode, skip fetch_health_data (DB lookup) and go straight to retrieve.
    # Prevents the case where, even with needs_health_data=True, the eval environment has no user DB,
    # so it would fall through to final_missing_info and end up with zero context.
    if state.get("eval_mode"):
        return "retrieve"
    return "fetch_health_data" if state.get("needs_health_data") else "retrieve"


async def final_greeting(state: ChatState) -> dict[str, Any]:
    """Immediate-reply node for greetings/short replies — skips retrieve/generate/evaluate entirely.

    Only entered on a classify_intent prefilter hit. Zero LLM calls + zero DB lookups →
    response time < 0.5s.
    """
    return {
        "final_answer": GREETING_REPLY,
        "sources": [],
        "is_fallback": False,
        "disclaimer": "",  # No medical disclaimer needed for a greeting reply
        "confidence": 1.0,
        "model_version": "chatragraph-v1",
    }


# ─────────────────────────────────────────────
# Node: fetch_health_data
# ─────────────────────────────────────────────
async def _fetch_user_health_snapshot(user_id: Any) -> dict[str, Any] | None:
    """Fetches, in one pass, the user's static profile + latest measurement per record type + latest risk per disease.

    Returns:
        None: the user has **never meaningfully entered health data** (no UserHealthInfo row, or the
              row exists but its core fields are empty and there's no HealthRecord at all)
        dict: a snapshot with profile/recent_records/disease_risks keys
    """
    profile = await UserHealthInfo.filter(user_id=user_id).first()

    recent_records: dict[str, dict[str, Any]] = {}
    for rt in RecordType:
        rec = (
            await HealthRecord.filter(user_id=user_id, record_type=rt, is_deleted=False)
            .order_by("-measured_at")
            .first()
        )
        if rec is None:
            continue
        recent_records[rt.value] = {
            "primary_value": float(rec.primary_value),
            "secondary_value": float(rec.secondary_value) if rec.secondary_value is not None else None,
            "unit": rec.unit,
            "sub_type": str(rec.sub_type) if rec.sub_type else None,
            "measured_at": rec.measured_at.isoformat(),
        }

    risks: dict[str, dict[str, Any]] = {}
    for dt in DiseaseType:
        r = await DiseaseRisk.filter(user_id=user_id, disease_type=dt).order_by("-calculated_at").first()
        if r is None:
            continue
        risks[dt.value] = {
            "risk_score": float(r.risk_score),
            "risk_level": str(r.risk_level),
            "calculated_at": r.calculated_at.isoformat(),
        }

    # has_data determination: counts only if at least one of the core profile fields (height/weight/waist)
    # or a measurement (HealthRecord) is present
    has_profile_core = profile is not None and (
        profile.height_cm is not None or profile.weight_kg is not None or profile.waist_cm is not None
    )
    has_data = has_profile_core or len(recent_records) > 0

    if not has_data:
        return None

    snapshot: dict[str, Any] = {
        "profile": (
            {
                "height_cm": float(profile.height_cm) if profile and profile.height_cm is not None else None,
                "weight_kg": float(profile.weight_kg) if profile and profile.weight_kg is not None else None,
                "waist_cm": float(profile.waist_cm) if profile and profile.waist_cm is not None else None,
                "current_smoker": (
                    int(profile.current_smoker) if profile and profile.current_smoker is not None else None
                ),
                "alcohol_freq_y": (
                    int(profile.alcohol_freq_y) if profile and profile.alcohol_freq_y is not None else None
                ),
                "family_dm": int(profile.family_dm) if profile and profile.family_dm is not None else None,
                "family_hp": int(profile.family_hp) if profile and profile.family_hp is not None else None,
                "family_hl": int(profile.family_hl) if profile and profile.family_hl is not None else None,
                "chronic_diseases": list(profile.chronic_diseases) if profile else [],
                "medications": list(profile.medications) if profile else [],
            }
            if profile is not None
            else {}
        ),
        "recent_records": recent_records,
        "disease_risks": risks,
    }
    return snapshot


async def fetch_health_data(state: ChatState) -> dict[str, Any]:
    """Fetches the user's health data — fills has_health_data, one axis of the branch matrix.

    needs_health_data (whether the question requires it) is preserved exactly as classify produced it.
    The frontend only needs to show a CTA when (needs && !has).
    missing_fields/action_hint are only active when data is absent (cleared for personalized answers).
    """
    user_id = state.get("user_id")
    if not user_id:
        return {"health_data": None, "has_health_data": False}
    try:
        snapshot = await _fetch_user_health_snapshot(user_id)
    except Exception as e:  # noqa: BLE001
        _logger.warning("fetch_health_data 실패, 미입력으로 처리: %s", _safe_err_repr(e))
        return {"health_data": None, "has_health_data": False, "error": _safe_err_repr(e)}

    if snapshot is not None:
        # Data present → personalized-answer path. needs_health_data stays exactly as classified.
        # missing_fields/action_hint are cleared (no CTA shown).
        return {
            "health_data": snapshot,
            "has_health_data": True,
            "missing_fields": [],
            "action_hint": None,
        }
    # Data absent — combined with needs_health_data, this leads to final_missing_info.
    return {"health_data": None, "has_health_data": False}


def decide_after_fetch_health(
    state: ChatState,
) -> Literal["retrieve", "final_missing_info", "final_health_summary"]:
    if not state.get("has_health_data"):
        return "final_missing_info"
    if state.get("is_health_summary"):
        return "final_health_summary"
    return "retrieve"


async def final_missing_info(state: ChatState) -> dict[str, Any]:
    return {
        "final_answer": MISSING_INFO_MESSAGE,
        "sources": [],
        "is_fallback": False,
        "disclaimer": MEDICAL_DISCLAIMER,
        "confidence": 0.0,
        "model_version": "chatragraph-v1",
    }


# ─────────────────────────────────────────────
# Node: final_health_summary
# ─────────────────────────────────────────────
_RISK_LEVEL_KO: dict[str, str] = {
    "very_low": "매우 낮음",
    "low": "낮음",
    "moderate": "보통",
    "high": "높음",
    "very_high": "매우 높음",
}
_DISEASE_KO: dict[str, str] = {
    "diabetes": "당뇨",
    "hypertension": "고혈압",
    "dyslipidemia": "이상지질혈증",
}
_RECORD_TYPE_KO: dict[str, str] = {
    "blood_pressure": "혈압",
    "blood_sugar": "혈당",
    "weight": "체중",
    "waist": "허리둘레",
    "height": "키",
    "cholesterol": "콜레스테롤",
    "triglyceride": "중성지방",
    "hdl": "HDL 콜레스테롤",
    "ldl": "LDL 콜레스테롤",
}


def _fmt_records(records: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    for rt, data in records.items():
        pv = data.get("primary_value")
        if pv is None:
            continue
        label = _RECORD_TYPE_KO.get(rt, rt)
        sv = data.get("secondary_value")
        unit = data.get("unit", "")
        measured = (data.get("measured_at") or "")[:10]
        if rt == "blood_pressure" and sv is not None:
            lines.append(f"- {label}: {pv}/{sv} {unit} ({measured})")
        else:
            lines.append(f"- {label}: {pv} {unit} ({measured})")
    return ["**최근 측정값**", *lines] if lines else []


def _fmt_profile(profile: dict[str, Any]) -> list[str]:
    parts: list[str] = []
    if profile.get("height_cm") is not None:
        parts.append(f"키 {profile['height_cm']} cm")
    if profile.get("weight_kg") is not None:
        parts.append(f"체중 {profile['weight_kg']} kg")
    if profile.get("waist_cm") is not None:
        parts.append(f"허리 {profile['waist_cm']} cm")
    return [f"\n**신체 정보**: {', '.join(parts)}"] if parts else []


def _fmt_risks(risks: dict[str, Any]) -> list[str]:
    lines: list[str] = ["\n**질환 위험도**"]
    for disease, data in risks.items():
        label = _DISEASE_KO.get(disease, disease)
        level_ko = _RISK_LEVEL_KO.get(str(data.get("risk_level", "")), str(data.get("risk_level", "")))
        score = data.get("risk_score")
        score_str = f"{score:.0f}점" if score is not None else "측정 없음"
        lines.append(f"- {label}: {level_ko} ({score_str})")
    return lines


def _format_health_summary(health_data: dict[str, Any]) -> str:
    profile: dict[str, Any] = health_data.get("profile") or {}
    records: dict[str, Any] = health_data.get("recent_records") or {}
    risks: dict[str, Any] = health_data.get("disease_risks") or {}

    lines: list[str] = ["## 건강 현황 요약\n"]
    if records:
        lines.extend(_fmt_records(records))
    profile_lines = _fmt_profile(profile)
    lines.extend(profile_lines)
    if risks:
        lines.extend(_fmt_risks(risks))
    if not records and not profile_lines and not risks:
        lines.append("입력된 건강 데이터가 없습니다.")
    return "\n".join(lines)


async def final_health_summary(state: ChatState) -> dict[str, Any]:
    """Formats the DB health data directly and returns it. No RAG/LLM calls involved."""
    health_data = state.get("health_data") or {}
    summary = _format_health_summary(health_data)
    return {
        "final_answer": summary,
        "sources": [],
        "is_fallback": False,
        "disclaimer": MEDICAL_DISCLAIMER,
        "confidence": 1.0,
        "model_version": "chatragraph-v1",
    }


# ─────────────────────────────────────────────
# Node: retrieve
# ─────────────────────────────────────────────
def _intent_to_source_type(intent: IntentLiteral) -> SourceType:
    if intent == "medical_inquiry":
        return "medical"
    if intent == "service_guide":
        return "service"
    return "all"


# ── Query decomposition: splitting drug+food combination questions ──────────────────────────
# Detects the "taking drug X, can I eat food Y?" pattern
# Pattern for drug+food or disease+food combination questions
_DRUG_FOOD_PATTERN = re.compile(
    r"(복용|투약|먹고\s*있|사용\s*중|처방).{0,20}(먹어도|섭취|마셔도|먹을\s*수|괜찮|안전)"
    r"|(당뇨|고혈압|이상지질혈증|당뇨병).{0,10}(환자|있는데|있는\s*사람).{0,20}(먹어도|섭취|마셔도|먹을\s*수|괜찮|안전)",
    re.DOTALL,
)

# Multi-hop composite question pattern — questions combining two or more topics
_MULTI_HOP_PATTERN = re.compile(
    r"(노인|고령|70대|80대).{0,30}(당뇨|혈당|고혈압|혈압|콜레스테롤)"
    r"|(당뇨|고혈압|이상지질혈증).{0,20}(합병증|신장|망막|신경|알부민뇨)"
    r"|(SGLT|메트포르민|인슐린|스타틴).{0,30}(신장|간|심장|안전)"
    r"|(혈압|혈당|콜레스테롤).{0,20}목표.{0,20}(약|치료|선택)",
    re.DOTALL,
)

_DECOMPOSE_PROMPT = """다음 질문을 RAG 검색에 최적화된 2개의 독립적인 검색 쿼리로 분해하세요.
JSON 배열로만 응답하세요. 다른 텍스트 절대 포함 금지.

질문: {question}
유형: {query_type}

규칙 (유형별):
[drug_food] 약물+식품 또는 질환+식품 조합:
- 쿼리 1: 약물 카테고리 주의사항 또는 질환 관리 원칙
- 쿼리 2: 질환별 식이 권고 또는 영양소 관련 원칙

[multi_hop] 복합/심층 질문:
- 쿼리 1: 첫 번째 핵심 주제 (질환·상황·대상)
- 쿼리 2: 두 번째 핵심 주제 (치료·목표·합병증)

각 쿼리는 20자 이내 핵심 키워드로.

예시:
"인슐린 복용 중 바나나 먹어도 되나요?" [drug_food]
→ ["인슐린 혈당 식이 주의사항", "당뇨 과일 혈당 식이요법"]

"노인 당뇨 환자 혈당 목표는 어떻게 다른가요?" [multi_hop]
→ ["노인 당뇨 혈당조절 목표", "고령 당뇨 저혈당 위험"]

"알부민뇨 발견 시 혈압 목표와 약제 선택" [multi_hop]
→ ["당뇨 신장질환 혈압 목표", "만성콩팥병 항고혈압제 선택"]"""


async def _decompose_query(question: str, query_type: str = "drug_food") -> list[str]:
    """Splits a question into 2 search queries. Returns a single-item list of the original question on failure."""
    try:
        response = await _get_client().chat.completions.create(
            model=config.OPENAI_CHAT_MODEL,
            messages=[{"role": "user", "content": _DECOMPOSE_PROMPT.format(question=question, query_type=query_type)}],
            temperature=0,
            max_tokens=100,
        )
        text = (response.choices[0].message.content or "").strip()
        # Extract just the JSON array even if the LLM wraps it in a code fence or surrounding text
        text = re.sub(r"```json|```", "", text).strip()
        match = re.search(r"\[.*?\]", text, re.DOTALL)
        text = match.group(0) if match else text
        queries = json.loads(text)
        if isinstance(queries, list) and len(queries) >= 2:
            _logger.info("query decomposition[%s] 성공: %s → %s", query_type, question[:30], queries)
            return queries[:2]
    except Exception as e:  # noqa: BLE001
        _logger.warning("query decomposition 실패, 원본 쿼리 사용: %s", _safe_err_repr(e))
    return [question]


async def retrieve_node(state: ChatState) -> dict[str, Any]:
    intent: IntentLiteral = state.get("intent", "general")  # type: ignore[assignment]
    source_type = _intent_to_source_type(intent)
    # Multi-disease routing. Narrows ChatState's diseases: list[DiseaseLiteral] to list[str] to match
    # retrieve's `disease: str | list[str] | None` signature.
    diseases: list[str] = [str(d) for d in (state.get("diseases") or [])]
    # Composite questions with 2+ detected diseases drop the disease filter and search all guidelines.
    # Prevents a single-disease filter from blocking other sources (e.g. KDA2025 vs. KSH2026).
    if len(diseases) >= 2:
        diseases = []
    query = state.get("retrieval_query") or state["original_question"]
    needs_challenge = bool(state.get("needs_challenge_catalog"))

    # If it's medical but a challenge recommendation is needed, expand source_type to "all" so both
    # clinical guidelines and the CHALLENGE_CATALOG get searched. Prevents the LLM from hallucinating
    # a challenge that doesn't exist in our service when only a single source is retrieved.
    if source_type == "medical" and needs_challenge:
        source_type = "all"

    # The medical domain uses a broader top_k to cover all 4 facets at once (goals, lifestyle, medication, follow-up).
    top_k = RETRIEVE_TOP_K_MEDICAL if intent == "medical_inquiry" else RETRIEVE_TOP_K

    # ── Query decomposition: split then merge queries when a drug+food / composite question is detected ──
    original = state["original_question"]
    is_drug_food = bool(_DRUG_FOOD_PATTERN.search(original))
    is_multi_hop = bool(_MULTI_HOP_PATTERN.search(original)) and not is_drug_food

    is_pediatric = bool(state.get("is_pediatric"))

    try:
        if is_drug_food or is_multi_hop:
            query_type = "drug_food" if is_drug_food else "multi_hop"
            sub_queries = await _decompose_query(original, query_type)
            all_chunks: list[Any] = []
            seen_ids: set[str] = set()
            for sub_query in sub_queries:
                result = await retrieve(
                    query=sub_query,
                    top_k=top_k // 2,
                    source_type=source_type,
                    disease=diseases if diseases else None,
                    topics=state.get("topics") or None,
                    include_pediatric=is_pediatric,
                )
                for chunk in result.chunks:
                    chunk_id = chunk.metadata.get("section_id") or str(chunk.document_id)
                    if chunk_id not in seen_ids:
                        seen_ids.add(chunk_id)
                        all_chunks.append(chunk)
            return {"retrieved_docs": all_chunks, "retrieval_query": query}
        else:
            result = await retrieve(
                query=query,
                source_type=source_type,
                disease=diseases if diseases else None,
                topics=state.get("topics") or None,
                include_pediatric=is_pediatric,
            )
            # After RRF, dedupe chunks sharing the same section_id: keep only the first (highest-scoring) chunk
            seen_ids = set()
            deduped_chunks: list[Any] = []
            for chunk in result.chunks:
                chunk_id = chunk.metadata.get("section_id") or str(chunk.document_id)
                if chunk_id not in seen_ids:
                    seen_ids.add(chunk_id)
                    deduped_chunks.append(chunk)
            _logger.info(
                "retrieve top docs: %s",
                [(c.metadata.get("section_id", "?"), len(c.chunk_text or "")) for c in deduped_chunks[:5]],
            )
            return {"retrieved_docs": deduped_chunks, "retrieval_query": query}

    except Exception as e:  # noqa: BLE001
        _logger.warning("retrieve 실패, 빈 결과로 진행: %s", _safe_err_repr(e))
        return {"retrieved_docs": [], "retrieval_query": query, "error": _safe_err_repr(e)}


# ─────────────────────────────────────────────
# Node: generate (injects health_data context)
# ─────────────────────────────────────────────
def _load_prompt(filename: str) -> str:
    """Loads prompt text from app/graphs/prompts/.

    Prompt edits only need to touch prompts/*.txt, not this file.
    This also lets prompt-change history be tracked separately from code in git.
    """
    prompt_path = Path(__file__).parent / "prompts" / filename
    if not prompt_path.exists():
        raise FileNotFoundError(
            f"프롬프트 파일을 찾을 수 없습니다: {prompt_path}\napp/graphs/prompts/{filename} 파일이 있는지 확인하세요."
        )
    return prompt_path.read_text(encoding="utf-8").strip()


_MEDICAL_SYSTEM = _load_prompt("medical_system.txt")
_SERVICE_SYSTEM = _load_prompt("service_system.txt")


# _format_context is imported from _shared.medical_evaluator (see the import block above).


def _format_profile_block(profile: dict[str, Any]) -> list[str]:  # noqa: C901 — flat flow of field concatenation
    """Serializes the UserHealthInfo static profile."""
    lines: list[str] = []
    h = profile.get("height_cm")
    w = profile.get("weight_kg")
    if h and w:
        bmi = float(w) / ((float(h) / 100) ** 2)
        lines.append(f"- 키 {h}cm, 몸무게 {w}kg, BMI {bmi:.1f}")
    elif h:
        lines.append(f"- 키 {h}cm")
    elif w:
        lines.append(f"- 몸무게 {w}kg")
    if profile.get("waist_cm"):
        lines.append(f"- 허리둘레 {profile['waist_cm']}cm")
    if profile.get("current_smoker") == 1:
        lines.append("- 흡연자")
    alcohol_freq = profile.get("alcohol_freq_y")
    # BD1_11: 1=almost every day … 7=never, -1=unknown → converted to human-readable phrasing (never expose the raw code)
    if alcohol_freq is not None and alcohol_freq not in (7, -1):
        if 1 <= alcohol_freq <= 3:
            lines.append("- 음주: 잦음(주 1회 이상)")
        else:
            lines.append("- 음주: 가끔")
    fam: list[str] = []
    if profile.get("family_dm") == 1:
        fam.append("당뇨")
    if profile.get("family_hp") == 1:
        fam.append("고혈압")
    if profile.get("family_hl") == 1:
        fam.append("고지혈증")
    if fam:
        lines.append(f"- 가족력: {', '.join(fam)}")
    diseases = profile.get("chronic_diseases") or []
    if diseases:
        lines.append(f"- 진단받은 만성질환: {', '.join(str(d) for d in diseases)}")
    medications = profile.get("medications") or []
    if medications:
        lines.append(f"- 복용 약물: {', '.join(str(m) for m in medications)}")
    return lines


def _format_records_block(records: dict[str, dict[str, Any]]) -> list[str]:
    """Serializes the latest measurement per HealthRecord type."""
    lines: list[str] = []
    for rt, rec in records.items():
        v = rec["primary_value"]
        v2 = rec.get("secondary_value")
        unit = rec["unit"]
        sub = rec.get("sub_type")
        ts = rec["measured_at"][:10]
        val = f"{v}/{v2}" if v2 is not None else f"{v}"
        sub_str = f" ({sub})" if sub else ""
        lines.append(f"- 최근 {rt}{sub_str}: {val} {unit} ({ts})")
    return lines


def _format_risks_block(risks: dict[str, dict[str, Any]]) -> list[str]:
    """Serializes the latest DiseaseRisk per disease."""
    return [
        f"- 최근 {dt} 위험도: {r['risk_level']} (점수 {r['risk_score']:.1f}, {r['calculated_at'][:10]})"
        for dt, r in risks.items()
    ]


def _format_health_snapshot(snap: dict[str, Any] | None) -> str:
    """Serializes ChatState.health_data into a text block for the LLM context.

    Exposes only raw numbers and the static profile — no diagnostic or assertive phrasing. The
    "tendency" framing that contrasts against clinical guidelines is enforced by the system prompt.
    Organized into per-field helper functions (_format_*_block) (L-1).
    """
    if not snap:
        return ""

    lines: list[str] = ["[사용자 건강 정보 — 진단 아님, 참고용]"]
    lines.extend(_format_profile_block(snap.get("profile") or {}))
    lines.extend(_format_records_block(snap.get("recent_records") or {}))
    lines.extend(_format_risks_block(snap.get("disease_risks") or {}))
    return "\n".join(lines) + "\n\n"


async def generate_node(state: ChatState) -> dict[str, Any]:
    intent: IntentLiteral = state.get("intent", "general")  # type: ignore[assignment]
    docs = state.get("retrieved_docs", [])
    # H-5: calling the LLM with empty context risks hallucination plus wasted token cost. evaluator R1
    # (retrieval_problem) handles routing in the next node, so just return an empty draft.
    # Exception: service_guide sometimes answers purely from system-prompt rules with no context, e.g. personal-info questions.
    if not docs and intent != "service_guide":
        _logger.info("generate skip — retrieved_docs 비어있음 (evaluator R1 위임)")
        return {"draft_answer": ""}
    system = _SERVICE_SYSTEM if intent == "service_guide" else _MEDICAL_SYSTEM
    context = _format_context(docs)
    _logger.info(
        "generate context len=%d docs=%d first_section=%s",
        len(context),
        len(docs),
        docs[0].metadata.get("section_id", "?") if docs else "none",
    )
    health_block = _format_health_snapshot(state.get("health_data"))

    feedback = state.get("eval_feedback", "")
    feedback_hint = f"\n\n[Evaluator 피드백] 이전 답변에서 보완할 점: {feedback}" if feedback else ""

    no_context_hint = "컨텍스트에 답이 없으면 솔직히 모른다고 말하세요."
    if intent == "medical_inquiry":
        no_context_hint += " 의료 전문가와 상담을 권하세요."
    user_prompt = (
        f"질문: {state['original_question']}\n\n"
        f"{health_block}"
        f"컨텍스트:\n{context}\n\n"
        f"위 정보(사용자 건강 정보가 있다면 그것 포함)를 사용해 한국어로 답변하세요. "
        f"{no_context_hint}"
        f"{feedback_hint}"
    )

    try:
        client = _get_client()
        resp = await client.chat.completions.create(
            model=config.OPENAI_CHAT_MODEL,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
        )
        draft = (resp.choices[0].message.content or "").strip()
    except Exception as e:  # noqa: BLE001
        _logger.warning("generate 실패: %s", _safe_err_repr(e))
        return {"draft_answer": "", "error": _safe_err_repr(e)}

    _logger.debug("generate draft (rev=%d): %s", int(state.get("eval_revision_count", 0)), draft[:300])
    return {"draft_answer": draft}


# ─────────────────────────────────────────────
# Node: evaluate (2-stage) — the layered medical-guard structure has been extracted into _shared.medical_evaluator.
# This node is only responsible for the ChatState → EvalInput conversion and the result → ChatState update.
# ─────────────────────────────────────────────
async def evaluate_node(state: ChatState) -> dict[str, Any]:
    intent: IntentLiteral = state.get("intent", "general")  # type: ignore[assignment]
    inp = EvalInput(
        question=state["original_question"],
        draft=state.get("draft_answer", ""),
        docs=state.get("retrieved_docs", []),
        intent=intent,
        has_health_data=bool(state.get("has_health_data", False)),
        health_data=state.get("health_data"),
        revision_count=int(state.get("eval_revision_count", 0)),
    )
    out = await run_evaluator(inp)
    if out.eval_result != "pass":
        _logger.info(
            "evaluate fail — stage=%s result=%s rev=%d",
            out.eval_stage,
            out.eval_result,
            out.eval_revision_count,
        )
        _logger.debug("evaluate fail — feedback=%s", out.eval_feedback)
    return {
        "eval_result": out.eval_result,
        "eval_stage": out.eval_stage,
        "eval_revision_count": out.eval_revision_count,
        "eval_feedback": out.eval_feedback,
    }


def decide_after_evaluate(
    state: ChatState,
) -> Literal["final_ok", "generate", "rewrite_query", "final_fallback"]:
    eval_result: EvalResultLiteral = state.get("eval_result", "pass")  # type: ignore[assignment]
    revision_count = int(state.get("eval_revision_count", 0))

    # Case 1: pass
    if eval_result == "pass":
        return "final_ok"
    # Case 4: revision-count cap reached → fallback
    if revision_count >= MAX_REVISIONS:
        return "final_fallback"
    # Case 2: only the generated answer is problematic → regenerate with the same context
    if eval_result == "generation_problem":
        return "generate"
    # Case 3: retrieval was wrong → rewrite the query and re-retrieve
    return "rewrite_query"


# ─────────────────────────────────────────────
# Node: rewrite_query
# ─────────────────────────────────────────────
_REWRITE_PROMPT = """당신은 한국어 의료/서비스 RAG 검색 쿼리 재작성기입니다.

원 사용자 질문과 이전 검색 결과 평가 피드백을 보고, **새 검색 쿼리** 를 한 줄로만 출력하세요.
- 핵심 의학/서비스 키워드 우선, 동의어·약어 포함 가능
- 불필요한 조사/구어체 제거
- 따옴표·접두어("질의:", "Q:" 등) 없이 쿼리 본문만 출력

원 질문: {question}
이전 평가 피드백: {feedback}
새 검색 쿼리:
"""


async def rewrite_query_node(state: ChatState) -> dict[str, Any]:
    try:
        client = _get_client()
        resp = await client.chat.completions.create(
            model=config.OPENAI_CHAT_MODEL,
            messages=[
                {"role": "system", "content": "검색 쿼리 한 줄만 출력. 다른 텍스트 금지."},
                {
                    "role": "user",
                    "content": _REWRITE_PROMPT.format(
                        question=state["original_question"],
                        feedback=state.get("eval_feedback", ""),
                    ),
                },
            ],
            temperature=0.0,
        )
        new_query = (resp.choices[0].message.content or "").strip().split("\n")[0]
    except Exception as e:  # noqa: BLE001
        _logger.warning("rewrite_query 실패, 원문 재사용: %s", _safe_err_repr(e))
        new_query = state["original_question"]

    if not new_query:
        new_query = state["original_question"]

    return {"retrieval_query": new_query}


# ─────────────────────────────────────────────
# Nodes: final_ok / final_fallback
# ─────────────────────────────────────────────
def _disclaimer_for(intent: IntentLiteral) -> str:
    if intent == "service_guide":
        return SERVICE_DISCLAIMER
    if intent == "medical_inquiry":
        return MEDICAL_DISCLAIMER
    return GENERAL_DISCLAIMER


def _confidence_for(docs: list[RetrievedChunk], revision_count: int) -> float:
    """Rough confidence score derived from retrieval strength and the number of retries.

    Uses the average dense_similarity of the top-3 chunks (treated as 0 on a dense miss) as the base.
    Looking only at rank 1 would produce a flat 0.4 for sparse-only hits; averaging the top 3 mitigates that (L-3).
    """
    if not docs:
        return 0.2
    sims = [(d.dense_similarity or 0.0) for d in docs[:3]]
    avg = sum(sims) / len(sims) if sims else 0.0
    base = min(0.95, max(0.4, float(avg)))
    return max(0.0, base - 0.1 * revision_count)


async def final_ok(state: ChatState) -> dict[str, Any]:
    intent: IntentLiteral = state.get("intent", "general")  # type: ignore[assignment]
    docs = state.get("retrieved_docs", [])
    revision_count = int(state.get("eval_revision_count", 0))
    return {
        "final_answer": state.get("draft_answer", ""),
        "sources": docs,
        "is_fallback": False,
        "disclaimer": _disclaimer_for(intent),
        "confidence": _confidence_for(docs, revision_count),
        "model_version": "chatragraph-v1",
    }


async def final_fallback(state: ChatState) -> dict[str, Any]:
    intent: IntentLiteral = state.get("intent", "general")  # type: ignore[assignment]
    message = FALLBACK_SERVICE if intent == "service_guide" else FALLBACK_MEDICAL
    return {
        "final_answer": message,
        "sources": [],
        "is_fallback": True,
        "disclaimer": _disclaimer_for(intent),
        "confidence": 0.0,
        "model_version": "chatragraph-v1",
    }


# ─────────────────────────────────────────────
# Graph compilation (once per process)
# ─────────────────────────────────────────────
def _build_graph() -> Any:
    g: StateGraph[ChatState] = StateGraph(ChatState)
    # Wraps each node with _timed_node so per-node elapsed time is visible in INFO logs (for debugging/tuning).
    g.add_node("classify_intent", _timed_node(classify_intent))
    g.add_node("final_greeting", _timed_node(final_greeting))
    g.add_node("fetch_health_data", _timed_node(fetch_health_data))
    g.add_node("final_missing_info", _timed_node(final_missing_info))
    g.add_node("final_health_summary", _timed_node(final_health_summary))
    g.add_node("retrieve", _timed_node(retrieve_node))
    g.add_node("generate", _timed_node(generate_node))
    g.add_node("evaluate", _timed_node(evaluate_node))
    g.add_node("rewrite_query", _timed_node(rewrite_query_node))
    g.add_node("final_ok", _timed_node(final_ok))
    g.add_node("final_fallback", _timed_node(final_fallback))

    g.add_edge(START, "classify_intent")
    g.add_conditional_edges(
        "classify_intent",
        decide_after_classify,
        {
            "final_greeting": "final_greeting",
            "fetch_health_data": "fetch_health_data",
            "retrieve": "retrieve",
        },
    )
    g.add_edge("final_greeting", END)
    g.add_conditional_edges(
        "fetch_health_data",
        decide_after_fetch_health,
        {
            "retrieve": "retrieve",
            "final_missing_info": "final_missing_info",
            "final_health_summary": "final_health_summary",
        },
    )
    g.add_edge("final_health_summary", END)
    g.add_edge("retrieve", "generate")
    g.add_edge("generate", "evaluate")
    g.add_conditional_edges(
        "evaluate",
        decide_after_evaluate,
        {
            "final_ok": "final_ok",
            "generate": "generate",
            "rewrite_query": "rewrite_query",
            "final_fallback": "final_fallback",
        },
    )
    g.add_edge("rewrite_query", "retrieve")
    g.add_edge("final_missing_info", END)
    g.add_edge("final_ok", END)
    g.add_edge("final_fallback", END)

    return g.compile()


# Built eagerly at module-import time — prevents cold start on the first request.
# The graph is initialized when the server boots, so even the first question gets a fast response.
_compiled_graph: Any = _build_graph()


def ChatRAGGraph() -> Any:  # noqa: N802 — preserves the naming used in the API contract doc
    """The compiled graph (eager singleton)."""
    return _compiled_graph


# ─────────────────────────────────────────────
# Shared helpers for the public entry points (used by both run_chat_rag / run_chat_rag_stream)
# ─────────────────────────────────────────────
def _build_initial_state(question: str, user_id: Any, thread_id: str) -> ChatState:
    """Builds the graph's initial state — shared by the sync and streaming entry points."""
    return {
        "user_id": user_id,
        "thread_id": thread_id,
        "original_question": question,
        "eval_revision_count": 0,
    }


def _state_to_result(final_state: ChatState) -> ChatRAGResult:
    """Maps the accumulated final ChatState → ChatRAGResult (same mapping rules as run_chat_rag)."""
    intent: IntentLiteral = final_state.get("intent", "general")  # type: ignore[assignment]
    return ChatRAGResult(
        answer=final_state.get("final_answer", FALLBACK_MESSAGE),
        sources=final_state.get("sources", []),
        intent=intent,
        needs_health_data=bool(final_state.get("needs_health_data", False)),
        has_health_data=bool(final_state.get("has_health_data", False)),
        missing_fields=list(final_state.get("missing_fields", [])),
        action_hint=final_state.get("action_hint"),
        is_fallback=bool(final_state.get("is_fallback", False)),
        eval_revision_count=int(final_state.get("eval_revision_count", 0)),
        disclaimer=final_state.get("disclaimer", _disclaimer_for(intent)),
        confidence=float(final_state.get("confidence", 0.0)),
        model_version=final_state.get("model_version", "chatragraph-v1"),
    )


# Graph node name → progress-stage text shown to the user (the backend owns this mapping as canonical).
# Terminal nodes (final_*) are deliberately excluded from the mapping — streaming transitions to token/done instead.
# Nodes not in the mapping emit no stage event (skipped).
STAGE_LABELS: dict[str, str] = {
    "classify_intent": "질문을 분석하고 있어요...",
    "fetch_health_data": "건강 정보를 확인하고 있어요...",
    "retrieve": "관련 자료를 검색하고 있어요...",
    "generate": "답변을 작성하고 있어요...",
    "rewrite_query": "검색어를 다시 다듬고 있어요...",
    "evaluate": "정확한 답변을 제공해 드리기 위해 검토중이에요. 조금만 기다려 주세요!",
}


# ─────────────────────────────────────────────
# Public entry point — called by ChatbotRAG.answer()
# ─────────────────────────────────────────────
async def run_chat_rag(
    question: str,
    user_id: Any,
    thread_id: str,
) -> ChatRAGResult:
    """Runs ChatRAGGraph once → ChatRAGResult."""
    if not question.strip():
        return ChatRAGResult(
            answer=FALLBACK_MESSAGE,
            is_fallback=True,
            disclaimer=MEDICAL_DISCLAIMER,
        )

    graph = ChatRAGGraph()
    initial = _build_initial_state(question, user_id, thread_id)

    try:
        final_state: ChatState = await graph.ainvoke(initial)
    except Exception as e:  # noqa: BLE001 — graph-level exceptions fall back safely
        _logger.error("ChatRAGGraph 실행 실패: %s", _safe_err_repr(e))
        return ChatRAGResult(
            answer=FALLBACK_MESSAGE,
            is_fallback=True,
            disclaimer=MEDICAL_DISCLAIMER,
        )

    return _state_to_result(final_state)


# ─────────────────────────────────────────────
# Streaming entry point — consumed by ChatbotConversationService.handle_message_stream()
# ─────────────────────────────────────────────
# Shape of the yielded events:
#   ("stage", <node_name: str>)  — fired on graph-node entry (means "in progress"). The router/service
#                                  maps this to a Korean label via STAGE_LABELS.
#   ("result", ChatRAGResult)    — exactly once, last. The final result after the graph completes (or falls back).
async def run_chat_rag_stream(
    question: str,
    user_id: Any,
    thread_id: str,
) -> AsyncIterator[tuple[str, Any]]:
    """Runs ChatRAGGraph in streaming mode, yielding stage events and finally the final result.

    Streaming approach: emits ("stage", node) whenever an `on_chain_start` event from
    `astream_events(version="v2")` has a node name in our node set. on_chain_start fires on node
    **entry**, which matches the "currently doing X" progress semantics exactly (more natural than
    stream_mode="updates", which reflects node-completion deltas). The final ChatRAGResult is built,
    using the same mapping as run_chat_rag, from the on_chain_end output (accumulated state) of the
    root graph run (identified by parent_ids == []).

    On an empty question or a graph exception, yields the same fallback result as run_chat_rag via
    ("result", ...) (with no stage event). Callers always receive exactly one ("result", ...) at the end.
    """
    if not question.strip():
        yield (
            "result",
            ChatRAGResult(answer=FALLBACK_MESSAGE, is_fallback=True, disclaimer=MEDICAL_DISCLAIMER),
        )
        return

    graph = ChatRAGGraph()
    initial = _build_initial_state(question, user_id, thread_id)

    root_run_id: Any = None
    final_state: ChatState | None = None

    try:
        async for ev in graph.astream_events(initial, version="v2"):
            event_type = ev["event"]
            # Identifies the root graph run — the top-level on_chain_start has an empty parent_ids list.
            if event_type == "on_chain_start" and ev.get("parent_ids") == []:
                root_run_id = ev["run_id"]
                continue
            # Node entry → emit a stage event (only for nodes in STAGE_LABELS; terminal nodes are skipped).
            if event_type == "on_chain_start" and ev["name"] in STAGE_LABELS:
                yield ("stage", ev["name"])
                continue
            # Root graph finished → capture the accumulated final state.
            if event_type == "on_chain_end" and ev["run_id"] == root_run_id:
                output = ev["data"].get("output")
                if isinstance(output, dict):
                    final_state = output  # type: ignore[assignment]
    except Exception as e:  # noqa: BLE001 — graph-level exceptions fall back safely
        _logger.error("ChatRAGGraph 스트리밍 실행 실패: %s", _safe_err_repr(e))
        yield (
            "result",
            ChatRAGResult(answer=FALLBACK_MESSAGE, is_fallback=True, disclaimer=MEDICAL_DISCLAIMER),
        )
        return

    if final_state is None:
        # Abnormal case where on_chain_end was never captured — fall back.
        _logger.error("ChatRAGGraph 스트리밍: 최종 state 미확보, fallback")
        yield (
            "result",
            ChatRAGResult(answer=FALLBACK_MESSAGE, is_fallback=True, disclaimer=MEDICAL_DISCLAIMER),
        )
        return

    yield ("result", _state_to_result(final_state))
