import re
from typing import TypedDict, Annotated, List, Optional, Literal
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, END, START
from langchain_core.messages import BaseMessage, AIMessage
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from prompts import (
    EXTRACTION_SYSTEM,
    CONFIRMATION_SYSTEM,
    MISSING_QUESTIONS_FIELD_DESC,
    OFF_TOPIC_NOTE_FIELD_DESC,
    EVIDENCE_VAGUE_FIELD_DESC,
    PREV_ATTEMPTS_VAGUE_FIELD_DESC,
    CASE_FACTS_MISSING_DATE_FIELD_DESC,
    REQUIRED_DRAFT_HEADERS,
    build_body_prompt,
    build_edit_prompt,
)

DRAFT_START = "===DRAFT_START==="
DRAFT_END = "===DRAFT_END==="
SMALL_CLAIMS_CEILING = 39900
MAX_LLM_QUESTIONS_PER_TURN = 2
REQUIRED_FIELDS = [
    "plaintiff_name",
    "plaintiff_details",
    "defendant_details",
    "case_facts",
    "claim_amount",
    "previous_attempts",
]
OPTIONAL_FIELDS = ["evidence", "court_city", "prior_claims_status"]
FIELD_LABELS = {
    "plaintiff_name": "שם התובע (לחתימה)",
    "plaintiff_details": "פרטי התובע",
    "defendant_details": "פרטי הנתבע",
    "case_facts": "עובדות המקרה",
    "claim_amount": "סכום התביעה",
    "previous_attempts": "ניסיונות יישוב מחלוקת קודמים",
    "evidence": "ראיות ומסמכים קיימים",
    "court_city": "עיר הגשה",
    "prior_claims_status": "תביעות קטנות קודמות בשנה האחרונה",
}
SUMMARY_FIELDS = [f for f in REQUIRED_FIELDS if f != "plaintiff_name"]
MAX_QUALITY_FOLLOWUPS = 2
MAX_PREV_ATTEMPTS_FOLLOWUPS = 2
MAX_DATE_FOLLOWUPS = 2
MAX_REQUIRED_FIELD_FOLLOWUPS = 3
GENERIC_FALLBACK_FIELDS = ["plaintiff_name", "plaintiff_details", "defendant_details", "case_facts", "claim_amount"]
MAX_TOTAL_COLLECTION_TURNS = 18
FIXED_SUMMARY_CLAUSE = (
    "אשר על כן, מתבקש בית המשפט הנכבד לחייב את הנתבע לשלם לתובע את סכום "
    "התביעה, בתוספת הפרשי הצמדה וריבית כחוק, וכן הוצאות משפט."
)
FIXED_DISCLAIMER_CLAUSE = (
    "מסמך זה הופק בסיוע כלי בינה מלאכותית לצורך ניסוח בלבד, ואינו מהווה ייעוץ "
    "משפטי מכל סוג. מומלץ להיוועץ בעורך דין ו/או לפנות ללשכה לסיוע משפטי לפני "
    "הגשת התביעה בפועל."
)
FIXED_EVIDENCE_DETAIL_Q = (
    "מעולה שיש לך ראיות. אילו מסמכים בדיוק יש בידך (כגון קבלות, חוזים, "
    "צילומי מסך, תכתובות) כדי שאוכל לציין אותם כנספחים לכתב התביעה?"
)
FIXED_PREV_ATTEMPTS_DETAIL_Q = (
    "כיצד ניסית ליצור קשר עם הנתבע בנוגע לכך, ובאיזה מועד בערך "
    "(למשל טלפון, הודעה, מייל)?"
)
FIXED_PREV_ATTEMPTS_DETAIL_Q_RETRY = (
    "תודה. ומתי בערך זה היה (איזה יום/שבוע לפני הגשת התביעה)?"
)
FIXED_DATE_Q = (
    "עוד פרט חשוב: מתי בערך קרה האירוע המקורי (למשל מועד הרכישה או תחילת "
    "ההתקשרות עם הנתבע)? גם תאריך משוער או ציון כללי (כגון 'לפני כחודש', "
    "'בתחילת הקיץ') מספיקים - אם ממש אי אפשר לזכור, אפשר לכתוב 'לא זוכר/ת'."
)
EVIDENCE_KEYWORDS = ["ראיות", "ראייה", "מסמכים", "קבלות", "נספחים", "חוזים", "צילומי מסך", "תכתוב"]
PREV_ATTEMPT_KEYWORDS = ["ניסית", "ניסיון ליישב", "ניסיונות יישוב", "פנית לנתבע", "יצירת קשר עם הנתבע"]
ID_CONTEXT_KEYWORDS = [
    "ת\"ז", "ת״ז", "תז", "ת.ז", "תעודת זהות", "מספר זהות",
    "ח.פ", "ח\"פ", "ח״פ", "חפ",
    "ע.מ", "ע\"מ", "ע״מ", "עמ",
    "עוסק מורשה", "עוסק פטור", "מספר עוסק",
    "מספר חברה", "מס' חברה", "מספר תאגיד", "מס' תאגיד",
]
ID_DIGIT_RUN_RE = re.compile(r"\d{5,12}")
ID_CONTEXT_WINDOW = 20

# Find digit runs near ID-context keywords that aren't exactly 9 digits long
def find_invalid_id_numbers(text: Optional[str]) -> List[str]:
    """מאתר רצפי ספרות הסמוכים להקשר של מספר זיהוי (ת"ז/ח.פ/ע.מ) שאינם באורך
    9 ספרות. מוחזרת רשימת המספרים הבעייתיים שנמצאו (ללא כפילויות, לפי סדר הופעה).
    """
    if not text:
        return []
    found = []
    for match in ID_DIGIT_RUN_RE.finditer(text):
        digits = match.group()
        if len(digits) == 9:
            continue
        start = max(0, match.start() - ID_CONTEXT_WINDOW)
        end = min(len(text), match.end() + ID_CONTEXT_WINDOW)
        window = text[start:end]
        if any(kw in window for kw in ID_CONTEXT_KEYWORDS) and digits not in found:
            found.append(digits)
    return found

# Build a user-facing warning message for the first invalid ID number found
def detect_invalid_id_number(text: Optional[str]) -> Optional[str]:
    invalid_numbers = find_invalid_id_numbers(text)
    if not invalid_numbers:
        return None
    digits = invalid_numbers[0]
    return (
        f"שימו לב: המספר שציינת ({digits}, {len(digits)} ספרות) אינו "
        "באורך תקין למספר תעודת זהות או ח.פ./ע.מ. - נדרשות 9 ספרות "
        "בדיוק. אנא בדוק/י ומסור/י את המספר המלא."
    )

llm = ChatOpenAI(model="gpt-4o", temperature=0, timeout=30, max_retries=1)

class ClaimState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    plaintiff_name: Optional[str]
    plaintiff_details: Optional[str]
    defendant_details: Optional[str]
    case_facts: Optional[str]
    claim_amount: Optional[str]
    previous_attempts: Optional[str]
    evidence: Optional[str]
    evidence_declined: Optional[bool]
    court_city: Optional[str]
    prior_claims_status: Optional[str]
    phase: Literal["collecting", "confirming", "drafted"]
    draft: Optional[str]
    _missing_questions: Optional[List[str]]
    _confirmed: Optional[bool]
    _evidence_asked: Optional[bool]
    _evidence_followup_count: Optional[int]
    _evidence_vague_yes: Optional[bool]
    _prev_attempts_vague_yes: Optional[bool]
    _prev_attempts_followup_count: Optional[int]
    _case_facts_missing_date: Optional[bool]
    _date_asked: Optional[bool]
    _date_followup_count: Optional[int]
    _city_asked: Optional[bool]
    _prior_claims_asked: Optional[bool]
    _followup_count: Optional[int]
    _off_topic_note: Optional[str]
    _required_field_followup_counts: Optional[dict]
    _total_collection_turns: Optional[int]

class ClaimExtraction(BaseModel):
    plaintiff_name: Optional[str] = Field(description="שם פרטי + שם משפחה בלבד של התובע, ללא ת\"ז/כתובת/טלפון. None אם לא ברור.")
    plaintiff_details: Optional[str] = Field(description="פרטי התובע - חובה לכלול גם שם וגם לפחות אחד מבין ת\"ז או כתובת מגורים מלאה (טלפון אופציונלי). אם נמסר רק שם בלי ת\"ז ובלי כתובת - השדה נחשב לא-שלם. None אם לא נמסר בשלמות.")
    defendant_details: Optional[str] = Field(description="פרטי הנתבע - חובה לכלול גם שם (שם חברה/עסק או שם פרטי מלא) וגם כתובת מלאה (רחוב+מספר+עיר). אם נמסרה רק כתובת בלי שם או רק שם בלי כתובת - השדה נחשב לא-שלם. ח.פ/ע.מ אופציונלי אם ידוע. אם יש כמה נתבעים - כלול את כולם. None אם לא נמסר כלל.")
    case_facts: Optional[str] = Field(description="עובדות המקרה בסדר כרונולוגי, כולל תאריכים אם נמסרו, בשפה עובדתית ונטולת פרשנות. None אם לא נמסר.")
    claim_amount: Optional[str] = Field(description="סכום התביעה, כפי שנמסר (מספר נקי, או ניסוח כפי שנאמר אם לא חד-משמעי/טווח). None אם לא נמסר.")
    previous_attempts: Optional[str] = Field(description="ניסיונות קודמים ליישוב המחלוקת מול הנתבע. אם המשתמש עונה רק 'כן'/'ניסיתי'/'פניתי' בלי לפרט איך/מתי/כמה פעמים - השאר None (לא מספק, אל תמציא פרטים כמו 'ללא הצלחה'). תשובת 'לא' כן נחשבת שלמה. None אם לא נמסר כלל.")
    previous_attempts_vague_yes: Optional[bool] = Field(default=None, description=PREV_ATTEMPTS_VAGUE_FIELD_DESC)
    case_facts_missing_date: Optional[bool] = Field(default=None, description=CASE_FACTS_MISSING_DATE_FIELD_DESC)
    evidence: Optional[str] = Field(description="ראיות/מסמכים קיימים שפורטו בפועל (קבלה, חוזה, תכתובות, צילומי מסך וכו'). אם המשתמש עונה רק 'כן', 'יש לי', 'ברור' בלי לפרט מהם המסמכים - השאר None (לא מספק). None גם אם לא נמסר כלל.")
    evidence_declined: Optional[bool] = Field(
        description="True אך ורק אם המשתמש ציין באופן מפורש שאין לו ראיות/מסמכים "
                     "(למשל 'אין לי', 'לא שמרתי כלום', 'אין ראיות', 'לא' כתשובה לשאלה "
                     "על ראיות). זו תשובה סופית - אין צורך לשאול שוב אם True. None/False "
                     "בכל מקרה אחר, כולל כשהמשתמש טרם נשאל או ענה תשובה כללית ('כן')."
    )
    evidence_vague_yes: Optional[bool] = Field(default=None, description=EVIDENCE_VAGUE_FIELD_DESC)
    court_city: Optional[str] = Field(description="עיר הגשה - אך ורק אם המשתמש ציין זאת במפורש כהחלטה שלו. None אחרת - אסור להסיק מכתובת.")
    prior_claims_status: Optional[Literal["under_five", "five_or_more"]] = Field(
        description="פרשנות תשובת המשתמש לשאלה הייעודית על מספר תביעות קטנות שהגיש "
                     "בשנה האחרונה. under_five / five_or_more / None (לא ברור / טרם נשאל)."
    )
    missing_questions: List[str] = Field(description=MISSING_QUESTIONS_FIELD_DESC)
    off_topic_note: Optional[str] = Field(description=OFF_TOPIC_NOTE_FIELD_DESC)

class ConfirmationCheck(BaseModel):
    confirmed: bool = Field(description="True אם המשתמש אישר שהפרטים נכונים ומלאים ורוצה להמשיך לניסוח.")
    corrections: Optional[str] = Field(description="אם המשתמש ביקש לתקן/להוסיף פרט - התוכן החופשי של הבקשה. אחרת None.")
    off_topic_note: Optional[str] = Field(description=OFF_TOPIC_NOTE_FIELD_DESC)

extraction_prompt = ChatPromptTemplate.from_messages([
    ("system", EXTRACTION_SYSTEM),
    ("placeholder", "{messages}"),
])
extractor = extraction_prompt | llm.with_structured_output(ClaimExtraction)
confirmation_prompt = ChatPromptTemplate.from_messages([
    ("system", CONFIRMATION_SYSTEM),
    ("placeholder", "{messages}"),
])
confirmation_checker = confirmation_prompt | llm.with_structured_output(ConfirmationCheck)

# Merge newly extracted (non-empty) fields from the LLM into the state updates
def merge_extraction(state: ClaimState, extracted: ClaimExtraction) -> dict:
    updates = {}
    for field in REQUIRED_FIELDS + OPTIONAL_FIELDS:
        new_val = getattr(extracted, field)
        if new_val:
            updates[field] = new_val
    if extracted.evidence_declined:
        updates["evidence_declined"] = True
    return updates

# List which required fields are still missing from the state
def missing_required(state: ClaimState) -> List[str]:
    return [f for f in REQUIRED_FIELDS if not state.get(f)]

# Check whether the evidence question has a final answer (provided or declined)
def evidence_resolved(state: ClaimState) -> bool:
    return bool(state.get("evidence")) or bool(state.get("evidence_declined"))

# Check if the claim amount text contains a number above the small-claims ceiling
def amount_over_ceiling(claim_amount: Optional[str]) -> bool:
    if not claim_amount:
        return False
    matches = re.findall(r"[\d,]+(?:\.\d+)?", claim_amount)
    if not matches:
        return False
    numbers = []
    for m in matches:
        digits = re.sub(r"[^\d]", "", m.split(".")[0])
        if digits:
            numbers.append(int(digits))
    if not numbers:
        return False
    return max(numbers) > SMALL_CLAIMS_CEILING

# Build a warning if the claim amount parses to zero or a negative number
def claim_amount_invalid(claim_amount: Optional[str]) -> Optional[str]:
    if not claim_amount:
        return None
    matches = re.findall(r"-?[\d,]+(?:\.\d+)?", claim_amount)
    if not matches:
        return None
    try:
        numbers = [float(m.replace(",", "")) for m in matches]
    except ValueError:
        return None
    if numbers and max(numbers) <= 0:
        return (
            "שימו לב: הסכום שצוין לתביעה הוא אפס או שלילי - כנראה שגיאת הקלדה. "
            "אנא ציין/י מהו הסכום הכספי החיובי שאת/ה תובע/ת."
        )
    return None

# Run automated QC checks on the finished draft and return a list of warning notes
def check_draft_quality(draft: str) -> List[str]:
    notes = []
    missing_headers = [h for h in REQUIRED_DRAFT_HEADERS if h not in draft]
    if missing_headers:
        notes.append("הסעיפים הבאים לא אותרו בטיוטה ויש לבדוק שהם קיימים: " + ", ".join(missing_headers))
    placeholders = re.findall(r"\[להשלמה:\s*([^\]]+)\]", draft)
    if placeholders:
        items = "\n  ".join(f"- {p.strip()}" for p in placeholders)
        notes.append(
            f"נמצאו {len(placeholders)} פרטים שסומנו כחסרים ויש להשלים לפני הגשה:\n  {items}"
        )
    if re.search(r"\d+(?:\.\d+)?\s*%", draft):
        notes.append(
            "אותר סימן אחוזים (%) בטיוטה - יש לוודא שלא צוין אחוז ריבית/הצמדה "
            "קונקרטי (אסור לפי מדיניות הסוכן; יש להשתמש רק ב'הפרשי הצמדה וריבית כחוק')."
        )
    if draft.count("הפרשי הצמדה וריבית כחוק") > 1:
        notes.append(
            "הביטוי 'הפרשי הצמדה וריבית כחוק' מופיע יותר מפעם אחת בטיוטה - "
            "כנראה כפילות מיותרת בין גוף העובדות לסעיף הסעד המבוקש; מומלץ להסיר "
            "את ההופעה הכפולה."
        )
    invalid_ids = find_invalid_id_numbers(draft)
    if invalid_ids:
        numbers_list = ", ".join(f"{n} ({len(n)} ספרות)" for n in invalid_ids)
        notes.append(
            f"נמצאו בטיוטה מספר/י זיהוי (ת\"ז/ח.פ./ע.מ.) שאינם באורך תקין: "
            f"{numbers_list}. מספר תעודת זהות/ח.פ./ע.מ. חייב להיות באורך 9 ספרות "
            "בדיוק - יש לבדוק ולתקן לפני ההגשה."
        )
    return notes

def val(state: ClaimState, field: str) -> str:
    v = state.get(field)
    return v if v else "[להשלמה: לא נמסר פרט זה - יש להשלים לפני הגשה]"

def prior_claims_display(status: Optional[str]) -> str:
    return {
        "under_five": "פחות מחמש תביעות",
        "five_or_more": "חמש תביעות או יותר",
    }.get(status, "לא צוין")

def build_prior_claims_clause(status: Optional[str]) -> str:
    if status == "under_five":
        return (
            "התובע מצהיר כי לא הגיש יותר מחמש תביעות קטנות בשנה האחרונה, "
            "בהתאם לתקנות שיפוט בתביעות קטנות."
        )
    if status == "five_or_more":
        return (
            "[להשלמה: התובע ציין כי ייתכן שהגיש חמש תביעות קטנות או יותר "
            "בשנה האחרונה - יש לבדוק מול בית המשפט האם ניתן להגיש תביעה נוספת, "
            "בהתאם לתקנות שיפוט בתביעות קטנות]"
        )
    return (
        "[להשלמה: יש לאשר כי לא הוגשו על ידי התובע יותר מחמש תביעות קטנות "
        "בשנה האחרונה, בהתאם לתקנות שיפוט בתביעות קטנות]"
    )

def build_jurisdiction_clause(court_city: Optional[str], claim_amount: Optional[str]) -> str:
    city_known = bool(court_city) and court_city.strip() not in ("לא ידוע", "לא צוין")
    over_ceiling = amount_over_ceiling(claim_amount)
    if not city_known and over_ceiling:
        return (
            "[להשלמה: טרם צוינה עיר הגשה, וסכום התביעה עולה על התקרה המקובלת "
            "לתביעות קטנות - יש לקבוע את בית המשפט המוסמך (סמכות מקומית) ולוודא "
            "סמכות עניינית לדון בתביעה בהליך תביעות קטנות, לפני ההגשה]"
        )
    if not city_known:
        return (
            "[להשלמה: טרם צוינה עיר ההגשה - יש לקבוע את בית המשפט שלו סמכות "
            "מקומית לדון בתביעה (למשל לפי מקום מגורי/עסק הצדדים או מקום האירוע), "
            "ולציין זאת כאן לפני ההגשה]"
        )
    if over_ceiling:
        return (
            f"[להשלמה: סכום התביעה עולה על התקרה המקובלת לתביעות קטנות "
            f"(כ-{SMALL_CLAIMS_CEILING:,} ₪) - יש לוודא סמכות עניינית לדון בתביעה "
            f"בהליך תביעות קטנות לפני ההגשה]"
        )
    return (
        f"לבית המשפט לתביעות קטנות ב{court_city} סמכות עניינית ומקומית "
        "לדון בתביעה."
    )

def prepend_off_topic_note(state: ClaimState, text: str) -> str:
    note = state.get("_off_topic_note")
    return f"{note}\n\n{text}" if note else text


def extract_node(state: ClaimState) -> dict:
    prev_missing = set(missing_required(state))
    extracted = extractor.invoke({"messages": state["messages"]})
    updates = merge_extraction(state, extracted)
    updates["_evidence_vague_yes"] = bool(extracted.evidence_vague_yes)
    updates["_prev_attempts_vague_yes"] = bool(extracted.previous_attempts_vague_yes)
    updates["_case_facts_missing_date"] = bool(extracted.case_facts_missing_date)
    raw_questions = extracted.missing_questions or []
    filtered_questions = [
        q for q in raw_questions
        if not any(k in q for k in EVIDENCE_KEYWORDS)
        and not any(k in q for k in PREV_ATTEMPT_KEYWORDS)
    ]
    updates["_missing_questions"] = filtered_questions[:MAX_LLM_QUESTIONS_PER_TURN]
    if not updates.get("previous_attempts") and not state.get("previous_attempts"):
        if (state.get("_prev_attempts_followup_count") or 0) >= MAX_PREV_ATTEMPTS_FOLLOWUPS:
            updates["previous_attempts"] = (
                "[להשלמה: התובע ציין שיצר קשר עם הנתבע בטרם ההגשה, אך הפרטים "
                "המדויקים (איך ומתי) לא נמסרו במלואם - יש להשלים לפני ההגשה]"
            )
    followup_counts = dict(state.get("_required_field_followup_counts") or {})
    tentative_state = {**state, **updates}
    still_missing = set(missing_required(tentative_state))
    for field in GENERIC_FALLBACK_FIELDS:
        if field in prev_missing and field in still_missing:
            followup_counts[field] = followup_counts.get(field, 0) + 1
            if followup_counts[field] >= MAX_REQUIRED_FIELD_FOLLOWUPS:
                updates[field] = (
                    f"[להשלמה: {FIELD_LABELS[field]} לא נמסר/ה במלואו לאחר מספר "
                    "פניות חוזרות - יש להשלים פרט זה ידנית לפני הגשת התביעה]"
                )
        elif field in followup_counts and field not in still_missing:
            followup_counts[field] = 0
    updates["_required_field_followup_counts"] = followup_counts

    total_turns = (state.get("_total_collection_turns") or 0) + 1
    updates["_total_collection_turns"] = total_turns
    if total_turns >= MAX_TOTAL_COLLECTION_TURNS:
        final_tentative = {**state, **updates}
        for field in missing_required(final_tentative):
            if not updates.get(field):
                updates[field] = (
                    f"[להשלמה: {FIELD_LABELS[field]} לא נמסר במהלך השיחה - יש "
                    "להשלים פרט זה ידנית לפני הגשת התביעה]"
                )

    last_human_text = None
    for msg in reversed(state["messages"]):
        if msg.__class__.__name__ == "HumanMessage":
            last_human_text = msg.content if isinstance(msg.content, str) else None
            break
    id_warning = detect_invalid_id_number(last_human_text)
    amount_warning = claim_amount_invalid(updates.get("claim_amount") or state.get("claim_amount"))
    off_topic = extracted.off_topic_note
    for extra_note in (id_warning, amount_warning):
        if extra_note:
            off_topic = f"{off_topic}\n\n{extra_note}" if off_topic else extra_note
    updates["_off_topic_note"] = off_topic
    return updates

def date_resolved(state: ClaimState) -> bool:
    return not state.get("_case_facts_missing_date")

def route_after_extract(state: ClaimState) -> str:
    missing = missing_required(state)
    if missing:
        return "ask_user"
    llm_followups = state.get("_missing_questions") or []
    followup_count = state.get("_followup_count") or 0
    if llm_followups and followup_count < MAX_QUALITY_FOLLOWUPS:
        return "ask_user"
    date_followup_count = state.get("_date_followup_count") or 0
    if not date_resolved(state) and date_followup_count < MAX_DATE_FOLLOWUPS:
        return "ask_date"
    evidence_followup_count = state.get("_evidence_followup_count") or 0
    if state.get("_evidence_asked") and not evidence_resolved(state) and evidence_followup_count < 2:
        return "ask_user"
    if not evidence_resolved(state) and not state.get("_evidence_asked"):
        return "ask_evidence"
    if not state.get("court_city") and not state.get("_city_asked"):
        return "ask_city"
    if not state.get("prior_claims_status") and not state.get("_prior_claims_asked"):
        return "ask_prior_claims"
    return "confirm_summary"

def ask_user_node(state: ClaimState) -> dict:
    missing = missing_required(state)
    llm_questions = state.get("_missing_questions") or []  
    updates: dict = {"phase": "collecting"}
    fixed_questions: List[str] = []
    evidence_followup_active = bool(
        state.get("_evidence_asked")
        and not evidence_resolved(state)
        and (state.get("_evidence_followup_count") or 0) < 2
    )
    if evidence_followup_active and state.get("_evidence_vague_yes"):
        fixed_questions.append(FIXED_EVIDENCE_DETAIL_Q)
    prev_attempts_followup_count = state.get("_prev_attempts_followup_count") or 0
    prev_attempts_followup_active = bool(
        "previous_attempts" in missing
        and state.get("_prev_attempts_vague_yes")
        and prev_attempts_followup_count < MAX_PREV_ATTEMPTS_FOLLOWUPS
    )
    if prev_attempts_followup_active:
        question_text = (
            FIXED_PREV_ATTEMPTS_DETAIL_Q if prev_attempts_followup_count == 0
            else FIXED_PREV_ATTEMPTS_DETAIL_Q_RETRY
        )
        fixed_questions.append(question_text)
    remaining_slots = MAX_LLM_QUESTIONS_PER_TURN - len(fixed_questions)
    combined_questions = fixed_questions + (llm_questions[:remaining_slots] if remaining_slots > 0 else [])
    if combined_questions:
        text = "כדי להמשיך, אשמח שתשלים/י:\n" + "\n".join(f"- {q}" for q in combined_questions)
    elif missing:
        labels = "\n".join(f"- {FIELD_LABELS[f]}" for f in missing)
        text = f"כדי להמשיך, חסרים לי עדיין הפרטים הבאים:\n{labels}"
    else:
        text = (
            "לא הצלחתי להבין מהתשובה הקודמת - האם יש בידך מסמכים או ראיות "
            "התומכים בתביעה (כגון קבלה, חוזה, תכתובות, צילומי מסך)? אם לא, "
            "אפשר לכתוב 'אין לי' ונמשיך."
        )
    if not missing:
        updates["_followup_count"] = (state.get("_followup_count") or 0) + 1
    if evidence_followup_active:
        updates["_evidence_followup_count"] = (state.get("_evidence_followup_count") or 0) + 1
    if prev_attempts_followup_active:
        updates["_prev_attempts_followup_count"] = prev_attempts_followup_count + 1
    updates["messages"] = [AIMessage(content=prepend_off_topic_note(state, text))]
    return updates

def ask_date_node(state: ClaimState) -> dict:
    updates = {
        "messages": [AIMessage(content=prepend_off_topic_note(state, FIXED_DATE_Q))],
        "phase": "collecting",
        "_date_asked": True,
        "_date_followup_count": (state.get("_date_followup_count") or 0) + 1,
    }
    return updates

def ask_evidence_node(state: ClaimState) -> dict:
    text = (
        "לפני שנעבור לסיכום - האם יש לך ראיות או מסמכים התומכים בתביעה? "
        "אם כן, אנא פרט/י אילו מסמכים בדיוק (למשל: קבלה, חוזה, התכתבויות במייל, "
        "צילומי מסך, הודעות SMS וכו') כדי שאוכל לציין אותם כנספחים לכתב התביעה. "
        "אם אין לך ראיות כרגע, אפשר פשוט לכתוב 'אין לי' ונמשיך."
    )
    return {
        "messages": [AIMessage(content=prepend_off_topic_note(state, text))],
        "phase": "collecting",
        "_evidence_asked": True,
    }

def ask_city_node(state: ClaimState) -> dict:
    text = (
        "עוד פרט אחד: באיזו עיר נמצא בית המשפט שבו בכוונתך להגיש את התביעה? "
        "זו בחירה שלך בלבד - בדרך כלל אפשר להגיש לפי מקום מגוריך, מקום העסק "
        "של הנתבע, או המקום שבו קרה האירוע.\n"
        f"לתזכורת - פרטי התובע שמסרת: {val(state, 'plaintiff_details')}; "
        f"פרטי הנתבע: {val(state, 'defendant_details')}.\n"
        "אם עדיין לא בטוח/ה - אפשר לכתוב 'לא ידוע' ונשאיר את זה לך להשלים בטיוטה."
    )
    return {
        "messages": [AIMessage(content=prepend_off_topic_note(state, text))],
        "phase": "collecting",
        "_city_asked": True,
    }

def ask_prior_claims_node(state: ClaimState) -> dict:
    text = (
        "שאלה אחרונה לפני הסיכום: האם הגשת יותר מחמש תביעות קטנות בשנה "
        "האחרונה? זו דרישה פרוצדורלית בתקנות תביעות קטנות. אפשר לענות "
        "'פחות מחמש' או 'חמש או יותר' - ואם לא בטוח/ה, אפשר לכתוב 'לא בטוח/ה'."
    )
    return {
        "messages": [AIMessage(content=prepend_off_topic_note(state, text))],
        "phase": "collecting",
        "_prior_claims_asked": True,
    }

def confirm_summary_node(state: ClaimState) -> dict:
    lines = [f"- {FIELD_LABELS[f]}: {state.get(f)}" for f in SUMMARY_FIELDS]
    evidence_val = state.get('evidence')
    if evidence_val:
        lines.append(f"- {FIELD_LABELS['evidence']}: {evidence_val}")
    elif state.get('evidence_declined'):
        lines.append(f"- {FIELD_LABELS['evidence']}: אין ראיות (לפי הצהרת המשתמש)")
    elif state.get('_evidence_asked'):
        lines.append(f"- {FIELD_LABELS['evidence']}: לא פורטו (המשך ללא ראיות מתועדות)")
    else:
        lines.append(f"- {FIELD_LABELS['evidence']}: לא צוינו ראיות")
    lines.append(f"- {FIELD_LABELS['court_city']}: {state.get('court_city') or 'לא צוינה'}")
    lines.append(f"- {FIELD_LABELS['prior_claims_status']}: {prior_claims_display(state.get('prior_claims_status'))}")
    summary = "לפני שאכין את הטיוטה, בוא/י נוודא שהכל נכון ומלא:\n" + "\n".join(lines)
    note = ""
    if amount_over_ceiling(state.get("claim_amount")):
        note += (
            f"\n\nשימו לב: סכום התביעה גבוה מהתקרה המקובלת לתביעות קטנות בישראל "
            f"(כ-{SMALL_CLAIMS_CEILING:,} ₪). כדאי לוודא את הסכום העדכני באתר הרשות השופטת "
            f"לפני ההגשה - זו אינה ייעוץ משפטי, רק הערת תשומת לב."
        )
    if state.get("prior_claims_status") == "five_or_more":
        note += (
            "\n\nשימו לב: ציינת שהגשת חמש תביעות קטנות או יותר בשנה האחרונה - "
            "ייתכן שיש לכך השפעה על האפשרות להגיש תביעה נוספת. מומלץ לבדוק זאת "
            "מול בית המשפט לפני ההגשה. זו אינה ייעוץ משפטי, רק הערת תשומת לב."
        )
    summary += note + "\n\nהאם הפרטים נכונים ומלאים? אפשר לאשר או לבקש תיקון."
    return {"messages": [AIMessage(content=prepend_off_topic_note(state, summary))], "phase": "confirming"}

def handle_confirmation_node(state: ClaimState) -> dict:
    check = confirmation_checker.invoke({"messages": state["messages"]})
    return {"_confirmed": check.confirmed, "_off_topic_note": check.off_topic_note}

def route_after_confirmation(state: ClaimState) -> str:
    return "generate" if state.get("_confirmed") else "extract"

def generate_body_paragraphs(state: ClaimState) -> List[str]:
    prompt = build_body_prompt(
        case_facts=val(state, "case_facts"),
        claim_amount=val(state, "claim_amount"),
        previous_attempts=val(state, "previous_attempts"),
        evidence=val(state, "evidence"),
    )
    response = llm.invoke(prompt)
    return [line.strip() for line in response.content.split("\n") if line.strip()]

def build_appendices_section(evidence: Optional[str]) -> str:
    if not evidence:
        return "[להשלמה: לא פורטו נספחים - יש להשלים לפני ההגשה אם קיימים מסמכים רלוונטיים]"
    items = [item.strip() for item in re.split(r"[,;\n]", evidence) if item.strip()]
    if not items:
        return "[להשלמה: לא פורטו נספחים - יש להשלים לפני ההגשה אם קיימים מסמכים רלוונטיים]"
    hebrew_letters = "אבגדהוזחטיכלמנסעפצקרשת"
    lines = []
    for i, item in enumerate(items):
        letter = hebrew_letters[i] if i < len(hebrew_letters) else str(i + 1)
        lines.append(f"נספח {letter}' - {item}")
    return "\n".join(lines)

def assemble_draft(state: ClaimState, body_paragraphs: List[str]) -> str:
    legal_clauses = [
        build_jurisdiction_clause(state.get("court_city"), state.get("claim_amount")),
        build_prior_claims_clause(state.get("prior_claims_status")),
    ]
    numbered_facts = "\n\n".join(
        f"{i + 1}. {p}" for i, p in enumerate(body_paragraphs + legal_clauses)
    )
    appendices = build_appendices_section(state.get("evidence"))

    return f"""**בבית משפט לתביעות קטנות**
**ב{val(state, 'court_city')}**
ת"ק ______________

**התובע:**
{val(state, 'plaintiff_details')}

**- נ ג ד -**

**הנתבע:**
{val(state, 'defendant_details')}

**מהות התביעה:** כספית.
**סכום התביעה:** {val(state, 'claim_amount')} ₪.

**כתב תביעה**

**רקע עובדתי**

{numbered_facts}

**עילת התביעה**

הנתבע לא קיים את חובותיו כלפי התובע כמפורט לעיל, ובכך נגרם לתובע נזק כספי בסך {val(state, 'claim_amount')} ₪.

**הסעד המבוקש**

{FIXED_SUMMARY_CLAUSE}

**רשימת נספחים**

{appendices}

_________________
**התובע**
{val(state, 'plaintiff_name')}


---
{FIXED_DISCLAIMER_CLAUSE}
""".strip()

def _with_qc_notes(content: str, draft: Optional[str]) -> str:
    notes = check_draft_quality(draft) if draft else []
    if not notes:
        return content
    return content + "\n\n⚠️ בדיקת איכות אוטומטית על הטיוטה:\n" + "\n".join(notes)

def generate_node(state: ClaimState) -> dict:
    body_paragraphs = generate_body_paragraphs(state)
    draft = assemble_draft(state, body_paragraphs)
    content = f"הטיוטה מוכנה - אפשר לבקש כל תיקון בה.\n\n{DRAFT_START}\n{draft}\n{DRAFT_END}"
    content = _with_qc_notes(content, draft)
    content = prepend_off_topic_note(state, content)
    return {"messages": [AIMessage(content=content)], "phase": "drafted", "draft": draft}

def edit_draft_node(state: ClaimState) -> dict:
    last_user_msg = state["messages"][-1].content
    prompt = build_edit_prompt(
        current_draft=state.get("draft", ""),
        user_request=last_user_msg,
        draft_start=DRAFT_START,
        draft_end=DRAFT_END,
    )
    response = llm.invoke(prompt)
    content = response.content
    match = re.search(rf"{re.escape(DRAFT_START)}(.*){re.escape(DRAFT_END)}", content, re.DOTALL)
    draft = match.group(1).strip() if match else state.get("draft")
    content = _with_qc_notes(content, draft)
    return {"messages": [AIMessage(content=content)], "phase": "drafted", "draft": draft}

def route_entry(state: ClaimState) -> str:
    phase = state.get("phase", "collecting")
    if phase == "confirming":
        return "handle_confirmation"
    if phase == "drafted":
        return "edit_draft"
    return "extract"

def build_graph():
    workflow = StateGraph(ClaimState)
    workflow.add_node("extract", extract_node)
    workflow.add_node("ask_user", ask_user_node)
    workflow.add_node("ask_date", ask_date_node)
    workflow.add_node("ask_evidence", ask_evidence_node)
    workflow.add_node("ask_city", ask_city_node)
    workflow.add_node("ask_prior_claims", ask_prior_claims_node)
    workflow.add_node("confirm_summary", confirm_summary_node)
    workflow.add_node("handle_confirmation", handle_confirmation_node)
    workflow.add_node("generate", generate_node)
    workflow.add_node("edit_draft", edit_draft_node)
    workflow.add_conditional_edges(
        START, route_entry,
        {"extract": "extract", "handle_confirmation": "handle_confirmation", "edit_draft": "edit_draft"},
    )
    workflow.add_conditional_edges(
        "extract", route_after_extract,
        {
            "ask_user": "ask_user",
            "ask_date": "ask_date",
            "ask_evidence": "ask_evidence",
            "ask_city": "ask_city",
            "ask_prior_claims": "ask_prior_claims",
            "confirm_summary": "confirm_summary",
        },
    )
    workflow.add_conditional_edges(
        "handle_confirmation", route_after_confirmation,
        {"generate": "generate", "extract": "extract"},
    )
    workflow.add_edge("ask_user", END)
    workflow.add_edge("ask_date", END)
    workflow.add_edge("ask_evidence", END)
    workflow.add_edge("ask_city", END)
    workflow.add_edge("ask_prior_claims", END)
    workflow.add_edge("confirm_summary", END)
    workflow.add_edge("generate", END)
    workflow.add_edge("edit_draft", END)
    return workflow.compile()