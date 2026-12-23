# Legal Claim Drafting Agent

![Chat screen of the claim drafting agent](screenshot.png)

A Hebrew chat agent that interviews the user and drafts a statement of claim for an Israeli small claims court, then exports it as a PDF.

The goal is reliability: a legal document must not contain invented facts. The conversation is therefore controlled by a deterministic LangGraph state machine, and the LLM is used only for focused tasks such as extracting details and drafting the facts section.

> This tool helps with wording only. It does not give legal advice.

## Features

- Guided interview that collects the required details step by step
- Structured output enforced with Pydantic schemas
- Protection against prompt injection in free-text edits
- Automatic QA check of every draft (required headings and field validity)
- PDF export with full Hebrew and right-to-left support

## Tech stack

Python, LangGraph, LangChain, OpenAI GPT-4o, Pydantic, Streamlit, WeasyPrint

## Prerequisites

- Python 3.10 or later
- An OpenAI API key
- The Pango library, which WeasyPrint needs ([installation guide](https://doc.courtbouillon.org/weasyprint/stable/first_steps.html))

## Installation

```bash
git clone https://github.com/Tamar401/legal-claim-drafting-agent.git
cd legal-claim-drafting-agent
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env          # then add your OpenAI API key
```

## Usage

```bash
streamlit run app.py
```

Sample output files are in the [Documents](Documents) folder.

## Project structure

| File | Role |
|---|---|
| `app.py`, `style.css` | Streamlit chat interface |
| `graph.py` | State machine, routing and QA checks |
| `prompts.py` | Prompts and output schemas |
| `pdf_export.py` | PDF export |
| `fonts/` | Hebrew fonts embedded in the PDF |

## הסבר על התכנון

**אפיון:**
נקודת המוצא שלי לפיתוח הכלי הייתה ההבנה שכתב תביעה הוא מסמך משפטי מחייב, שבו אמינות הנתונים היא קריטית. לכן, פסלתי מראש גישה של "צ'אטבוט חופשי" שמועד להזיות. במקום זאת, תכננתי מודל חשיבה של סוכן דטרמיניסטי מבוסס-מצבים (State Machine באמצעות LangGraph), שבו קוד המערכת הוא זה שמכתיב את זרימת התהליך, ואילו ה-LLM משמש כ"מנוע" ממוקד למשימות ספציפיות (הבנת שפה וניסוח). גישה זו מבטיחה שהאחריות על עמידה בדרישות החוקיות לא נשענת רק על מידת הציות של המודל לפרומפט, אלא מגובה בארכיטקטורת תוכנה קשיחה.

**ארכיטקטורה:**
גרף מצבים עם שלושה תפקידי LLM נפרדים, כל אחד עם סכימת פלט מובנית משלו:
* **Extractor** – קורא את היסטוריית השיחה ומחלץ שדות מובנים לתוך אובייקט State יחיד, תוך כפיית סכימה קשיחה באמצעות Pydantic. שדה שלא נמסר בפירוש מקבל ערך None, והמודל מונחה שלא להסיק מידע.
* **Confirmation Checker** – מנגנון המזהה תיקונים מוסתרים בתוך אישורי משתמש, ומחזיר לשלב האיסוף למניעת השמטת מידע.
* **Drafter** – המודל בונה את גוף העובדות בלבד. תבנית המסמך כופה את הפורמט הנדרש לתביעות קטנות בישראל (כותרת, פרטי צדדים, רקע עובדתי, עילת תביעה, סעד מבוקש ורשימת נספחים), כאשר הסעיפים הקבועים מוזרקים בקוד למניעת ניסוח שגוי.

**Prompt Engineering:**
* **תבנית "דגל עמום":** כדי למנוע כפילות שאלות או הזיות, כאשר משתמש עונה תשובה עמומה ה-LLM לא מנסח שאלת המשך בעצמו. במקום זאת, הוא מדליק דגל והקוד שולף שאלת המשך מדויקת שנוסחה מראש.
* **חסינות להזרקות:** בקשות המשתמש לעריכה חופשית עטופות בתגיות XML ומוגדרות במפורש כ"תוכן לעיבוד בלבד", תוך הנחיה למודל להתעלם מכל ניסיון לשנות את התנהגותו.
* **איסור המצאה מפורש:** הפרומפט כולל דוגמאות חיוביות ושליליות כדי למנוע הוספת פרטים שלא סופקו, כמו אחוזי ריבית או מסקנות.

**QA Layer, מקרי קצה וניהול לולאות:**
מכיוון שאי אפשר לסמוך על ה-LLM במאת האחוזים, שכבת בדיקה אוטומטית רצה על הטיוטה הסופית לאחר כל ניסוח ומוודאת קיום כותרות חובה ותקינות שדות (למשל מספרי זיהוי). לכל נושא מכסת ניסיונות למניעת היתקעות בלולאה — כשהמידע לא מסופק המערכת מבצעת Fallback נקי ומוסיפה Placeholder. כשמבוקש ייעוץ משפטי, הסוכן משקף מיד שתפקידו לנסח בלבד וממשיך את השיחה.

**טכנולוגיות ומבנה הפרויקט:**
LangGraph מכתיב זרימת שיחה דטרמיניסטית במקום שרשרת פרומפטים חופשית, Pydantic כופה סכימת פלט קשיחה כך שהמודל לא 'ממציא' שדות חסרים, GPT-4o בטמפרטורה 0 לצמצום שונות בין הרצות, Streamlit לפריסת POC צ'אט מהירה עם תמיכת RTL, ו-WeasyPrint + Python-Markdown להפקת PDF עם שליטה מלאה בעברית ובכיווניות הטקסט.
הקוד מאורגן במודולים נפרדים לפי אחריות: `graph.py` (ה-State Machine והניתוב), `prompts.py` (הנחיות וסכמות), `app.py`/`style.css` (ממשק Streamlit), ו-`pdf_export.py` (ייצוא ל-PDF).