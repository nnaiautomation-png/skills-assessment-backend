import os
import json
import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# ---------------------------------------------------------------------------
# Configuration (set these in your hosting provider's Environment Variables)
# ---------------------------------------------------------------------------
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY")          # your secret key
ALLOWED_ORIGINS = os.environ.get("ALLOWED_ORIGINS", "*")         # e.g. https://yourdomain.com
MODEL = os.environ.get("MODEL", "claude-sonnet-4-6")

ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"

app = FastAPI(title="Skills Assessment Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in ALLOWED_ORIGINS.split(",")],
    allow_methods=["POST", "GET", "OPTIONS"],
    allow_headers=["Content-Type"],
)

SKILL_LIST = {
    "tier1": [
        "Virtual Assistant",
        "Executive Support",
        "Administrative Support",
        "Data Entry",
        "Research",
        "Draft Document",
        "Business Operations",
        "Scheduling",
        "Phone Support",
        "Logistics Management",
        "Customer Support",
        "Copywriting",
        "Content Writing",
        "Blog Writing",
        "Proofreading",
        "Copy Editing",
        "Ghostwriting",
        "Business Writing",
        "Bookkeeping",
        "QuickBooks Online",
        "Intuit QuickBooks",
        "Accounting",
        "Social Media Management",
        "Email Marketing",
        "Graphic Design",
        "Canva",
        "Presentation Design",
        "WordPress",
        "Website Design",
        "Help Desk",
        "Technical Support",
        "Voice-Over",
        "Translation"
    ],
    "tier2": [
        "Technical Writing",
        "Technical Translation",
        "Documentation",
        "Formatting",
        "LinkedIn Profile Creation",
        "Creative Writing",
        "Essay Writing",
        "Academic Writing",
        "Financial Analysis",
        "Accounts Payable Management",
        "Accounts Receivable Management",
        "Budget Management",
        "Job Description Writing",
        "Policy Writing",
        "Recruiting",
        "Resume Writing",
        "Cover Letter Writing",
        "Contract Drafting",
        "CRM Management",
        "Sales Management",
        "Lead Generation",
        "Lead Qualification",
        "Client Management",
        "Account Management",
        "Business Development",
        "Salesforce CRM",
        "CRM Software",
        "Team Management",
        "Relationship Management",
        "Customer Retention Strategy",
        "Content Strategy",
        "Brand Strategy",
        "Brand Marketing",
        "Marketing Strategy",
        "Community Management",
        "Community Strategy",
        "Project Management",
        "Process Improvement",
        "Stakeholder Management",
        "Project Scheduling",
        "Agile Project Management",
        "Curriculum Development",
        "Instructional Design",
        "E-Learning",
        "English Teacher",
        "English Tutor",
        "TEFL",
        "ESL Tutoring",
        "ESL Teaching",
        "Learning Management System",
        "Website Development",
        "Web Design",
        "Web Development",
        "Website Maintenance",
        "Landing Page Design",
        "WordPress Design",
        "Event Planning",
        "Corporate Event Planning",
        "Webinar",
        "Event Marketing"
    ],
    "tier3": [
        "LinkedIn Sales Navigator",
        "Six Sigma",
        "Voice Acting",
        "Landing Page Audit",
        "Shopify",
        "Troubleshooting",
        "Database Design",
        "Network Administration",
        "Software QA",
        "Software Testing",
        "Tech",
        "Tech & IT",
        "Data Scraping",
        "Web Scraping",
        "Network Design",
        "Procurement",
        "Sourcing",
        "Vendor Management",
        "Supply Chain & Logistics",
        "Government Procurement",
        "Supply Chain Modeling",
        "Supply Chain Optimization",
        "Supply Chain Management",
        "Life Coaching",
        "Career Coaching",
        "Health Coaching",
        "Business Coaching",
        "Leadership Coaching",
        "Contract Negotiation",
        "Compliance",
        "Document Review",
        "Legal Writing",
        "Legal Motion",
        "Medical Billing & Coding"
    ]
}


class Answers(BaseModel):
    q1: str
    q2: str
    q3: str
    q4: str


def build_prompt(q1, q2, q3, q4):
    return f"""You are a career skills advisor helping people 55+ identify how their professional experience translates into flexible income freelance work.

Based on their answers, identify THREE best skill matches, one from each tier. Use ONLY exact skill names from the lists below.

Tier 1 (common starting points): {', '.join(SKILL_LIST['tier1'])}
Tier 2 (strong professional-skill opportunities): {', '.join(SKILL_LIST['tier2'])}
Tier 3 (niche or experience-dependent): {', '.join(SKILL_LIST['tier3'])}

Their answers:
Q1 - Career work: {q1}
Q2 - Known for: {q2}
Q3 - Problem solved repeatedly: {q3}
Q4 - Tools/industries: {q4}

Return ONLY valid JSON, no other text:
{{"tier1":{{"skill":"exact name from Tier 1","explanation":"3-4 sentences specific to their answers explaining why this work fits them and what kind of projects they would do"}},"tier2":{{"skill":"exact name from Tier 2","explanation":"3-4 sentences specific to their answers explaining why this work fits them and what kind of projects they would do"}},"tier3":{{"skill":"exact name from Tier 3","explanation":"3-4 sentences specific to their answers explaining why this work fits them and what kind of projects they would do"}}}}"""


@app.get("/")
def health():
    return {"status": "ok", "configured": bool(ANTHROPIC_API_KEY)}


@app.post("/assess")
async def assess(answers: Answers):
    if not ANTHROPIC_API_KEY:
        raise HTTPException(status_code=500, detail="Server is not configured with an API key.")

    q1, q2, q3, q4 = (answers.q1.strip(), answers.q2.strip(),
                      answers.q3.strip(), answers.q4.strip())
    if not all([q1, q2, q3, q4]):
        raise HTTPException(status_code=400, detail="All four answers are required.")

    payload = {
        "model": MODEL,
        "max_tokens": 1200,
        "messages": [{"role": "user", "content": build_prompt(q1, q2, q3, q4)}],
    }
    headers = {
        "content-type": "application/json",
        "x-api-key": ANTHROPIC_API_KEY,
        "anthropic-version": "2023-06-01",
    }

    try:
        async with httpx.AsyncClient(timeout=60) as client:
            r = await client.post(ANTHROPIC_URL, headers=headers, json=payload)
        data = r.json()
        if r.status_code != 200:
            msg = data.get("error", {}).get("message", f"API error {r.status_code}")
            raise HTTPException(status_code=502, detail=msg)
        text = "".join(b.get("text", "") for b in data.get("content", []))
        text = text.replace("```json", "").replace("```", "").strip()
        return json.loads(text)
    except HTTPException:
        raise
    except json.JSONDecodeError:
        raise HTTPException(status_code=502, detail="The AI returned an unexpected format. Please try again.")
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Request failed: {e}")
