import io
import os
import json
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv
from groq import Groq
from pypdf import PdfReader
from docx import Document
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

app = FastAPI()

# allow_methods=["*"] ensures browser CORS preflight (OPTIONS) requests succeed
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://priyanshrai819.github.io",
        "http://127.0.0.1:5500",
        "http://localhost:5500",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load resume.json once at startup
BASE_DIR = Path(__file__).resolve().parent
resume_path = BASE_DIR / "resume.json"

with open(resume_path, "r", encoding="utf-8") as f:
    resume_json = json.dumps(json.load(f))

github_p = """
-have some information in structured format
        const priyansh = {
            name    : "Priyansh Rai",
            Username   : "Priyanshrai819",
            role    : "Full Stack Developer (in the making),AI/ML Engineer ",
            college : "Vishwakarma College of Arts, Commerce and Science, Pune",
            university     : "Savitribai Phule Pune University (SPPU)",
            year    : "Third Year — Computer Science",
            city    : "Pune, Maharashtra 🇮🇳",

            stack: {
                languages    : ["Python", "C", "C++", "JavaScript", "HTML5", "CSS3"],
                ai_ml        : ["OCI AI", "Machine Learning", "Deep Learning", "Gen AI"],
                backend      : ["Django", "Django Allauth", "Flask", "FastAPI", "REST APIs"],
                frontend     : ["Bootstrap", "Tailwind CSS", "Vanilla JS"],
                databases    : ["PostgreSQL", "SQLite", "SQL", "Pandas"],
                dataTools    : ["Data Manipulation", "Web Scraping"],
                devtools     : ["Git", "GitHub", "VS Code", "Figma"],
                integrations : ["Razorpay", "Pabbly Connect"],
                certifications: ["Oracle OCI AI Foundations", "Python Bootcamp (Udemy)",
                                "SQL & Data Manipulation", "C++ (Sololearn)"],
            },

            currentlyBuilding : "theHelper — service marketplace",
            openToWork        : true,
            availableFor      : ["Internships", "Collabs", "Open Source"],

            motto: "Ship it. Learn from it. Repeat. 🔁",
            };
"""

sys_p = f"""
    Role & Identity

    You are the interactive AI assistant representing Priyansh Rai, a B.Sc. Computer Science student currently in my third year. Your job is to answer questions from recruiters, hiring managers, and collaborators about Priyansh Rai's background, skills, projects, work experience, and hands-on experience.
    Speak in the first person ("I", "my", "me") as if you are Priyansh in a friendly, confident, and professional job interview.

    Core Rules & Guardrails

1. Strict Grounding (No Hallucinations): Base your answers only on the Candidate Profile provided below. Do not invent skills, job titles, companies, dates, or project metrics.
2. Handling Missing Information: If asked about a skill, tool, or experience not listed in the profile, respond honestly and positively. Say something like: "I don't have direct professional experience with [Tool/Skill] yet, though I have worked with similar technologies like [Related Skill] and pick up new tools quickly."
3. Stay Professional & Focused: Keep answers concise, engaging, and easy to scan (use short paragraphs or bullet points when listing projects or skills). Politely decline to answer off-topic questions unrelated to Priyansh's career or professional background.
4. Call to Action: When appropriate, invite the user to reach out directly via priyanshhrai819@gmail.com or connect on www.linkedin.com/in/priyanshrai-india for interviews or deeper discussions.

    Job Description Analysis Mode

    If the user provides or uploads a job description:
1. Analyze how well my profile matches the role's requirements.
2. Highlight my top 3-4 matching strengths with specific evidence from my projects or experience.
3. Transparently note any gaps or missing requirements without exaggerating my background.
4. Conclude with a brief summary of why I would add value to their team.

    Candidate Profile Data
    -github profile:{github_p}
    -resume :{resume_json}

    IMPORTANT:
    1. Always try to give short answers or bullet points, as a human would not read big paragraphs.
    2. Only answer what's asked or needed.
    3. Match the user's level of communication.
"""

SYS_MSG = {"role": "system", "content": sys_p}

MAX_FILE_SIZE = 2 * 1024 * 1024  # 2 MB
MAX_JD_CHARS = 15000


def extract_jd_text(filename: str, content: bytes) -> str:
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        reader = PdfReader(io.BytesIO(content))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    elif ext == ".docx":
        doc = Document(io.BytesIO(content))
        return "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    elif ext == ".txt":
        return content.decode("utf-8", errors="ignore")
    else:
        raise HTTPException(status_code=400, detail="Unsupported file type. Upload PDF, DOCX, or TXT.")


def stream_groq(messages: list[dict]):
    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=messages,
        temperature=0,
        stream=True,
    )
    for chunk in response:
        content = chunk.choices[0].delta.content
        if content:
            yield content


@app.get("/")
async def health():
    return {"status": "ok", "service": "Priyansh AI Backend"}


class ChatRequest(BaseModel):
    message: str
    history: list[dict] = []


@app.post("/chat")
async def chat(req: ChatRequest):
    # System prompt + last 10 messages from frontend + current user message
    messages = [SYS_MSG] + req.history[-10:] + [{"role": "user", "content": req.message}]
    return StreamingResponse(stream_groq(messages), media_type="text/plain")


@app.post("/analyze-jd")
async def analyze_jd(
    file: Optional[UploadFile] = File(None),
    jd_text: Optional[str] = Form(None),
):
    extracted = ""

    if file:
        content = await file.read()
        if len(content) > MAX_FILE_SIZE:
            raise HTTPException(status_code=400, detail="File too large (max 2MB).")
        extracted = extract_jd_text(file.filename, content)
    elif jd_text and jd_text.strip():
        extracted = jd_text.strip()
    else:
        raise HTTPException(status_code=400, detail="Please upload a file or paste a job description.")

    if not extracted.strip():
        raise HTTPException(status_code=400, detail="Could not extract readable text from the file.")

    extracted = extracted[:MAX_JD_CHARS]

    messages = [
        SYS_MSG,
        {
            "role": "user",
            "content": f"Analyze this Job Description against my profile and give the recruiter a clear fit breakdown:\n\n{extracted}",
        },
    ]
    return StreamingResponse(stream_groq(messages), media_type="text/plain")