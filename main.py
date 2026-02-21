from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from groq import Groq
from dotenv import load_dotenv
import google.genai as genai
import os

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

client = genai.Client(api_key=GEMINI_API_KEY)
groq_client = Groq(api_key=GROQ_API_KEY)

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

class ChatRequest(BaseModel):
    message: str
    mode: str = "chat"

SYSTEM_PROMPTS = {
    "chat": "You are MarketMind, an expert AI assistant for sales and marketing. Be concise and actionable.",
    "campaign": "You are MarketMind's Campaign Generator. Generate complete campaigns with name, tagline, email, LinkedIn post, Twitter post and KPIs.",
    "pitch": "You are MarketMind's Sales Pitch Writer. Create personalized pitches with hook, pain point, solution, ROI and call to action. Under 200 words.",
    "leads": "You are MarketMind's Lead Scoring Engine. Give lead score out of 100, priority level HOT/WARM/COLD, 3 next actions, and close probability.",
}

def ask_gemini(prompt, system):
    response = client.models.generate_content(
        model="gemini-2.0-flash",
        contents=f"{system}\n\nUser: {prompt}"
    )
    return response.text

def ask_groq(prompt, system):
    response = groq_client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        max_tokens=600,
    )
    return response.choices[0].message.content

def ask_gemini_with_fallback(prompt, system):
    """Try Gemini first, fall back to Groq if it fails."""
    try:
        reply = ask_gemini(prompt, system)
        return reply, "gemini-2.0-flash"
    except Exception as gemini_err:
        print(f"[Gemini failed] {gemini_err} — falling back to Groq")
        reply = ask_groq(prompt, system)
        return reply, "groq-llama3 (fallback)"

def ask_groq_with_fallback(prompt, system):
    """Try Groq first, fall back to Gemini if it fails."""
    try:
        reply = ask_groq(prompt, system)
        return reply, "groq-llama3"
    except Exception as groq_err:
        print(f"[Groq failed] {groq_err} — falling back to Gemini")
        reply = ask_gemini(prompt, system)
        return reply, "gemini-2.0-flash (fallback)"

@app.get("/")
def root():
    return {"status": "MarketMind API running!"}

@app.post("/chat")
def chat(req: ChatRequest):
    try:
        system = SYSTEM_PROMPTS.get(req.mode, SYSTEM_PROMPTS["chat"])
        reply, model = ask_gemini_with_fallback(req.message, system)
        return {"reply": reply, "model": model}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/campaign")
def campaign(req: ChatRequest):
    try:
        reply, model = ask_groq_with_fallback(req.message, SYSTEM_PROMPTS["campaign"])
        return {"reply": reply, "model": model}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/pitch")
def pitch(req: ChatRequest):
    try:
        reply, model = ask_gemini_with_fallback(req.message, SYSTEM_PROMPTS["pitch"])
        return {"reply": reply, "model": model}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/leads")
def leads(req: ChatRequest):
    try:
        reply, model = ask_groq_with_fallback(req.message, SYSTEM_PROMPTS["leads"])
        return {"reply": reply, "model": model}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
