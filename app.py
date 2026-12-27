import os, re, tempfile, subprocess, base64, secrets
from pathlib import Path
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from google import genai

APP_DIR = Path(__file__).parent
app = FastAPI(title="INDO VOICE AI")
app.mount("/static", StaticFiles(directory=APP_DIR / "static"), name="static")

# Kunci website dengan kata sandi agar orang lain tidak menghabiskan kuota/biaya Anda.
@app.middleware("http")
async def require_password(request: Request, call_next):
    if request.url.path == "/health":
        return await call_next(request)
    password = os.getenv("APP_PASSWORD", "")
    if not password:
        if os.getenv("K_SERVICE"):  # berjalan di Cloud Run
            return Response("APP_PASSWORD belum diatur.", status_code=503)
        return await call_next(request)
    try:
        scheme, value = request.headers.get("authorization", "").split(" ", 1)
        given = base64.b64decode(value).decode().split(":", 1)[1]
        ok = scheme.lower() == "basic" and secrets.compare_digest(given.encode(), password.encode())
    except Exception:
        ok = False
    if not ok:
        return Response("Perlu kata sandi.", status_code=401,
                        headers={"WWW-Authenticate": 'Basic realm="INDO VOICE AI"'})
    return await call_next(request)

VIBES = {
    "sedih": "Speak Indonesian with a genuinely sad, tender, emotionally restrained delivery. Gentle pace, soft tone, natural pauses. Avoid melodrama.",
    "tegas": "Speak Indonesian firmly and clearly, with confident articulation and decisive emphasis. Controlled, assertive delivery.",
    "ceria": "Speak Indonesian cheerfully, warmly, and energetically. Bright tone, lively rhythm, friendly expression.",
    "puitis": "Speak Indonesian poetically, warmly, and expressively. Elegant rhythm, thoughtful pauses, nuanced emphasis.",
    "berwibawa": "Speak Indonesian with calm authority, mature confidence, composed pacing, and clear articulation.",
    "seram": "Speak Indonesian in an eerie, suspenseful, low-energy style with deliberate pauses and restrained intensity. Keep words intelligible."
}
# Voice IDs can be changed in .env after testing the voices available in your Google project.
VOICE_MAP = {"pria": os.getenv("GEMINI_MALE_VOICE", "Puck"),
             "wanita": os.getenv("GEMINI_FEMALE_VOICE", "Kore")}

class GenerateRequest(BaseModel):
    text: str = Field(min_length=1, max_length=20000)
    gender: str = "pria"
    vibe: str = "sedih"
    speed: float = Field(default=1.0, ge=0.7, le=1.5)

def split_text(text: str, limit: int = 2800):
    """Split on sentence/paragraph boundaries without dropping any text."""
    text = text.strip()
    chunks, current = [], ""
    units = re.split(r'(?<=[.!?…])\s+|\n+', text)
    for unit in units:
        if not unit:
            continue
        while len(unit) > limit:
            cut = unit.rfind(" ", 0, limit)
            if cut < 1: cut = limit
            piece, unit = unit[:cut].strip(), unit[cut:].strip()
            if current: chunks.append(current); current = ""
            if piece: chunks.append(piece)
        candidate = (current + " " + unit).strip()
        if len(candidate) > limit and current:
            chunks.append(current)
            current = unit
        else:
            current = candidate
    if current: chunks.append(current)
    return chunks

@app.get("/", response_class=HTMLResponse)
def home():
    return (APP_DIR / "static" / "index.html").read_text(encoding="utf-8")

@app.get("/health")
def health():
    return {"ok": True, "app": "INDO VOICE AI"}

@app.post("/api/generate")
def generate(req: GenerateRequest):
    if not os.getenv("GOOGLE_CLOUD_PROJECT"):
        raise HTTPException(400, "GOOGLE_CLOUD_PROJECT belum diatur. Ikuti langkah di README.")
    if not os.getenv("GOOGLE_APPLICATION_CREDENTIALS") and not os.getenv("GOOGLE_GENAI_USE_VERTEXAI"):
        # ADC may also be available from gcloud auth application-default login.
        pass
    vibe = req.vibe.lower()
    gender = req.gender.lower()
    if vibe not in VIBES: raise HTTPException(400, "Pilihan vibe tidak dikenal.")
    if gender not in VOICE_MAP: raise HTTPException(400, "Pilihan karakter suara tidak dikenal.")
    location = os.getenv("GOOGLE_CLOUD_LOCATION", "global")
    model = os.getenv("GEMINI_TTS_MODEL", "gemini-3.8-flash-tts")
    try:
        client = genai.Client(vertexai=True, project=os.environ["GOOGLE_CLOUD_PROJECT"], location=location)
        pieces = split_text(req.text)
        if not pieces: raise HTTPException(400, "Narasi masih kosong.")
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for i, piece in enumerate(pieces):
                # Gemini TTS controls expressive delivery through turn-level style metadata.
                style = (VIBES[vibe] +
                         f" Speak at approximately {req.speed:.1f}x normal speaking speed. " +
                         "Use natural Bahasa Indonesia pronunciation and Indonesian conversational intonation. " +
                         "Read the transcript verbatim; do not translate, summarize, or add words.")
                response = client.models.generate_content(
                    model=model,
                    contents=[{"role": "user", "parts": [{
                        "text": piece,
                        "speech_metadata": {"style": style}
                    }]}],
                    config={
                        "response_modalities": ["AUDIO"],
                        "speech_config": {
                            "voice_config": {"voice": VOICE_MAP[gender]},
                            "language_code": "id-ID"
                        },
                        "http_options": {
                            "extra_body": {
                                "generationConfig": {
                                    "responseFormat": [{
                                        "audio": {"mimeType": "AUDIO_MP3", "sampleRate": 44100}
                                    }]
                                }
                            }
                        }
                    }
                )
                audio = None
                for part in response.candidates[0].content.parts:
                    if getattr(part, "inline_data", None) and part.inline_data.data:
                        audio = part.inline_data.data
                        break
                if not audio:
                    raise RuntimeError("Gemini tidak mengembalikan data audio.")
                p = Path(tmp) / f"part_{i:04d}.mp3"
                p.write_bytes(audio)
                paths.append(p)

            output = Path(tmp) / "indo-voice-ai.mp3"
            if len(paths) == 1:
                output.write_bytes(paths[0].read_bytes())
            else:
                # Re-encode segments into one continuous MP3 file.
                concat_file = Path(tmp) / "list.txt"
                concat_file.write_text("".join(f"file '{p.as_posix()}'\n" for p in paths), encoding="utf-8")
                result = subprocess.run(
                    ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_file),
                     "-codec:a", "libmp3lame", "-b:a", "128k", str(output)],
                    capture_output=True, text=True
                )
                if result.returncode != 0:
                    raise RuntimeError("Penggabungan audio gagal. Pastikan FFmpeg terpasang.")
            audio_bytes = output.read_bytes()
        return Response(audio_bytes, media_type="audio/mpeg",
                        headers={"Content-Disposition": 'attachment; filename="indo-voice-ai.mp3"'})
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, f"Gagal membuat audio: {str(e)}")
