# Vaani — Bolo. Ho gaya.

A voice-first assistant that lets elderly Indians use a smartphone just by speaking in Hindi or English: no typing, no menus, no app hunting.

## Run it (one command)

```bash
docker compose up --build
```

Then open **http://localhost:8000**. That's the main Vaani screen.

- No keys or `.env` file are needed. The app starts and every core voice command works.
- Optional: AI answers ("✨ AI" mode, PDF explanations) need a free Groq key. Copy `.env.example` to `.env` and fill in `GROQ_API_KEY`. Without it, AI mode says the key is not set and falls back to a Google search.
- For voice on a phone, the page must be opened over **https** (for example through `cloudflared tunnel --url http://localhost:8000`) in **Chrome on Android**.

### Without Docker

```bash
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
```

On Windows you can double-click `START_VAANI.bat`, which starts the server and an https phone link.

## What it does

Tap the big mic and speak, in Hindi, English or Hinglish. Vaani answers aloud in the same language and opens the right app:

| Say | Vaani does |
|---|---|
| "हनुमान चालीसा बजाओ" / "Play Arijit Singh" | Opens YouTube with the search |
| "बेटे को कॉल करो" / "Call 9876543210" | Calls a saved contact or number |
| "Send WhatsApp to Tanish saying I'm coming" | Opens WhatsApp with the message typed |
| "रिलायंस का भाव बताओ" | Speaks the live share price |
| "सबसे सस्ता कुकर कहां मिलेगा" | Compares prices across stores, cheapest first |
| "Search shoes on Flipkart under 1000" | Flipkart, Amazon, Meesho or Blinkit search with a budget |
| "बिरयानी मंगाओ" / "Book a cab to the airport" | Swiggy or Zomato, Uber |
| "रायपुर में 2000 तक का होटल बताओ" | Best hotels within the budget |
| "Directions to Raipur station" / "मौसम कैसा है" / "कितने बजे हैं" | Maps, weather, time |
| "Open ChatGPT and write a leave letter" | Opens ChatGPT with the request |
| "ये पीडीएफ समझाओ" | Reads a PDF (bill, letter) and explains it simply |
| "Open Instagram / Swiggy / PhonePe…" | Opens 30+ installed Android apps directly |

**AI mode (✨ AI):** answers any question, and warns clearly about scams (OTP, KYC, lottery).

**Safety:** Vaani never pays or moves money on its own; the final tap always stays with the person. Health answers are general and always say "ask your doctor".

## How it works

- `main.py`: a FastAPI backend plus the built-in mobile web app (served at `/`).
- Speech to text and voice replies use the browser's built-in Web Speech APIs.
- Commands are understood by our own rule engine (Hindi, English, Hinglish, and English words written in Hindi script), so the core works with no AI service.
- Optional AI (Groq, OpenAI-compatible API) handles open questions, PDF explanations and scam checks.
- On Android, actions open the installed app through app links, falling back to the website.
- Installable as a home-screen app (web manifest and service worker).

### Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | Vaani app |
| GET | `/health` | Status (`llm` shows whether an AI key is set) |
| POST | `/command` | `{"text": "..."}` → `{intent, speak, action, url, app_url, data}` |
| POST | `/ask` | AI answer with short history |
| POST | `/summarize` | Explain a PDF (base64) |

## Configuration

Optional contacts and Instagram usernames live at the top of `main.py` (`CONTACTS`, `INSTAGRAM`). Leave them empty and Vaani asks the user to pick the person in the app.
