# VAANI — "Bolo. Ho Gaya."

A voice-first assistant built to help elderly users in India operate a smartphone using natural spoken Hindi, English, or Hinglish—without typing, navigating nested menus, or hunting for apps.

---

## Live Demo

**Try VAANI live:** [https://vaani-eosin.vercel.app](https://vaani-eosin.vercel.app)

> **Best experienced in Chrome on Android** (over HTTPS, which is required by browsers for microphone access). You can also install it to your home screen as a Progressive Web App (PWA).

---

## Problem Statement

Smartphones are essential for everyday tasks in India—calling family, messaging on WhatsApp, checking bills, ordering groceries or food, booking a cab, or spotting fraudulent messages. Yet most apps are designed around small tap targets, English-heavy menus, and multi-step flows.

For many elderly users and first-time smartphone adopters, this creates daily friction:
- Remembering which app does what and finding its icon on the home screen.
- Typing in English or switching keyboards on a small screen.
- Reading dense documents, utility bills, or medical PDFs.
- Distinguishing genuine bank/service messages from OTP, KYC, or lottery scams.

---

## Our Solution

VAANI replaces multi-step navigation with a single large microphone button and a bilingual interface (**हिन्दी** / **English**).

1. **Tap & Speak:** The user taps the mic and speaks naturally in Hindi, English, or Hinglish.
2. **Understand & Act:** VAANI parses the intent using a fast, offline-capable rule engine (with an optional Groq LLM fallback for open-ended phrasing), responds aloud in the same language, and opens the right app or action directly.
3. **Human-in-the-Loop Safety:** VAANI never completes payments, transfers money, or makes irreversible actions on its own—the final confirmation tap always stays with the user.

---

## Target Users

- **Elderly parents and grandparents in India** who are comfortable speaking Hindi or simple English but find typing and app navigation difficult.
- **First-time smartphone users** who want direct voice shortcuts to everyday services without memorizing app workflows.
- **Family caregivers** who want a simpler, safer interface on their parents' phones—with optional pre-configured family contacts and built-in scam warnings.

---

## Key Features

- **Single-Tap Bilingual Voice UI:** Large, high-contrast tap target with live listening waveforms, spoken feedback (`SpeechSynthesis`), and instant switching between Hindi (`hi-IN`) and English (`en-IN`).
- **Media & Apps:** Play songs, bhajans, or videos on YouTube, or open 30+ apps directly (WhatsApp, Instagram, YouTube, Swiggy, Zomato, Flipkart, Amazon, Meesho, Blinkit, Uber, Ola, Rapido, Paytm, PhonePe, Google Pay, IRCTC, Hotstar, Spotify, and more).
- **Calls & Messaging:** Call saved contacts or spoken phone numbers, pre-fill WhatsApp messages, and open Instagram DMs with the message copied to the clipboard.
- **Shopping & Price Comparison:** Search Flipkart, Amazon, Meesho, or Blinkit with budget filters (e.g., *"under 1000"*), or compare prices across stores sorted cheapest-first.
- **Food, Cabs, Hotels & Daily Info:** Order food on Swiggy/Zomato, book an Uber cab, search budget hotels, check trains, weather, news, Google Maps directions, Google Translate, or IST time and date.
- **Live Stock & Market Prices:** Fetch live Indian (NSE/Nifty/Sensex) and global stock/crypto prices via `yfinance` and read them aloud in rupees or dollars.
- **AI Mode (`✨ AI`):** Conversational Q&A powered by Groq (`llama-3.3-70b-versatile` by default), tuned to answer slowly in 2–3 simple sentences with explicit **scam detection** (OTP, PIN, KYC, lottery, remote-access apps) and **safe health guidance** (general information only, advising to consult a doctor or call `112` in emergencies).
- **PDF Reader & Explainer:** Upload a PDF (up to 15 MB, first 15 pages) to extract text with `pypdf`, hear a plain-language summary aloud, and optionally open the explanation in ChatGPT.
- **Android App Links & PWA:** Generates Android `intent://` links to launch installed native apps directly (falling back to the browser if not installed) and includes a Web App Manifest + Service Worker for home-screen installation.

---

## Supported Languages

| Input Style | How VAANI Handles It |
|---|---|
| **Hindi (Devanagari)** | Recognized via `hi-IN` Web Speech API; Devanagari keywords and numerals (`०–९`) are normalized by `hindi_to_roman()` in `main.py`, and replies are spoken in Hindi. |
| **English** | Recognized via `en-IN` Web Speech API; handled directly by the rule engine and spoken in English. |
| **Hinglish & Mixed Script** | Chrome's Hindi speech recognizer often transcribes English words in Devanagari (e.g., `"ओपन"`, `"सॉन्ग"`, `"पीडीएफ"`). VAANI maps these Devanagari transliterations back to normalized keywords so mixed speech works seamlessly. |

---

## Technology Stack

| Layer | Technologies Used |
|---|---|
| **Backend** | Python 3.12, FastAPI, Uvicorn, Pydantic |
| **Frontend** | HTML5, CSS3, Vanilla JavaScript (served from `main.py`), Google Fonts (`Mukta`, `Tiro Devanagari Hindi`) |
| **Voice (STT & TTS)** | Browser Web Speech API (`SpeechRecognition` / `webkitSpeechRecognition` & `SpeechSynthesisUtterance`) |
| **AI / LLM (Optional)** | OpenAI Python SDK configured for Groq API (`https://api.groq.com/openai/v1`, default `llama-3.3-70b-versatile`) |
| **Data & Documents** | `yfinance` (live market prices), `pypdf` (PDF text extraction), `httpx` |
| **PWA & Mobile** | Web App Manifest (`/manifest.webmanifest`), Service Worker (`/sw.js`), Android `intent://` deep links |
| **Containerization & Hosting** | Docker, Docker Compose, Vercel (`https://vaani-eosin.vercel.app`) |

---

## System Architecture

```text
+-------------------------------------------------------------------+
|                     User's Browser / Android PWA                  |
|  Web Speech API (STT) -> UI State -> Web Speech API (TTS)         |
+---------------------------------+---------------------------------+
                                  | HTTPS (JSON over fetch)
                                  v
+-------------------------------------------------------------------+
|                      FastAPI Backend (main.py)                    |
|                                                                   |
|  POST /command ---> rule_parse() [Offline Hindi/English/Hinglish] |
|                         | (if unmatched & GROQ_API_KEY set)       |
|                         v                                         |
|                     llm_parse() [Groq OpenAI-compatible API]      |
|                         |                                         |
|                         v                                         |
|                     execute() -> android_link() / yfinance / URL  |
|                                                                   |
|  POST /ask -------> Groq Chat (scam/health-guarded system prompt) |
|  POST /summarize -> pypdf text extraction -> Groq summary         |
+-------------------------------------------------------------------+
```

---

## Project Folder Structure

```text
Vaani/
├── .env example        # Sample environment variables (GROQ_API_KEY, MODEL)
├── Dockerfile          # Python 3.12-slim container image for Uvicorn
├── README.md           # Project documentation
├── START_VAANI.bat     # Windows launcher (Uvicorn server + Cloudflare HTTPS tunnel)
├── docker-compose.yml  # One-command container setup on port 8000
├── main.py             # FastAPI backend, rule engine, AI/PDF handlers, and web UI
└── requirements.txt    # Python dependencies
```

---

## How VAANI Works

1. **Voice Capture:** Tapping the mic starts `SpeechRecognition` (`hi-IN` or `en-IN`) with interim results displayed live on screen.
2. **Command Routing:**
   - In standard mode, the transcript is sent to `POST /command`.
   - `rule_parse()` normalizes Devanagari digits/keywords and matches intents locally (food, price comparison, shopping, cabs, trains, news, translate, hotels, PDFs, AI apps, time/date, stocks, YouTube, Instagram DM, WhatsApp, calls, maps, weather, search, app launching).
   - If no rule matches and `GROQ_API_KEY` is configured, `llm_parse()` classifies the command into structured JSON.
   - `execute()` builds the spoken reply and target URL—plus an Android `intent://` `app_url` via `android_link()` so Android Chrome opens the native app when installed.
3. **AI & PDF Flows:**
   - Toggling **✨ AI** switches requests to `POST /ask`, keeping up to the last 6 messages of conversation context.
   - Asking to read or explain a PDF triggers `pick_file`, reads the file in-browser as base64, and sends it to `POST /summarize`.

### API Endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Serves the mobile-first VAANI web app |
| `GET` | `/health` | Health check returning `{"ok": true, "llm": bool}` |
| `POST` | `/command` | Parses `{"text": "..."}` into `{intent, speak, action, url, app_url, data}` |
| `POST` | `/ask` | Conversational AI answer with short history |
| `POST` | `/summarize` | Extracts text from a base64 PDF and explains it |
| `GET` | `/manifest.webmanifest` | PWA manifest for home-screen installation |
| `GET` | `/sw.js` | Service worker for PWA support and offline notice |

---

## Installation and Local Setup

### Prerequisites
- **Docker & Docker Compose** (recommended), **or** **Python 3.12+**
- **Google Chrome** (for Web Speech API voice recognition)
- Optional: **Groq API Key** from [console.groq.com/keys](https://console.groq.com/keys) for `✨ AI` mode and PDF explanations
- Optional: **cloudflared** (for HTTPS testing on an Android phone over a local network)

### 1. Clone the Repository

```bash
git clone https://github.com/VOIDEX1006/Vaani.git
cd Vaani
```

### 2. Environment Configuration (Optional)

VAANI starts and runs all core rule-based voice commands **without any API key**.

To enable `✨ AI` mode, LLM fallback parsing, and AI PDF summaries:
1. Create a `.env` file (you can use `.env example` as a reference):
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   MODEL=llama-3.3-70b-versatile
   ```
2. *(Optional)* Add family phone numbers (with country code, no `+` or spaces) and Instagram usernames in `CONTACTS` and `INSTAGRAM` at the top of `main.py`. If left empty, VAANI prompts the user to pick the contact inside the app.

---

## Running the Project

### Option A: Using Docker Compose

```bash
docker compose up --build
```

Open **http://localhost:8000** in Chrome.

### Option B: Running Directly with Python

```bash
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
```

### Option C: Windows Quick Launcher (with Phone HTTPS Link)

Double-click `START_VAANI.bat`. It starts the Uvicorn server on port `8000` and launches a `cloudflared` tunnel so you can open the generated `https://*.trycloudflare.com` URL in **Chrome on Android** (browsers require HTTPS for microphone access).

---

## External Services and Dependencies

| Service / Library | Role | What Happens If Unavailable |
|---|---|---|
| **Web Speech API (Browser)** | Speech-to-text & text-to-speech | If the browser lacks `SpeechRecognition` (e.g., unsupported browsers), VAANI displays a prompt to open in Chrome. |
| **Groq API (`GROQ_API_KEY`)** | `✨ AI` Q&A, PDF explanation, fallback command parsing | Core rule-based commands continue working normally. `/ask` falls back to a Google search link; `/summarize` reads back the first 300 characters of extracted PDF text and offers a ChatGPT link. |
| **Yahoo Finance (`yfinance`)** | Live stock, index, and crypto prices | Falls back to a Google Search URL for the requested share price. |
| **Target Apps & Web Services** | YouTube, WhatsApp, Swiggy, Zomato, Flipkart, Amazon, Uber, Google Maps/News/Translate | On Android, `intent://` links fall back automatically to the mobile website if the native app is not installed. |

---

## Limitations and Future Scope

### Current Limitations
- **Browser dependency:** Voice recognition relies on the browser's `SpeechRecognition` / `webkitSpeechRecognition` API, which works best in Chrome on Android and desktop over HTTPS.
- **Scanned PDFs:** `pypdf` extracts embedded text only; scanned image-only PDFs without an OCR text layer return a notice that readable text could not be found.
- **Static contact map:** Saved contacts and Instagram handles are currently defined in `main.py` rather than a database or UI settings screen.

### Future Scope
- OCR support for photographed or scanned bills and medical prescriptions.
- Support for additional Indian regional languages beyond Hindi and English.
- In-app contact management so family members can add contacts from the UI without editing code.

---

## Hackathon Information

**Event:** Scaler × Wispr Flow Hackathon — Round 2

### Product & Adoption Outlook
- **Who benefits:** Older adults and less tech-fluent smartphone users across Indian households who already speak Hindi or basic English and rely on family members for everyday phone tasks.
- **Cost & sustainability:** Core voice routing runs locally on FastAPI with zero LLM cost. Optional AI features use Groq's API (`llama-3.3-70b-versatile`), while `yfinance` and browser Web Speech APIs incur no per-request hosting fees—keeping operating costs minimal for early users.
- **Growth plan:** Start with direct family onboarding (children installing the PWA on parents' Android phones via Chrome "Add to Home screen" with pre-saved family contacts), gather feedback on real Hindi/Hinglish voice phrasings to expand the rule engine, and partner with senior citizen communities for broader testing.

---

## Team Members and Contributions

<table>
  <tr>
    <td align="center" width="50%">
      <a href="https://github.com/VOIDEX1006">
        <img src="https://github.com/VOIDEX1006.png" width="100" alt="Naitik Sharma" /><br />
        <strong>Naitik Sharma</strong>
      </a>
      <br />
      <sub>Backend & Core System Architecture</sub>
      <p align="left">
        <ul>
          <li>Backend development and FastAPI architecture</li>
          <li>Core rule-based command engine and intent execution</li>
          <li>AI mode, PDF summarization, stock lookup, and Android deep-link integration</li>
        </ul>
      </p>
    </td>
    <td align="center" width="50%">
      <a href="https://github.com/lekhakprasadsinha-bit">
        <img src="https://github.com/lekhakprasadsinha-bit.png" width="100" alt="Lekhak Prasad Sinha" /><br />
        <strong>Lekhak Prasad Sinha</strong>
      </a>
      <br />
      <sub>Frontend, UI/UX & Debugging</sub>
      <p align="left">
        <ul>
          <li>Frontend development and accessible UI/UX design</li>
          <li>Bilingual interface, animations, and voice-interaction flow</li>
          <li>Debugging, frontend improvements, and client-backend integration</li>
        </ul>
      </p>
    </td>
  </tr>
</table>

---

## Acknowledgements

- Built for the **Scaler × Wispr Flow Hackathon — Round 2**.
- Powered by [FastAPI](https://fastapi.tiangolo.com/), [Groq](https://groq.com/), [yfinance](https://github.com/ranaroussi/yfinance), [pypdf](https://pypdf.readthedocs.io/), and the browser Web Speech API.
