# Vaani backend — FastAPI
# Works WITHOUT any API key (rule-based brain). Add GROQ_API_KEY to make it smarter for odd commands.
#
# Run:
#   pip install -r requirements.txt
#   uvicorn main:app --host 0.0.0.0 --port 8000
# HTTPS link for the phone (mic needs HTTPS):
#   cloudflared tunnel --url http://localhost:8000      (or: ngrok http 8000)
# Open that https link on Android Chrome -> built-in backup voice page works right away.

import os
import re
import json
import urllib.parse
from datetime import datetime, timedelta, timezone
from concurrent.futures import ThreadPoolExecutor

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, Response
import base64
import contextvars
from pydantic import BaseModel

# ================= YOUR CONTACTS (edit this) =================
# Put numbers with country code, no + or spaces. Example: "919876543210"
# Then: "send WhatsApp to Tanish saying I'm coming" / "Tanish ko call karo" / "बेटे को कॉल करो"
CONTACTS = {
    "tanish": "",
    "naitik": "",
    "mummy": "",
    "papa": "",
    "beta": "",     # son
    "beti": "",     # daughter
}
# Instagram usernames (without @). Then: "message Tanish on Instagram" / "तनिश को इंस्टाग्राम पर मैसेज करो"
INSTAGRAM = {
    "tanish": "",
    "naitik": "",
}
# Instagram usernames (without @). Then: "message Tanish on Instagram saying hi"
INSTAGRAM = {
    "tanish": "",
    "naitik": "",
}
# ==============================================================

app = FastAPI(title="Vaani")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

q = urllib.parse.quote
IST = timezone(timedelta(hours=5, minutes=30))
pool = ThreadPoolExecutor(max_workers=4)

# ---------------- Optional LLM (only used when rules can't understand) ----------------
# Optional AI key (free: https://console.groq.com/keys). Set GROQ_API_KEY in .env, see .env.example.
# Without it Vaani still starts and all core voice commands work; AI mode says "key not set".
MODEL = os.getenv("MODEL", "llama-3.3-70b-versatile")


def groq_key():
    """Read the key on every call, so a key added later (e.g. in Vercel) works without code changes."""
    return (os.getenv("GROQ_API_KEY") or "").strip().strip('"').strip("'")


_MODEL_CACHE = {"name": None}
PREFERRED_MODELS = ["llama-3.3-70b-versatile", "openai/gpt-oss-120b", "openai/gpt-oss-20b",
                    "llama-3.1-8b-instant", "qwen/qwen3-32b", "moonshotai/kimi-k2-instruct"]


def _groq_models():
    """Ask Groq which chat models this key can use right now."""
    import httpx
    r = httpx.get("https://api.groq.com/openai/v1/models", timeout=8,
                  headers={"Authorization": f"Bearer {groq_key()}"})
    if r.status_code != 200:
        raise RuntimeError(f"Groq models {r.status_code}: {r.text[:200]}")
    ids = [m.get("id", "") for m in r.json().get("data", []) if m.get("active", True)]
    skip = ("whisper", "tts", "guard", "playai", "orpheus", "distil", "prompt-guard")
    return [i for i in ids if i and not any(x in i.lower() for x in skip)]


def _pick_model(exclude=()):
    models = _groq_models()
    for m in [os.getenv("MODEL", "")] + PREFERRED_MODELS:
        if m and m in models and m not in exclude:
            return m
    rest = [m for m in models if m not in exclude]
    if not rest:
        raise RuntimeError("No usable Groq chat model found for this key")
    return rest[0]


def groq_chat(messages, temperature=0.3, max_tokens=300, timeout=12, json_mode=False):
    """Call Groq's OpenAI-compatible API directly with httpx. If the model is retired or
    unavailable, automatically switch to a model this key can use."""
    import httpx
    tried = []
    model = _MODEL_CACHE["name"] or os.getenv("MODEL") or MODEL
    for _ in range(3):
        body = {"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        r = httpx.post("https://api.groq.com/openai/v1/chat/completions", json=body, timeout=timeout,
                       headers={"Authorization": f"Bearer {groq_key()}"})
        if r.status_code == 200:
            _MODEL_CACHE["name"] = model
            msg = r.json()["choices"][0]["message"]
            text = msg.get("content") or ""
            return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
        err = r.text[:300]
        tried.append(model)
        model_problem = r.status_code in (400, 404) and ("model" in err.lower() or "decommission" in err.lower())
        if r.status_code == 401 or not model_problem:
            raise RuntimeError(f"Groq {r.status_code}: {err}")
        print(f"model {model} unavailable ({r.status_code}); picking another")
        model = _pick_model(exclude=tried)
    raise RuntimeError(f"Groq: no working model after trying {tried}")


SYSTEM = """Turn the user's spoken command (English/Hindi/Hinglish) into ONE JSON object. JSON only.
{"intent":"youtube","query":"..."} | {"intent":"stock","ticker":"YAHOO_TICKER","name":"..."} (NSE stocks end .NS)
{"intent":"search","query":"..."} | {"intent":"call","number":"..."} | {"intent":"whatsapp","text":"..."}
{"intent":"maps","query":"..."} | {"intent":"open_url","url":"https://..."}
{"intent":"shop","store":"flipkart|amazon|meesho|blinkit","query":"...","budget":number|null}
{"intent":"compare","query":"product","budget":number|null}  (user wants cheapest across apps)
{"intent":"food","app":"swiggy|zomato","query":"dish"} | {"intent":"cab","dest":"..."} | {"intent":"news"}
{"intent":"hotel","place":"...","budget":number|null}
{"intent":"clarify","question":"short question in the user's language","options":["up to 4 short answers"],"template":"the full request with {} where the answer goes"}
If the request is missing something essential (what, where, whom, which), use "clarify" instead of guessing.
{"intent":"chat","reply":"short spoken answer, max 2 sentences"}"""


def llm_parse(text):
    return json.loads(groq_chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}],
                                temperature=0, max_tokens=200, timeout=8, json_mode=True))


# ---------------- Data ----------------
STOCKS = {
    "reliance": ("RELIANCE.NS", "Reliance"), "tcs": ("TCS.NS", "TCS"), "infosys": ("INFY.NS", "Infosys"),
    "hdfc bank": ("HDFCBANK.NS", "HDFC Bank"), "hdfc": ("HDFCBANK.NS", "HDFC Bank"),
    "icici": ("ICICIBANK.NS", "ICICI Bank"), "sbi": ("SBIN.NS", "SBI"), "state bank": ("SBIN.NS", "SBI"),
    "tata motors": ("TATAMOTORS.NS", "Tata Motors"), "tata steel": ("TATASTEEL.NS", "Tata Steel"),
    "wipro": ("WIPRO.NS", "Wipro"), "itc": ("ITC.NS", "ITC"), "airtel": ("BHARTIARTL.NS", "Airtel"),
    "adani": ("ADANIENT.NS", "Adani Enterprises"), "zomato": ("ETERNAL.NS", "Zomato"),
    "eternal": ("ETERNAL.NS", "Eternal"), "paytm": ("PAYTM.NS", "Paytm"), "lic": ("LICI.NS", "LIC"),
    "maruti": ("MARUTI.NS", "Maruti"), "asian paints": ("ASIANPAINT.NS", "Asian Paints"),
    "nifty": ("^NSEI", "Nifty 50"), "sensex": ("^BSESN", "Sensex"),
    "apple": ("AAPL", "Apple"), "tesla": ("TSLA", "Tesla"), "google": ("GOOGL", "Google"),
    "alphabet": ("GOOGL", "Alphabet"), "microsoft": ("MSFT", "Microsoft"), "nvidia": ("NVDA", "Nvidia"),
    "amazon": ("AMZN", "Amazon"), "meta": ("META", "Meta"), "netflix": ("NFLX", "Netflix"),
    "bitcoin": ("BTC-USD", "Bitcoin"), "ethereum": ("ETH-USD", "Ethereum"),
}

APPS = {
    "youtube": "https://www.youtube.com", "instagram": "https://www.instagram.com",
    "insta": "https://www.instagram.com", "facebook": "https://www.facebook.com",
    "gmail": "https://mail.google.com", "mail": "https://mail.google.com",
    "spotify": "https://open.spotify.com", "twitter": "https://x.com", "linkedin": "https://www.linkedin.com",
    "amazon": "https://www.amazon.in", "flipkart": "https://www.flipkart.com",
    "netflix": "https://www.netflix.com", "chatgpt": "https://chatgpt.com", "claude": "https://claude.ai",
    "github": "https://github.com", "maps": "https://maps.google.com", "google": "https://www.google.com",
    "zomato": "https://www.zomato.com", "swiggy": "https://www.swiggy.com", "whatsapp": "https://wa.me/",
    "telegram": "https://t.me", "calendar": "https://calendar.google.com", "drive": "https://drive.google.com",
    "blinkit": "https://blinkit.com", "meesho": "https://www.meesho.com", "myntra": "https://www.myntra.com",
    "paytm": "https://paytm.com", "phonepe": "https://www.phonepe.com", "gpay": "https://pay.google.com",
    "google pay": "https://pay.google.com", "uber": "https://m.uber.com", "ola": "https://book.olacabs.com",
    "rapido": "https://www.rapido.bike", "irctc": "https://www.irctc.co.in", "snapchat": "https://www.snapchat.com",
    "play store": "https://play.google.com/store", "playstore": "https://play.google.com/store",
    "hotstar": "https://www.hotstar.com", "jiohotstar": "https://www.hotstar.com", "prime video": "https://www.primevideo.com",
    "x": "https://x.com", "threads": "https://www.threads.net", "pinterest": "https://www.pinterest.com",
}

# Netflix show pages. Netflix has no public API, so to add a show: open it on netflix.com
# and copy the number from the address bar (netflix.com/title/<number>).
NETFLIX_TITLES = {
    "stranger things": "80057281", "स्ट्रेंजर थिंग्स": "80057281", "स्ट्रेंजर थिंग": "80057281",
}

# Android package for each website -> Vaani opens the real installed app (falls back to the website)
PACKAGES = {
    "photos.google.com": "com.google.android.apps.photos",
    "zeptonow.com": "com.zeptoconsumerapp", "bigbasket.com": "com.bigbasket.mobileapp",
    "zee5.com": "com.graymatrix.did", "sonyliv.com": "com.sonyliv",
    "jiosaavn.com": "com.jio.media.jiobeats", "music.youtube.com": "com.google.android.apps.youtube.music",
    "youtube.com": "com.google.android.youtube", "instagram.com": "com.instagram.android",
    "facebook.com": "com.facebook.katana", "wa.me": "com.whatsapp", "swiggy.com": "in.swiggy.android",
    "zomato.com": "com.application.zomato", "blinkit.com": "com.grofers.customerapp",
    "flipkart.com": "com.flipkart.android", "amazon.in": "in.amazon.mShop.android.shopping",
    "meesho.com": "com.meesho.supply", "myntra.com": "com.myntra.android", "open.spotify.com": "com.spotify.music",
    "mail.google.com": "com.google.android.gm", "google.com/maps": "com.google.android.apps.maps",
    "maps.google.com": "com.google.android.apps.maps", "netflix.com": "com.netflix.mediaclient",
    "chatgpt.com": "com.openai.chatgpt", "claude.ai": "com.anthropic.claude", "t.me": "org.telegram.messenger",
    "linkedin.com": "com.linkedin.android", "x.com": "com.twitter.android", "m.uber.com": "com.ubercab",
    "book.olacabs.com": "com.olacabs.customer", "rapido.bike": "com.rapido.passenger", "paytm.com": "net.one97.paytm",
    "phonepe.com": "com.phonepe.app", "pay.google.com": "com.google.android.apps.nbu.paisa.user",
    "irctc.co.in": "cris.org.in.prs.ima", "snapchat.com": "com.snapchat.android", "play.google.com": "com.android.vending",
    "hotstar.com": "in.startv.hotstar", "primevideo.com": "com.amazon.avod.thirdpartyclient",
    "ig.me": "com.instagram.android", "threads.net": "com.instagram.barcelona", "pinterest.com": "com.pinterest", "perplexity.ai": "ai.perplexity.app.android",
    "gemini.google.com": "com.google.android.apps.bard", "news.google.com": "com.google.android.apps.magazines",
    "calendar.google.com": "com.google.android.calendar", "drive.google.com": "com.google.android.apps.docs",
    "translate.google.com": "com.google.android.apps.translate",
}


def android_link(url):
    """intent:// link that opens the installed Android app, or the website if the app isn't there."""
    if not url or not url.startswith("https://"):
        return None
    rest = url[len("https://"):]
    host_path = rest.replace("www.", "", 1)
    if host_path.startswith("open.spotify.com"):   # Spotify's app ignores web /search links -> use spotify: links
        m = re.match(r"open\.spotify\.com/search/(.+)", host_path)
        k = re.match(r"open\.spotify\.com/(track|album|artist|playlist|episode|show)/([A-Za-z0-9]+)", host_path)
        target = ("search:" + m.group(1)) if m else (f"{k.group(1)}:{k.group(2)}" if k else "home")
        return f"intent:{target}#Intent;scheme=spotify;package=com.spotify.music;S.browser_fallback_url={q(url, safe='')};end"
    pkg = next((p for k, p in sorted(PACKAGES.items(), key=lambda kv: -len(kv[0])) if host_path.startswith(k)), None)
    if not pkg:
        return None
    return f"intent://{rest}#Intent;scheme=https;package={pkg};S.browser_fallback_url={q(url, safe='')};end"

FILLER = r"\b(but|so|ok|okay|hey|hi|please|plz|can you|could you|i want to|i wanna|vaani|jarvis|agent|bhai|yaar|zara|na)\b"

# Hindi (Devanagari) -> roman keywords, so elderly users can speak pure Hindi (frontend lang "hi-IN")
HINDI = {
    "यूट्यूब": "youtube", "यू ट्यूब": "youtube", "चलाओ": "chalao", "चला दो": "chalao", "बजाओ": "bajao",
    "बजा दो": "bajao", "लगाओ": "lagao", "लगा दो": "lagao", "गाना": "gaana", "गाने": "gaana", "भजन": "bhajan",
    "वीडियो": "video", "व्हाट्सएप": "whatsapp", "व्हाट्सऐप": "whatsapp", "वॉट्सऐप": "whatsapp",
    "मैसेज": "message", "संदेश": "message", "भेजो": "bhejo", "भेज दो": "bhejo", "कि": "ki", "की": "ki",
    "कॉल": "call", "फोन": "phone", "फ़ोन": "phone", "करो": "karo", "शेयर": "share", "भाव": "bhav",
    "कीमत": "price", "दाम": "price", "रेट": "rate", "रास्ता": "rasta", "रास्ते": "rasta", "कैसे जाएं": "kaise jaye",
    "नक्शा": "map", "मैप": "map", "कहां है": "where is", "कहाँ है": "where is", "पास": "near me",
    "मौसम": "mausam", "बारिश": "baarish", "समय": "samay", "टाइम": "time", "कितने बजे": "kitne baje",
    "तारीख": "date", "आज कौन सा दिन": "what day", "खोलो": "kholo", "खोल दो": "kholo", "चालू करो": "chalu",
    "खोजो": "dhundo", "ढूंढो": "dhundo", "सर्च": "search", "नमस्ते": "namaste", "हेलो": "hello",
    "इंस्टाग्राम": "instagram", "फेसबुक": "facebook", "जीमेल": "gmail", "गूगल": "google",
    "रिलायंस": "reliance", "टाटा मोटर्स": "tata motors", "निफ्टी": "nifty", "सेंसेक्स": "sensex",
    "बिटकॉइन": "bitcoin", "एसबीआई": "sbi", "इंफोसिस": "infosys",
    "होटल": "hotel", "होटलों": "hotel", "कमरा": "room", "सस्ता": "cheap", "सस्ते": "cheap", "अच्छा": "best",
    "अच्छे": "best", "बढ़िया": "best", "तक": "under", "रुपये": " ", "रुपए": " ", "हज़ार": "hazar", "हजार": "hazar",
    "तनिश": "tanish", "नैतिक": "naitik", "मम्मी": "mummy", "पापा": "papa", "बेटे": "beta", "बेटा": "beta",
    "बेटी": "beti", "को": " ",
    "खरीदो": "buy", "खरीदना": "buy", "खरीदनी": "buy", "खरीद": "buy", "मंगाओ": "mangao", "मंगवाओ": "mangao",
    "ऑर्डर": "order", "आर्डर": "order", "फ्लिपकार्ट": "flipkart", "अमेज़न": "amazon", "अमेजन": "amazon",
    "मीशो": "meesho", "ब्लिंकिट": "blinkit", "खाना": "khana", "पिज़्ज़ा": "pizza", "पिज्जा": "pizza",
    "बिरयानी": "biryani", "बर्गर": "burger", "स्विगी": "swiggy", "ज़ोमैटो": "zomato", "जोमैटो": "zomato",
    "कैब": "cab", "टैक्सी": "taxi", "ऑटो": "auto", "उबर": "uber", "ओला": "ola", "ट्रेन": "train", "गाड़ी": "train",
    "खबर": "news", "खबरें": "news", "समाचार": "news", "न्यूज़": "news", "अनुवाद": "translate",
    "मिलेगा": "milega", "मिलेगी": "milegi", "सबसे": "sabse", "कहां": "kahan", "कहाँ": "kahan", "तुलना": "compare", "किसी भी": "any",
    "से": "se", "जाना": "jana", "दिखाओ": "dikhao", "दिखा दो": "dikhao", "बताओ": "batao", "बुलाओ": "bulao",
    "बुला दो": "bulao", "चाहिए": "chahiye", "करो": "karo", "मुझे": " ", "आज": "aaj", "की": "ki", "है": " ",
    "का": " ", "के": " ", "पर": " ", "में": " ", "मुझे": " ", "मेरे लिए": " ", "बताओ": " ", "है": " ",
}
# English words that Chrome (Hindi mode) writes in Devanagari
HINDI.update({
    "कोई": "koi", "अच्छी": "achhi", "अच्छा सा": "achha",
    "नेटफ्लिक्स": "netflix", "प्राइम": "prime", "हॉटस्टार": "hotstar", "ज़ी5": "zee5", "जी5": "zee5", "सोनी लिव": "sonyliv",
    "स्विगी": "swiggy", "ज़ेप्टो": "zepto", "जेप्टो": "zepto", "इंस्टामार्ट": "instamart", "बिगबास्केट": "bigbasket",
    "दिखाओ": "dikhao", "देखना": "dekhna", "दूध": "doodh", "आटा": "atta", "सब्ज़ी": "sabzi", "सब्जी": "sabzi",
    "जियोसावन": "jiosaavn", "जियो सावन": "jiosaavn", "सावन": "saavn", "यूट्यूब म्यूजिक": "youtube music",
    "सुनाओ": "sunao", "सुनो": "suno",
    "ओपन": "open", "प्ले": "play", "सॉन्ग": "song", "सोंग": "song", "सॉन्ग्स": "songs", "म्यूजिक": "music",
    "म्यूज़िक": "music", "सर्च": "search", "वेदर": "weather", "वैदर": "weather", "टेंपरेचर": "temperature",
    "टेम्परेचर": "temperature", "टाइम": "time", "डेट": "date", "प्राइस": "price", "स्टॉक": "stock",
    "स्टॉक्स": "stocks", "मार्केट": "market", "डायरेक्शन": "directions", "डायरेक्शंस": "directions",
    "नेविगेट": "navigate", "मैप्स": "maps", "सेंड": "send", "टेक्स्ट": "text", "डायल": "dial", "बुक": "book",
    "बाय": "buy", "शॉपिंग": "shopping", "चीप": "cheap", "चीपेस्ट": "cheapest", "बेस्ट": "best", "रूम": "room",
    "फूड": "food", "न्यूज": "news", "हेडलाइंस": "headlines", "ट्रांसलेट": "translate", "व्हाट्सप्प": "whatsapp",
    "वॉट्सएप": "whatsapp", "वॉट्सऐप": "whatsapp", "व्हाट्सअप": "whatsapp", "स्पॉटिफाई": "spotify",
    "कोई": "koi", "अच्छी": "achhi", "अच्छा सा": "achha",
    "नेटफ्लिक्स": "netflix", "अंडर": "under", "नियर": "near", "मी": "me", "ऑन": "on", "टू": "to", "इन": "in",
    "एंड": "and", "फ्रॉम": "from", "कंपेयर": "compare", "नंबर": "number", "प्लीज": "please", "प्लीज़": "please",
    "टुडे": "today", "व्हाट": "what", "व्हाट्स": "whats", "इज": "is", "द": "the", "ए": "a", "फॉर": "for",
    "टीसीएस": "tcs", "टेस्ला": "tesla", "एप्पल": "apple", "निफ्टी": "nifty", "इंफोसिस": "infosys",
    "पेटीएम": "paytm", "फोनपे": "phonepe", "फ़ोनपे": "phonepe", "गूगल पे": "gpay", "टेलीग्राम": "telegram",
    "स्नैपचैट": "snapchat", "लिंक्डइन": "linkedin", "मिंत्रा": "myntra", "हॉटस्टार": "hotstar", "रैपिडो": "rapido",
    "आईआरसीटीसी": "irctc", "ट्विटर": "twitter", "थ्रेड्स": "threads", "पिंटरेस्ट": "pinterest",
    "पीडीएफ": "pdf", "डॉक्यूमेंट": "document", "डॉक्युमेंट": "document", "फाइल": "file", "फ़ाइल": "file",
    "समझाओ": "samjhao", "समझाइए": "samjhao", "पढ़ो": "padho", "पढ़कर": "padho", "पढ़िए": "padho", "सारांश": "summary",
    "समराइज": "summarize", "समराइज़": "summarize", "डीएम": "dm", "रिपोर्ट": "report", "बिल": "bill",
    "चैटजीपीटी": "chatgpt", "चैट जीपीटी": "chatgpt", "चैट जी पी टी": "chatgpt", "जेमिनी": "gemini",
    "पर्प्लेक्सिटी": "perplexity", "क्लॉड": "claude", "पूछो": "pucho", "लिखो": "likho", "बनाओ": "banao", "और": "aur",
    "गैलरी": "gallery", "गैलेरी": "gallery", "फोटो": "photo", "फ़ोटो": "photo", "फोटोज": "photos", "तस्वीरें": "tasveeren",
    "तस्वीर": "tasveer", "मेरी": "meri", "मेरे": "mere", "दिखाओ": "dikhao", "देखनी": "dekhni",
    "ले चलो": "le chalo", "ले चल": "le chal", "पहुंचना": "pahunchna", "पहुँचना": "pahunchna", "पैदल": "paidal",
    "जाना": "jana", "कहां है": "kahan hai", "पास में": "paas", "आसपास": "nearby", "मेरे पास": "near me",
    "दवाई": "dawai", "दवाइयां": "dawai", "दवा": "dawa", "कुछ": "kuch", "बस": "bus", "फिल्म": "movie", "सिनेमा": "cinema", "राशन": "grocery", "सामान": "saman", "किसी को": "kisi ko",
    "रहने दो": "cancel", "छोड़ो": "cancel", "कैंसल": "cancel",
    "के लिए": "liye", "लिए": "liye", "शो": "show", "फाइंड": "find", "प्ले स्टोर": "play store", "कैमरा": "camera", "मूवी": "movie",
    "न्यूज़": "news", "होटल्स": "hotels", "फ्लाइट": "flight", "फ्लाइट्स": "flights", "टिकट": "ticket",
    "यूट्यूब": "youtube", "क्या": "kya", "कितना": "kitna", "चलाइए": "chalao", "बजाइए": "bajao", "खोलिए": "kholo",
    "चैट": "chat", "चेट": "chat", "चैटिंग": "chat", "नंबर": "number", "सेव": "save",
    "दिखाइए": "dikhao", "बताइए": "batao", "भेजिए": "bhejo", "लगाइए": "lagao", "करिए": "karo", "कीजिए": "karo",
})
DEV_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


def hindi_to_roman(t):
    t = t.translate(DEV_DIGITS)
    for k in sorted(HINDI, key=len, reverse=True):
        t = re.sub(r"(?<![\u0900-\u097F])" + re.escape(k) + r"(?![\u0900-\u097F])", " " + HINDI[k] + " ", t)
    return t


def norm(t):
    return re.sub(r"\s+", " ", hindi_to_roman(t).lower()).strip(" .?!,।")


def strip_words(t, words):
    t = re.sub(FILLER, " ", t)
    t = re.sub(r"\b(" + "|".join(words) + r")\b", " ", t)
    return re.sub(r"\s+", " ", t).strip(" .?!,")


def has(t, pattern):
    return re.search(pattern, t) is not None


# Numbers the user saved by voice live on THEIR phone (localStorage) and come with each request,
# so nothing personal ever sits in the public repo.
REQ_CONTACTS = contextvars.ContextVar("REQ_CONTACTS", default={})


def norm_number(s):
    d = re.sub(r"\D", "", (s or "").translate(DEV_DIGITS))
    if len(d) == 11 and d.startswith("0"):
        d = d[1:]
    if len(d) == 10:
        d = "91" + d
    return d if 11 <= len(d) <= 15 else ""


def all_contacts():
    c = {k: v for k, v in CONTACTS.items() if v}
    c.update({k.lower(): v for k, v in (REQ_CONTACTS.get() or {}).items() if v})
    return c


DEV_SOUNDS = dict(zip("कखगघचछजझटठडढणतथदधनपफबभमयरलवशषसहक़ख़ग़ज़ड़ढ़फ़ञङ",
    ["k","k","g","g","ch","ch","j","j","t","t","d","d","n","t","t","d","d","n","p","f","b","b","m","y","r","l","v",
     "sh","sh","s","h","k","k","g","z","r","r","f","n","n"]))


def sound(name):
    """Rough sound-key so 'तनिश' (Hindi mic) matches 'tanish' (English mic): consonants only."""
    n = "".join(DEV_SOUNDS.get(ch, ch) for ch in name.lower())
    n = n.replace("w", "v").replace("ph", "f").replace("z", "j").replace("sh", "s").replace("ch", "c").replace("kh", "k")
    return re.sub(r"[^a-z]|[aeiouh]", "", n)


def find_contact(t):
    names = sorted(set(CONTACTS) | set(INSTAGRAM) | set(all_contacts()), key=len, reverse=True)
    for name in names:
        if re.search(r"(?<![a-z\u0900-\u097F])" + re.escape(name) + r"(?![a-z\u0900-\u097F])", t):
            return name
    words = re.findall(r"[a-z\u0900-\u097F\u0900-\u097F]+", t)
    for name in names:                       # same name, other script / spelling
        k = sound(name)
        if len(k) >= 3 and any(w not in NAME_STOP and sound(w) == k for w in words):
            return name
    return None


NAME_STOP = set("""open kholo khol the a an on in to of with my me send karo kar mera meri mere uski uska ek new please and
saying message msg chat chats text whatsapp group app ko ki ka ke se par pe hai do de dena karna wala wali bhai
call phone number naam save add this that his her their whose kya aap""".split())
NAME = r"([a-z\u0900-\u097F]+)"


def guess_name(t):
    """Name of the person in 'open Tanish chat' / 'tanish ki chat kholo' / 'message Rahul' (even if never saved)."""
    who = find_contact(t)
    if who:
        return who
    for pat in [r"\b(?:chat|message|msg|text|whatsapp|call)\s+(?:with|to|of)?\s*" + NAME,
                NAME + r"\s+(?:ki|ka|ke|ko|se|ka whatsapp|ki whatsapp|on whatsapp)?\s*(?:whatsapp\s+)?(?:chat|message|msg)"]:
        for m in re.finditer(pat, t):
            n = m.group(1)
            if n not in NAME_STOP and len(n) > 1 and not n.isdigit():
                return n
    return None


# Words Chrome often mishears
MISHEAR = [(r"\b(what'?s ?app|what ?sap|whats ?up|what'?s up|watsapp|wats ?app|whatsap|vatsap|watsap)\b", "whatsapp"),
           (r"\b(spot ?if ?i|spot ?if ?y|spoti ?fy|spotty ?fi|spotify)\b", "spotify"),
           (r"\b(you ?tube|u ?tube)\b", "youtube"), (r"\binsta ?gram\b", "instagram"),
           (r"\b(net ?flix)\b", "netflix"), (r"\b(zoom ?ato|jo ?mato)\b", "zomato"), (r"\b(swiggi|sweaty)\b", "swiggy")]


def fix_mishear(t):
    for pat, good in MISHEAR:
        t = re.sub(pat, good, t)
    return t


BUDGET_RE = r"\b(?:under|below|within|upto|up to|budget|max|less than|around)\s*(?:rs\.?|₹)?\s*(\d[\d,]*)\s*(k|hazar|hazaar|thousand)?\b"


def parse_budget(t):
    m = re.search(BUDGET_RE, t) or re.search(r"\b(\d[\d,]*)\s*(k|hazar|hazaar|thousand)?\s*(?:rs|rupees|₹)?\s*(?:under|tak)\b", t)
    if not m:
        return None
    n = int(m.group(1).replace(",", ""))
    return n * 1000 if m.group(2) else n


def drop_budget(t):
    t = re.sub(BUDGET_RE, " ", t)
    return re.sub(r"\b\d[\d,]*\s*(k|hazar|hazaar|thousand)?\s*(?:rs|rupees|₹)?\s*(?:under|tak)\b", " ", t)


# ---------------- Rule-based brain (fast, offline, no key) ----------------
# ---------------- Two-way conversation: ask when something important is missing ----------------
CLARIFY = {
    "ticket": ("Ticket for what? Train, bus, flight or movie?", "किस चीज़ का टिकट? ट्रेन, बस, फ्लाइट या मूवी?",
               [("Train", "ट्रेन"), ("Bus", "बस"), ("Flight", "फ्लाइट"), ("Movie", "मूवी")], "{} ticket book karo"),
    "train": ("From where to where?", "कहां से कहां जाना है?", [], "train ticket {}"),
    "bus": ("From where to where?", "कहां से कहां जाना है?", [], "bus ticket {}"),
    "flight": ("From where to where?", "कहां से कहां जाना है?", [], "flight ticket {}"),
    "movie": ("Which movie, and in which city?", "कौन सी फिल्म, और किस शहर में?", [], "movie ticket {}"),
    "call": ("Whom should I call? Say a name or a number.", "किसको कॉल करूं? नाम या नंबर बोलिए।", [], "call {}"),
    "message": ("What should I write?", "क्या लिखूं?", [], "whatsapp message {who} saying {}"),
    "order": ("What would you like to order?", "क्या मंगाना है?",
              [("Food", "खाना"), ("Groceries", "राशन"), ("Medicine", "दवाई")], "order {}"),
    "play": ("Which song or video should I play?", "कौन सा गाना या वीडियो चलाऊं?",
             [("Bhajan", "भजन"), ("Old songs", "पुराने गाने"), ("News", "समाचार")], "play {} on youtube"),
    "maps": ("Where do you want to go?", "कहां जाना है?", [], "navigate to {}"),
    "cab": ("Where should the cab take you?", "कैब से कहां जाना है?", [], "book a cab to {}"),
    "hotel": ("In which city do you need a hotel?", "किस शहर में होटल चाहिए?", [], "hotel in {}"),
    "stock": ("Which company's share price?", "किस कंपनी का भाव बताऊं?",
              [("Reliance", "रिलायंस"), ("TCS", "टीसीएस"), ("Nifty", "निफ्टी")], "{} share price"),
    "unknown": ("Sorry, I didn't understand. What should I do?", "माफ़ कीजिए, मैं समझी नहीं। क्या करना है?",
                [("Play a bhajan", "भजन चलाओ"), ("Call family", "कॉल करो"), ("Today's news", "आज की खबरें")], "{}"),
}


def clarify(kind, **fill):
    q_en, q_hi, opts, template = CLARIFY[kind]
    for k, v in fill.items():
        template = template.replace("{" + k + "}", v)
    template = re.sub(r"\{(?!\})[a-z]+\}", "", template)
    return {"intent": "clarify", "kind": kind, "q_en": q_en, "q_hi": q_hi, "options": opts,
            "template": re.sub(r"\s+", " ", template).strip()}


# ================= Live lookups (song that actually plays, prices inside Vaani) =================
UA = {"User-Agent": "Mozilla/5.0 (Linux; Android 13; Pixel 7) AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/124.0 Mobile Safari/537.36", "Accept-Language": "en-IN,en;q=0.9,hi;q=0.8"}
GENRE = set("""hindi punjabi english bhojpuri tamil telugu marathi gujarati bengali haryanvi rajasthani old purane purana
new naye naya latest romantic sad party bhakti devotional lofi 90s 80s 70s retro workout happy dance sufi ghazal
trending top hit hits best love bollywood हिंदी हिन्दी पंजाबी अंग्रेजी भोजपुरी पुराने पुराना नए नया नई रोमांटिक भक्ति
दर्द भरे सैड पार्टी सूफी ग़ज़ल गजल लेटेस्ट ट्रेंडिंग""".split())
LATEST = r"\b(latest|newest|new|naya|naye|nayi|recent|abhi ka|aaj ka)\b"


def song_query(q_):
    """'hindi' -> 'hindi songs' (a language/genre alone is not a song name)."""
    words = q_.split()
    if words and all(w in GENRE for w in words):
        return q_ + (" गाने" if re.search(r"[\u0900-\u097F]", q_) else " songs")
    return q_


_SPOT = {"token": None, "exp": 0}


def _spotify_token():
    import time, httpx
    cid, sec = os.getenv("SPOTIFY_CLIENT_ID", "").strip(), os.getenv("SPOTIFY_CLIENT_SECRET", "").strip()
    if not (cid and sec):
        return None
    if _SPOT["token"] and _SPOT["exp"] > time.time() + 30:
        return _SPOT["token"]
    r = httpx.post("https://accounts.spotify.com/api/token", data={"grant_type": "client_credentials"},
                   auth=(cid, sec), timeout=5)
    r.raise_for_status()
    j = r.json()
    _SPOT.update(token=j["access_token"], exp=time.time() + j.get("expires_in", 3600))
    return _SPOT["token"]


def spotify_track(query):
    """(track_id, 'Song - Artist') for a spoken request, or None. Uses Spotify's API if keys are set,
    otherwise looks the song up on the web."""
    import httpx
    latest = has(query, LATEST)
    clean = re.sub(LATEST + r"|\b(song|songs|gaana|gana)\b", " ", query).strip()
    clean = re.sub(r"\s+", " ", clean)
    try:
        tok = _spotify_token()
        if tok:
            H = {"Authorization": f"Bearer {tok}"}
            api = "https://api.spotify.com/v1"
            if latest:
                a = httpx.get(f"{api}/search", params={"q": clean, "type": "artist", "limit": 1, "market": "IN"},
                              headers=H, timeout=5).json()["artists"]["items"]
                if a:
                    albums = httpx.get(f"{api}/artists/{a[0]['id']}/albums",
                                       params={"include_groups": "single,album", "market": "IN", "limit": 20},
                                       headers=H, timeout=5).json()["items"]
                    albums.sort(key=lambda x: x.get("release_date", ""), reverse=True)
                    if albums:
                        t = httpx.get(f"{api}/albums/{albums[0]['id']}/tracks", params={"limit": 1, "market": "IN"},
                                      headers=H, timeout=5).json()["items"][0]
                        return t["id"], f"{t['name']} - {a[0]['name']}"
            items = httpx.get(f"{api}/search", params={"q": clean or query, "type": "track", "limit": 1, "market": "IN"},
                              headers=H, timeout=5).json()["tracks"]["items"]
            if items:
                return items[0]["id"], f"{items[0]['name']} - {items[0]['artists'][0]['name']}"
    except Exception as e:
        print("spotify api failed:", e)
    try:   # no keys: find the track page with a web search
        r = httpx.get("https://html.duckduckgo.com/html/", params={"q": f"{clean or query} {'latest ' if latest else ''}site:open.spotify.com/track"},
                      headers=UA, timeout=5, follow_redirects=True)
        m = re.search(r"open\.spotify\.com(?:/intl-[a-z]+)?/track/([A-Za-z0-9]{22})", urllib.parse.unquote(r.text))
        if m:
            return m.group(1), None
    except Exception as e:
        print("spotify web lookup failed:", e)
    return None


def youtube_video(query, latest=False):
    """First video id for a search, so YouTube opens straight into playback."""
    import httpx
    try:
        params = {"search_query": query}
        if latest:
            params["sp"] = "CAI="   # sort by upload date
        r = httpx.get("https://www.youtube.com/results", params=params, headers=UA, timeout=5, follow_redirects=True)
        m = re.search(r'"videoId":"([\w-]{11})"', r.text)
        return m.group(1) if m else None
    except Exception as e:
        print("youtube lookup failed:", e)
        return None


def flipkart_prices(query, limit=4):
    """Top Flipkart results [(title, price, url)] read from the search page. Empty list if Flipkart blocks us."""
    import httpx
    try:
        r = httpx.get("https://www.flipkart.com/search", params={"q": query}, headers=UA, timeout=6, follow_redirects=True)
        html, out_, seen = r.text, [], set()
        for m in re.finditer(r'href="(/([a-z0-9-]+)/p/(itm[0-9a-zA-Z]+)[^"]*)"', html):
            path, slug, itm = m.groups()
            if itm in seen:
                continue
            p = re.search(r"₹\s?([\d,]{2,})", html[m.end():m.end() + 4000])
            if not p:
                continue
            seen.add(itm)
            title = slug.replace("-", " ").strip().title()[:70]
            out_.append({"title": title, "price": "₹" + p.group(1), "url": "https://www.flipkart.com" + path.replace("&amp;", "&")})
            if len(out_) >= limit:
                break
        return out_
    except Exception as e:
        print("flipkart lookup failed:", e)
        return []


# ================= Smart Scam & UPI Guardian =================
SCAM_RULES = [  # (pattern, weight, reason_en, reason_hi)
    (r"(ask|asked|asking|tell|give|send|share|provide|forward|maang|mang|manga|maangi|batao|bata do|bhejo|मांग|माँग|बता|भेज|दे दो).{0,25}\b(otp|pin|cvv)\b|\b(otp|pin|cvv)\b.{0,25}(maang|mang|manga|asked|bata do|batao|bhej do|मांग|माँग|बताओ|बता दो)|ओटीपी.{0,20}(मांग|माँग|बता)",
     45, "it asks for your OTP/PIN", "OTP या PIN माँगा जा रहा है"),
    (r"(bijli|बिजली|electricity|power|light|bill).{0,80}(cut|kat|disconnect|band|कट|काट|बंद)|(disconnect|कट).{0,60}(bijli|बिजली|electricity|power)",
     40, "Threatens to cut your electricity", "बिजली काटने की धमकी दी है"),
    (r"\b(otp|cvv|upi pin|atm pin|password)\b|ओटीपी|पिन बता", 35, "Asks for OTP or PIN", "OTP या PIN मांगा गया है"),
    (r"(kyc|केवाईसी|pan ?card|aadhaar|आधार|पैन).{0,60}(update|block|expire|suspend|link|band|बंद|अपडेट)", 35,
     "Asks you to update KYC/PAN", "KYC या PAN अपडेट के नाम पर डराया है"),
    (r"\.apk\b|install (this|the) app|anydesk|teamviewer|quick ?support|rustdesk|screen ?share", 45,
     "Asks you to install an app or share your screen", "कोई ऐप डलवाने या स्क्रीन दिखाने को कहा है"),
    (r"https?://|www\.|bit\.ly|tinyurl|\b[a-z0-9-]+\.(xyz|top|site|online|link|info|in)/|लिंक|\blink\b", 20,
     "Has a link to click", "इसमें लिंक है"),
    (r"\b(urgent|immediately|turant|tonight|within 24|24 ?hours?|aaj raat|last date|final notice)\b|तुरंत|आज रात|जल्दी", 15,
     "Rushes you to act fast", "जल्दी करने का दबाव है"),
    (r"\b(lottery|prize|you (have )?won|jeet|jeeta|kbc|inaam|reward|lucky draw|cashback|gift voucher)\b|लॉटरी|इनाम|जीत", 35,
     "Promises a prize or lottery", "इनाम या लॉटरी का लालच है"),
    (r"digital arrest|\b(cbi|customs|narcotics|crime branch|trai|cyber cell|arrest warrant|money laundering|drugs)\b|डिजिटल अरेस्ट|गिरफ्तार|पुलिस",
     45, "Pretends to be police/CBI (digital arrest)", "पुलिस या CBI बनकर डराया है (डिजिटल अरेस्ट)"),
    (r"\b(parcel|courier|fedex|dhl)\b.{0,80}\b(seized|caught|illegal|customs|drugs)\b", 30,
     "Fake parcel/customs story", "पार्सल पकड़े जाने की झूठी कहानी है"),
    (r"(account|khata|खाता|card|sim).{0,50}(block|band|suspend|freeze|deactivat|बंद|ब्लॉक)", 35,
     "Says your account/SIM will be blocked", "खाता या सिम बंद होने की धमकी है"),
    (r"\b(refund|collect request|receive money|paise (lene|milne) ke liye|scan .{0,20} to receive)\b|पैसे लेने के लिए", 35,
     "To receive money you never need a PIN", "पैसे लेने के लिए कभी PIN नहीं डालना पड़ता"),
    (r"\b(work from home|part ?time job|like (the )?videos|daily (earn|income)|double your money|guaranteed return|crypto|trading tips)\b",
     30, "Easy-money job or investment offer", "आसान कमाई या पैसा डबल करने का लालच है"),
    (r"(new number|naya number|नया नंबर|accident|hospital|अस्पताल).{0,80}(money|paise|पैसे|send|bhejo|भेजो)", 30,
     "Someone claiming to be family needs money", "कोई रिश्तेदार बनकर पैसे मांग रहा है"),
    (r"(processing|registration|verification) (fee|charge)|\bfee\b.{0,30}\b(claim|release)", 30,
     "Asks for a fee first", "पहले फीस मांगी गई है"),
    (r"don'?t tell (anyone|family)|kisi ko mat batana|किसी को मत", 25, "Tells you to keep it secret", "किसी को न बताने को कहा है"),
]
SAFE_HINTS = r"(do not|don'?t|never|pls do not|please do not) (share|disclose|tell)( (it|this|your otp|the otp|otp|this otp|your pin))?( with anyone| to anyone)?|किसी के साथ साझा न करें|किसी को न बताएं|किसी को ना बताएं"

ASK_TRIGGER = (r"\b(fraud|scam|dhokha|fake|farzi|asli|sahi hai kya|sach hai kya|link daba|link dabau|link khol|"
               r"otp maang|otp manga|digital arrest|kyc|lottery|bijli katne|bijli kat|account block|kya yeh sahi|"
               r"is this (real|safe|fraud|a scam)|check (this|the) (message|sms)|message check)\b"
               r"|धोखा|फर्जी|फ्रॉड|स्कैम|सही है क्या|असली है|लिंक दबा|ओटीपी मांग|बिजली कट|डिजिटल अरेस्ट")

SCAM_LLM = """You protect elderly Indians from phone/SMS fraud (electricity cut SMS, KYC, digital arrest, lottery, OTP, fake job,
UPI collect requests, relative-in-trouble). Judge the message or situation. Reply ONLY JSON:
{"verdict":"fraud"|"suspicious"|"safe","reason_en":"one short sentence","reason_hi":"one short Hindi sentence in Devanagari"}"""


def family_contact():
    c = all_contacts()
    for k in ["beta", "beti", "son", "daughter", "bete", "family", "papa", "mummy"]:
        if c.get(k):
            return k, c[k]
    return (next(iter(c.items())) if c else (None, None))


PROMO = (r"\b(offer|sale|\d+% ?off|discount|shop now|limited time|unsubscribe|t&c|tnc|coupon|free delivery|upto \d+%|"
         r"flat \d+%|best price|hurry|order now|new collection|recharge now|plan|data pack|loan approved|pre-approved)\b")


def scam_check(text, hi):
    """Verdict + evidence + one next step. Labels: likely scam / likely spam / no obvious warning signs / not enough information."""
    raw = (text or "").strip()
    low = raw.lower()
    probe = low + " " + norm(raw)
    genuine_warning = bool(re.search(SAFE_HINTS, probe, re.I))
    probe = re.sub(SAFE_HINTS, " ", probe, flags=re.I)   # "never share your OTP" is the bank's warning, not a request
    score, reasons, evidence, asks_otp = 0, [], [], False
    for pat, w, en, hn in SCAM_RULES:
        m = re.search(pat, probe, re.I)
        if not m:
            continue
        if w == 35 and "OTP" in en and genuine_warning and not re.search(r"https?://|bata do|batao|tell me|give me", probe):
            continue   # an ordinary OTP SMS that itself warns "never share"
        if w == 45 and "OTP" in en:
            asks_otp = True
        if w == 35 and "OTP" in en and asks_otp:
            continue   # already counted as an OTP request
        score += w
        reasons.append(hn if hi else en)
        ev = m.group(0).strip()[:40]
        if ev and ev not in evidence:
            evidence.append(ev)
    promo = bool(re.search(PROMO, probe, re.I))
    llm_reason = None
    if groq_key() and len(raw) > 15:
        try:
            j = json.loads(groq_chat([{"role": "system", "content": SCAM_LLM}, {"role": "user", "content": raw[:1500]}],
                                     temperature=0, max_tokens=120, timeout=7, json_mode=True))
            if j.get("verdict") == "fraud":
                score = max(score, 40)
            elif j.get("verdict") == "suspicious":
                score = max(score, 20)
            llm_reason = j.get("reason_hi" if hi else "reason_en")
            if llm_reason and j.get("verdict") != "safe" and llm_reason not in reasons:
                reasons.insert(0, llm_reason)
        except Exception as e:
            print("scam llm failed:", e)
    words = len(re.findall(r"\w+", raw))
    if score >= 20:
        level = "danger"
    elif promo:
        level = "caution"
    elif words < 6:
        level = "unknown"
    else:
        level = "safe"
    reasons = reasons[:4]
    who, num = family_contact()
    alert_txt = ("🚨 Vaani alert: mujhe yeh message/call aaya hai. Vaani ke hisaab se yeh fraud ho sakta hai. "
                 "Ek baar dekh lo, main kuch nahi dabaunga:\n\n" + raw[:400])
    alert_url = f"https://wa.me/{num}?text={q(alert_txt)}" if num else f"https://wa.me/?text={q(alert_txt)}"
    fam = (who or "").title() if who else ("परिवार" if hi else "family")
    V = {"danger": ("शायद धोखा (Likely scam)", "Likely scam"), "caution": ("शायद स्पैम / विज्ञापन (Likely spam)", "Likely spam"),
         "safe": ("कोई साफ़ खतरा नहीं दिखा", "No obvious warning signs"), "unknown": ("जानकारी काफ़ी नहीं", "Not enough information")}
    verdict = V[level][0 if hi else 1]
    if level == "danger":
        if asks_otp:
            lead = which(hi, "यह मैसेज आपका OTP माँग रहा है। किसी को OTP न दें। बैंक के अपने ऐप से जाँचें।",
                         "This message is asking for your OTP. Don't give your OTP to anyone. Check in your bank's own app.")
        else:
            lead = which(hi, "घबराइए मत। यह शायद धोखा है। " + (reasons[0] + "। " if reasons else "") + "कोई लिंक मत दबाइए, OTP या PIN मत बताइए, पैसे मत भेजिए।",
                         "Don't worry. This is likely a scam. " + (reasons[0] + ". " if reasons else "") + "Don't click links, don't share OTP or PIN, don't send money.")
        title = which(hi, "धोखा लग रहा है — कुछ मत दबाइए", "Looks like a scam. Don't tap anything.")
        nxt = which(hi, "मैसेज सबूत के लिए रखिए, भेजने वाले को ब्लॉक कीजिए, और 1930 या sancharsaathi.gov.in (चक्षु) पर रिपोर्ट कीजिए।",
                    "Keep the message as evidence, block the sender, and report it on 1930 or sancharsaathi.gov.in (Chakshu).")
        speak = lead + " " + which(hi, "नीचे बटन से घरवालों को बता दीजिए।", "Use the button below to tell your family.")
    elif level == "caution":
        title = which(hi, "यह विज्ञापन/स्पैम लगता है", "This looks like spam / an advert")
        nxt = which(hi, "ज़रूरत न हो तो आप चाहें तो इसे खुद डिलीट या ब्लॉक कर दें। लिंक दबाने से पहले घरवालों से पूछिए।",
                    "If you don't need it, you can delete or block it yourself. Ask family before tapping any link.")
        speak = which(hi, "यह शायद विज्ञापन या स्पैम है, धोखे के पक्के निशान नहीं दिखे। ", "This is likely spam or an advert, no clear signs of fraud. ") + nxt
    elif level == "unknown":
        title = which(hi, "पूरा मैसेज चाहिए", "I need the whole message")
        nxt = which(hi, "पूरा मैसेज Vaani को शेयर कीजिए, चिपकाइए, या पढ़कर सुनाइए।", "Share, paste or read out the whole message.")
        speak = which(hi, "इतने से पता नहीं चल रहा। ", "That's not enough to judge. ") + nxt
    else:
        title = which(hi, "धोखे के निशान नहीं दिखे", "No obvious warning signs")
        nxt = which(hi, "कुछ करने की ज़रूरत नहीं। फिर भी OTP या PIN कभी किसी को न बताएं।", "Nothing to do. Still, never share your OTP or PIN.")
        speak = which(hi, "इसमें धोखे के कोई साफ़ निशान नहीं दिखे। ", "I don't see clear signs of fraud. ") + nxt
    advice = [nxt]
    return {"intent": "scam", "speak": speak, "action": "none", "url": None, "app_url": None,
            "data": {"card": "scam", "level": level, "verdict": verdict, "title": title, "reasons": reasons, "evidence": evidence[:4],
                     "advice": advice, "message": raw[:500], "alert_url": alert_url, "alert_app_url": android_link(alert_url),
                     "alert_label": (f"{fam} को WhatsApp पर बताएं" if hi else f"Alert {fam} on WhatsApp")}}


UPI_APPS = {"gpay": ("Google Pay", "com.google.android.apps.nbu.paisa.user"), "phonepe": ("PhonePe", "com.phonepe.app"),
            "paytm": ("Paytm", "net.one97.paytm"), "bhim": ("BHIM", "in.org.npci.upiapp")}
PAY_VERB = (r"\b(pay|payment|bhej|bhejna|bhejne|bhejni|bhejo|bhejiye|transfer|send|de do|dena hai|upi|gpay|google pay|"
            r"phonepe|phone pe|paytm|bhim)\b|भेज|पेमेंट|ट्रांसफर")
NOT_PAY = r"\b(under|below|budget|price|kitne ka|kitna ka|sasta|tak ka|share|stock|bhav|rate|ticket|hotel)\b|तक का|कीमत|दाम"


def parse_amount(t):
    t = t.replace(",", "")
    m = re.search(r"(?:rs\.?|₹|inr)?\s*(\d+(?:\.\d+)?)\s*(k|hazar|hazaar|thousand|lakh|lac|हजार|हज़ार|लाख)?(?![a-z\u0900-\u097F])", t)
    if not m:
        return None
    n = float(m.group(1))
    mult = {"k": 1e3, "hazar": 1e3, "hazaar": 1e3, "thousand": 1e3, "हजार": 1e3, "हज़ार": 1e3, "lakh": 1e5, "lac": 1e5, "लाख": 1e5}
    n *= mult.get((m.group(2) or "").lower(), 1)
    return int(n) if n == int(n) else round(n, 2)


def parse_upi(raw):
    t = re.sub(r"\s*(at the rate|at ?the ?rate of|एट द रेट)\s*", "@", (raw or "").lower().translate(DEV_DIGITS))
    nt = norm(t)
    if not re.search(r"\d", nt) or not re.search(PAY_VERB, t + " " + nt) or re.search(NOT_PAY, nt):
        return None
    if not re.search(r"(rs\.?|₹|rupee|rupay|rupaye|rupiya|रुपये|रुपए|रुपया|paise|पैसे|\bpay\b|payment|upi|gpay|phonepe|paytm|transfer|ट्रांसफर|पेमेंट)", t + " " + nt):
        return None
    amt = parse_amount(nt)
    if not amt or amt <= 0:
        return None
    vpa = re.search(r"\b([a-z0-9.\-_]{2,})@([a-z]{2,})\b", t)
    app_ = next((k for k, pat in [("phonepe", r"phone ?pe|फोनपे|फोन पे"), ("paytm", r"paytm|पेटीएम"), ("bhim", r"\bbhim\b|भीम")] if re.search(pat, t)), "gpay")
    payee = None
    m = re.search(r"^(.*?)\s+(?:ko|को)(?=\s|$)", t) or re.search(r"^(.*?)\s+(?:ko|को)(?=\s|$)", nt)
    if m:
        payee = m.group(1)
    else:
        m = re.search(r"\bto\s+(.+?)(?:\s+(?:on|via|using|through|by)\b.*)?$", nt)
        payee = m.group(1) if m else None
    if payee:
        payee = re.sub(r"(rs\.?|₹)?\s*\d[\d.,]*\s*(k|hazar|thousand|lakh|rupees?|rupaye|rupay|rs)?", " ", payee)
        payee = strip_words(payee, ["pay", "send", "transfer", "please", "vaani", "mujhe", "main", "mai", "maine", "aaj", "abhi",
                                    "google", "gpay", "phonepe", "paytm", "upi", "se", "par", "pe", "ke", "liye", "rupees", "rupaye",
                                    "rupee", "payment", "karna", "karni", "hai", "the", "a", "money", "paise"]).strip()
        payee = re.sub(r"[a-z0-9.\-_]+@[a-z]+", "", payee).strip() or None
    if vpa and not payee:
        payee = vpa.group(1)
    return {"amount": amt, "payee": payee, "vpa": vpa.group(0) if vpa else None, "app": app_}


def fmt_inr(n):
    s = f"{int(n)}" if n == int(n) else f"{n:.2f}"
    whole, _, dec = s.partition(".")
    if len(whole) > 3:
        head, tail = whole[:-3], whole[-3:]
        head = re.sub(r"(\d)(?=(\d\d)+$)", r"\1,", head)
        whole = head + "," + tail
    return whole + ("." + dec if dec else "")


def upi_confirm(u, hi):
    amt, payee = u["amount"], (u.get("payee") or "")
    who = payee.title() if payee and payee.isascii() else payee
    who = who or ("इस व्यक्ति" if hi else "this person")
    app_name = UPI_APPS[u["app"]][0]
    big = amt >= 10000
    if hi:
        speak = (f"रुकिए। आप {who} को {fmt_inr(amt)} रुपये भेज रहे हैं। {fmt_inr(amt)}, {fmt_inr(amt * 10)} नहीं। "
                 + ("यह बड़ी रकम है, एक बार घरवालों से पूछ लीजिए। " if big else "")
                 + "सही है तो हाँ बोलिए।")
    else:
        speak = (f"Wait. You are sending {fmt_inr(amt)} rupees to {who}. {fmt_inr(amt)}, not {fmt_inr(amt * 10)}. "
                 + ("This is a big amount, please check with your family once. " if big else "")
                 + "Say yes if this is correct.")
    pend = "__upi|" + "|".join([str(amt), (payee or "").replace("|", " "), u.get("vpa") or "", u["app"]]) + "|{}"
    return {"intent": "clarify", "speak": speak, "action": "listen", "url": None, "app_url": None,
            "data": {"options": ["हाँ", "नहीं"] if hi else ["Yes", "No"], "pending": pend, "question": speak,
                     "card": "upi", "amount": fmt_inr(amt), "digits": len(str(int(amt))), "payee": who, "app": app_name,
                     "big": big, "tenx": fmt_inr(amt * 10)}}


def upi_go(amt, payee, vpa, app_, hi):
    name, pkg = UPI_APPS.get(app_, UPI_APPS["gpay"])
    if vpa:
        url = f"upi://pay?pa={q(vpa, safe='@')}&pn={q(payee or vpa)}&am={amt}&cu=INR"
        app_url = f"intent://pay?pa={q(vpa, safe='@')}&pn={q(payee or vpa)}&am={amt}&cu=INR#Intent;scheme=upi;end"
        speak = (f"ठीक है। {fmt_inr(amt)} रुपये भरकर पेमेंट ऐप खुल रहा है। PIN सिर्फ आप खुद डालिए, किसी को मत बताइए।" if hi else
                 f"Okay. Opening your payment app with {fmt_inr(amt)} rupees filled in. Enter your PIN yourself, never tell anyone.")
    else:
        url = f"https://play.google.com/store/apps/details?id={pkg}"
        app_url = f"intent:#Intent;package={pkg};S.browser_fallback_url={q(url, safe='')};end"
        speak = (f"ठीक है। {name} खोलिए और ध्यान से {fmt_inr(amt)} डालिए। PIN सिर्फ आप खुद डालिए, किसी को मत बताइए।" if hi else
                 f"Okay. Open {name} and carefully enter {fmt_inr(amt)}. Enter your PIN yourself, never tell anyone.")
    return {"intent": "upi", "speak": speak, "action": "open_url", "url": url, "app_url": app_url,
            "data": {"card": "upi_ok", "amount": fmt_inr(amt), "payee": payee, "app": name}}


# ---------------- Answers inside Vaani (no redirect) ----------------
QUESTION = (r"^(who|what|whats|what's|when|where|why|how|which|is|are|can|does|do|should|tell me|explain|meaning)\b|"
            r"\b(kya hai|kya hota|kaun hai|kaun tha|kaise|kyon|kyu|kab|kahan|kitna|kitne|matlab|batao|samjhao|bataiye)\b|"
            r"क्या है|क्या होता|कौन है|कैसे|क्यों|कब|कहां|कितना|मतलब|बताओ|समझाओ|\?$")


def inline_answer(text, hi):
    reply = groq_chat([{"role": "system", "content": ASK_SYSTEM + "\nAnswer the question directly and correctly in 2-3 short sentences."},
                       {"role": "user", "content": text}], temperature=0.3, max_tokens=200, timeout=10).strip()
    url = f"https://www.google.com/search?q={q(text)}"
    return {"intent": "answer", "speak": reply, "action": "none", "url": None, "app_url": None,
            "data": {"card": "answer", "question": text, "answer": reply, "more_url": url,
                     "more_label": "गूगल पर और देखें" if hi else "More on Google"}}


def price_card(product, hi):
    items = flipkart_prices(product)
    fk = f"https://www.flipkart.com/search?q={q(product)}"
    cmp_ = f"https://www.google.com/search?tbm=shop&q={q(product)}&tbs=p_ord:p"
    if items:
        low = items[0]["price"]
        speak = (f"फ्लिपकार्ट पर {product} लगभग {low} से मिल रहा है। नीचे दाम दिखा दिए हैं।" if hi else
                 f"On Flipkart, {product} starts around {low}. I've listed the prices below.")
    else:
        speak = (f"अभी दाम नहीं ला पाई। नीचे बटन से फ्लिपकार्ट पर देखिए।" if hi else
                 f"I couldn't load prices right now. Tap below to see them on Flipkart.")
    return {"intent": "prices", "speak": speak, "action": "none", "url": None, "app_url": None,
            "data": {"card": "prices", "product": product, "items": items, "open_url": fk, "open_app_url": android_link(fk),
                     "compare_url": cmp_, "label": "फ्लिपकार्ट पर खोलें" if hi else "Open on Flipkart",
                     "compare_label": "सभी दुकानों से तुलना" if hi else "Compare all stores"}}


def rule_parse(text):
    t = fix_mishear(norm(text))
    if not t:
        return None

    # "save Tanish number 9876543210" / "तनिश का नंबर 98765 43210 सेव करो"
    num = norm_number(t)
    if num and has(t, r"\b(save|add|sev|number|naam)\b"):
        m = re.search(r"\b(?:save|add|sev)?\s*" + NAME + r"\s+(?:ka|ki|ke|kaa)?\s*(?:mobile\s+)?number", t)
        who = find_contact(t) or (m.group(1) if m and m.group(1) not in NAME_STOP else None)
        if who:
            return {"intent": "save_contact", "to": who, "number": num}

    if has(t, r"^(cancel|stop|ruko|nahi|no)$"):
        return {"intent": "chat", "reply": "Okay, cancelled.", "reply_hi": "ठीक है, रहने दिया।"}

    # ---- Guardian: "bijli katne ka message aaya hai, link dabau kya?" ----
    if has(t, ASK_TRIGGER) or re.search(ASK_TRIGGER, text or ""):
        return {"intent": "scam_check", "text": text}


    # ---- prices inside Vaani: "iPhone 15 ka price kya hai" / "price of boAt earbuds on flipkart" ----
    if has(t, r"\b(price|prices|kitne ka|kitna ka|kitne ki|kitni ki|daam|dam|keemat|kimat|cost|rate)\b|कीमत|दाम") and \
            not has(t, r"\b(share|shares|stock|stocks|nifty|sensex|bhav|gold|silver|sona|chandi|petrol|diesel|bitcoin|crypto|"
                       r"ticket|tickets|hotel|hotels|flight|train|compare|cheapest|sabse)\b") and \
            not any(has(t, r"\b" + re.escape(k) + r"\b") for k in STOCKS):
        prod = strip_words(drop_budget(t), ["price", "prices", "of", "the", "a", "an", "on", "in", "at", "flipkart", "amazon",
                                            "kitne", "kitna", "kitni", "ka", "ki", "ke", "hai", "kya", "daam", "dam", "keemat",
                                            "kimat", "cost", "rate", "what", "whats", "what's", "is", "check", "tell", "me",
                                            "batao", "bataiye", "dikhao", "current", "today", "aaj", "abhi", "par", "pe", "for",
                                            "how", "much", "does", "it", "online"])
        if prod:
            return {"intent": "prices", "product": prod}

    # ---- tickets: train / bus / flight / movie (ask what kind, then the route) ----
    if has(t, r"\b(ticket|tickets|booking)\b") or (has(t, r"\b(book|bukk)\b") and
                                                      not has(t, r"\b(cab|taxi|uber|ola|rapido|auto|hotel|hotels|room)\b")):
        rest = strip_words(t, ["book", "booking", "ticket", "tickets", "karo", "kar", "do", "dena", "a", "an", "the",
                               "me", "mera", "mere", "liye", "for", "please", "chahiye", "ek", "one", "want", "i", "to",
                               "train", "trains", "rail", "irctc", "bus", "flight", "flights", "plane", "movie", "film",
                               "cinema", "ki", "ka", "ke", "kal", "aaj"])
        if has(t, r"\b(movie|film|cinema|picture)\b"):
            if not rest:
                return clarify("movie")
            return {"intent": "search", "query": f"{rest} movie tickets", "speak": f"Here are tickets for {rest}",
                    "speak_hi": "फिल्म के टिकट दिखा रही हूं"}
        if has(t, r"\b(flight|flights|plane|hawai|aeroplane)\b"):
            if not rest:
                return clarify("flight")
            return {"intent": "open_url", "url": "https://www.google.com/travel/flights?q=" + q("Flights " + rest.replace(" se ", " to ")),
                    "speak": "Here are the flights", "speak_hi": "फ्लाइट दिखा रही हूं"}
        if has(t, r"\b(bus|buses)\b"):
            if not rest:
                return clarify("bus")
            return {"intent": "search", "query": "bus tickets " + rest.replace(" se ", " to "),
                    "speak": "Here are the buses", "speak_hi": "बसें दिखा रही हूं"}
        if has(t, r"\b(train|trains|rail|irctc)\b"):
            if not rest:
                return clarify("train")
            return {"intent": "search", "query": "train tickets " + rest.replace(" se ", " to "),
                    "speak": "Here are the trains", "speak_hi": "ट्रेनें दिखा रही हूं"}
        return clarify("ticket")

    # ---- streaming apps: "play X on Netflix / Prime / Hotstar" (before shopping: "amazon prime") ----
    if has(t, r"\b(netflix|prime video|amazon prime|prime|hotstar|jiohotstar|disney|zee5|zee 5|sonyliv|sony liv|jiocinema)\b") and \
            not has(t, r"\b(prime minister|pm)\b"):
        app_ = ("netflix" if "netflix" in t else "prime" if "prime" in t else
                "hotstar" if ("hotstar" in t or "disney" in t or "jiocinema" in t) else "zee5" if "zee" in t else "sonyliv")
        title = strip_words(t, ["open", "netflix", "amazon", "prime", "video", "hotstar", "jiohotstar", "disney", "zee5",
                                "zee", "5", "sonyliv", "sony", "liv", "jiocinema", "on", "in", "pe", "par", "me", "mein",
                                "play", "watch", "dekho", "dekhna", "dikhao", "chalao", "lagao", "laga", "do", "karo", "kholo",
                                "khol", "start", "the", "a", "show", "movie", "series", "film", "app", "se", "hai", "mujhe",
                                "koi", "kuch", "achhi", "achha", "good", "some", "any", "new", "nayi"])
        return {"intent": "watch", "app": app_, "title": title}

    # ---- quick-commerce groceries: Zepto / Instamart / BigBasket / Blinkit ----
    if has(t, r"\b(zepto|instamart|bigbasket|big basket|blinkit)\b"):
        app_ = ("zepto" if "zepto" in t else "instamart" if "instamart" in t else
                "bigbasket" if "basket" in t else "blinkit")
        item = strip_words(drop_budget(t), ["open", "zepto", "instamart", "swiggy", "bigbasket", "big", "basket", "blinkit",
                                            "se", "pe", "par", "on", "from", "order", "mangao", "mangwao", "karo", "do",
                                            "buy", "kharido", "le", "aao", "kholo", "khol", "app", "me", "a", "the", "some",
                                            "kuch", "chahiye", "search"])
        return {"intent": "grocery", "app": app_, "query": item}

    # ---- food delivery ----
    if has(t, r"\b(swiggy|zomato|khana|pizza|biryani|burger|food|dosa|momos|paneer|thali)\b") and \
            has(t, r"\b(order|mangao|swiggy|zomato|khana|food|deliver|delivery|want|chahiye|khana)\b"):
        app_ = "zomato" if "zomato" in t else "swiggy"
        dish = strip_words(t, ["order", "mangao", "swiggy", "zomato", "food", "from", "on", "se", "a", "some",
                               "deliver", "delivery", "i", "want", "chahiye", "karo", "do", "me", "for", "khana", "open", "kholo", "pe", "par",
                               "khol", "launch", "start", "app"])
        return {"intent": "food", "app": app_, "query": dish}

    # ---- price comparison across stores (before plain shopping) ----
    if has(t, r"\b(compare|comparison|cheapest|lowest price|best price|best deal|sabse cheap|sabse sasta|kahan cheap|kahan sasta|any app|kisi bhi app|which app|price compare)\b") or \
            (has(t, r"\b(cheap|sasta)\b") and has(t, r"\b(buy|order|mangao|kharidna|any|kahan|sabse)\b") and
             not has(t, r"\b(flipkart|amazon|meesho|blinkit|hotel|hotels)\b")):
        budget = parse_budget(t)
        item = strip_words(drop_budget(t), ["compare", "comparison", "cheapest", "lowest", "best", "price", "deal",
                                            "cheap", "sasta", "sabse", "kahan", "any", "app", "apps", "which",
                                            "kisi", "bhi", "from", "on", "se", "buy", "order", "mangao", "kharidna",
                                            "hai", "i", "want", "to", "chahiye", "find", "me", "the", "a", "an",
                                            "and", "between", "flipkart", "amazon", "dikhao", "batao", "karo", "milega",
                                            "where", "is", "of", "for", "in", "par", "pe", "whichever", "whatever", "store", "stores",
                                            "site", "website", "milega", "milegi", "get", "can", "i", "will", "be"])
        return {"intent": "compare", "query": item, "budget": budget}

    # ---- groceries / medicine (answers to "what to order?") ----
    if has(t, r"\b(grocery|groceries|saman|ration)\b"):
        item = strip_words(t, ["order", "grocery", "groceries", "saman", "ration", "mangao", "karo", "buy", "the", "some"])
        return {"intent": "shop", "store": "blinkit", "query": item or "groceries", "budget": None}
    if has(t, r"\b(medicine|medicines|dawai|dawa|tablet)\b") and has(t, r"\b(order|mangao|buy|kharid)\w*"):
        item = strip_words(t, ["order", "medicine", "medicines", "dawai", "dawa", "mangao", "karo", "buy", "the"])
        return {"intent": "open_url", "url": "https://www.1mg.com/search/all?name=" + q(item or "medicine"),
                "speak": "Opening the medicine store. Please check with your doctor before buying.",
                "speak_hi": "दवाई की दुकान खोल रही हूं। खरीदने से पहले डॉक्टर से पूछ लीजिए।"}

    # ---- shopping ----
    if has(t, r"\b(flipkart|amazon|meesho|blinkit|buy|order|mangao|shopping|kharidna)\b"):
        store = next((x for x in ["amazon", "meesho", "blinkit", "flipkart"] if x in t), "flipkart")
        budget = parse_budget(t)
        item = drop_budget(t)
        item = strip_words(item, ["search", "find", "show", "me", "on", "from", "in", "se", "pe", "par", "buy",
                                  "order", "mangao", "shopping", "a", "an", "the", "for", "under", "below",
                                  "within", "rs", "rupees", "flipkart", "amazon", "meesho", "blinkit", "open",
                                  "karo", "do", "kharidna", "hai", "i", "want", "to", "chahiye", "good", "best", "cheap", "dikhao",
                                  "batao", "kuch", "please", "kholo", "khol", "launch", "start", "app"])
        if not item and not has(t, r"\b(flipkart|amazon|meesho|blinkit)\b"):
            return clarify("order")
        return {"intent": "shop", "store": store, "query": item, "budget": budget}

    # ---- cab ----
    if has(t, r"\b(cab|taxi|uber|ola|rapido|auto)\b"):
        dest = strip_words(t, ["book", "a", "an", "cab", "taxi", "uber", "ola", "rapido", "auto", "to", "for",
                               "me", "karo", "bulao", "jana", "se", "tak", "le", "chalo", "get", "under", "do", "mere", "liye", "ke",
                               "open", "kholo", "khol", "launch", "start", "app"])
        if not dest and not has(t, r"\b(open|kholo|khol)\b"):
            return clarify("cab")
        return {"intent": "cab", "dest": dest}

    # ---- trains ----
    if has(t, r"\b(train|trains|irctc)\b"):
        route = strip_words(t, ["show", "find", "book", "train", "trains", "irctc", "ticket", "batao", "dikhao", "ki",
                                "kab", "hai", "jana"])
        if not route:
            return clarify("train")
        route = re.sub(r"^se\s+", "to ", route.replace(" se ", " to "))
        return {"intent": "search", "query": "trains " + route, "speak": "Here are the trains",
                "speak_hi": "ट्रेनें दिखा रही हूं"}

    # ---- news ----
    if has(t, r"\b(news|headlines|khabar)\b"):
        return {"intent": "news"}

    # ---- translate ----
    if has(t, r"\b(translate|anuvad)\b"):
        return {"intent": "open_url", "url": "https://translate.google.com/?sl=auto&tl=hi&text=" +
                q(strip_words(t, ["translate", "anuvad", "to", "in", "hindi", "english", "karo"])),
                "speak": "Opening translator"}

    # hotels in a budget (before stocks: "rate"/"price" words)
    if has(t, r"\b(hotel|hotels|room|rooms|stay|lodge|resort|homestay|oyo)\b"):
        budget = parse_budget(t)
        place = drop_budget(t)
        place = strip_words(place, ["find", "show", "me", "a", "the", "best", "good", "cheap", "budget", "hotel",
                                    "hotels", "room", "rooms", "stay", "lodge", "resort", "homestay", "oyo", "in",
                                    "at", "near", "under", "below", "within", "rs", "rupees", "per", "night",
                                    "for", "book", "batao", "dikhao", "dhundo", "chahiye", "mein", "me", "ka",
                                    "ke", "ki", "of", "around", "search", "price", "rate", "to", "upto", "up", "with"])
        if not place and not has(t, r"\b(near me|nearby|paas)\b"):
            return clarify("hotel")
        return {"intent": "hotel", "place": place, "budget": budget}

    # ---- PDF / document: ask the user to pick the file (before AI apps: "summarize this pdf in chatgpt") ----
    if has(t, r"\b(pdf|document|documents|file|report|bill|letter)\b") and \
            has(t, r"\b(summar\w*|samjhao|padho|read|explain|summary|solution|solve|check|batao|kya likha|meaning)\b"):
        return {"intent": "pick_file"}

    # ---- AI apps: "open chatgpt and write a leave letter" (first: the prompt can contain any word) ----
    m = re.search(r"\b(chat ?gpt|chatgpt|claude|perplexity|gemini)\b", t)
    if m:
        bot = m.group(1).replace(" ", "")
        prompt = text.strip()
        # cut everything up to the app name + joining words, keep the user's own words for the prompt
        cut = re.split(r"chat ?gpt|चैट ?जी ?पी ?टी|चैटजीपीटी|claude|क्लॉड|perplexity|gemini|जेमिनी", prompt, maxsplit=1, flags=re.I)
        prompt = cut[1] if len(cut) > 1 else ""
        filler = {"open", "kholo", "खोलो", "खोलिए", "par", "pe", "पर", "पे", "me", "में", "se", "से", "and", "aur",
                  "और", "then", "ask", "pucho", "पूछो", "to", "ko", "को", "ki", "कि", "on", "in", "please", "karo", "करो"}
        words = re.sub(r"[,:]", " ", prompt).split()
        while words and words[0].lower() in filler:
            words.pop(0)
        while words and words[-1].lower() in {"kholo", "खोलो", "खोलिए", "pucho", "पूछो", "open"}:
            words.pop()
        prompt = " ".join(words).strip(" .")
        return {"intent": "ai_app", "bot": bot, "prompt": prompt}

    # time / date
    if has(t, r"\b(time|kitne baje|kya time|samay)\b") and not has(t, r"\b(timer|times of)\b"):
        return {"intent": "chat", "reply": "It's " + datetime.now(IST).strftime("%I:%M %p").lstrip("0")}
    if has(t, r"\b(date|aaj kya din|today's date|what day)\b"):
        return {"intent": "chat", "reply": "Today is " + datetime.now(IST).strftime("%A, %d %B %Y")}

    # stocks
    stocky = has(t, r"\b(stock|stocks|share|shares|share price|price|bhav|trading|market|rate)\b")
    for key in sorted(STOCKS, key=len, reverse=True):
        if has(t, r"\b" + re.escape(key) + r"\b") and (stocky or key in ("nifty", "sensex", "bitcoin", "ethereum")):
            tick, name = STOCKS[key]
            return {"intent": "stock", "ticker": tick, "name": name}
    if has(t, r"\b(stock|share price|share ka|bhav)\b"):
        name = strip_words(t, ["what", "what's", "whats", "is", "the", "of", "stock", "share", "price",
                               "today", "current", "check", "tell", "me", "ka", "kya", "hai", "bhav"])
        if not name:
            return clarify("stock")
        return {"intent": "search", "query": f"{name} share price", "speak": f"Checking {name} share price"}

    # ---- music apps: "play X on spotify" goes to that app, not YouTube ----
    if has(t, r"\b(spotify|jiosaavn|saavn|youtube music|yt music)\b"):
        app_ = "spotify" if "spotify" in t else ("saavn" if "saavn" in t else "ytmusic")
        song = strip_words(t, ["open", "spotify", "jiosaavn", "saavn", "youtube music", "yt music", "on", "in", "and",
                               "play", "search", "for", "bajao", "chalao", "laga", "lagao", "do", "kholo", "khol", "pe",
                               "par", "me", "mein", "start", "launch", "go", "to", "some", "a", "the", "gaana", "gana",
                               "song", "songs", "karo", "music", "app", "se", "suno", "sunao"])
        return {"intent": "music", "app": app_, "query": song_query(song)}

    # youtube / music
    if has(t, r"\b(youtube|yt)\b") or has(t, r"^(play|laga)\b") or has(t, r"\b(bajao|chalao|lagao)\b") or has(t, r"\b(song|songs|gaana|gana|music|video|bhajan)\b"):
        query = strip_words(t, ["open", "youtube", "yt", "on", "in", "and", "play", "search", "for",
                                "bajao", "chalao", "laga", "lagao", "do", "kholo", "pe", "par", "me", "mein",
                                "start", "launch", "go", "to", "some", "a", "gaana", "gana", "song", "karo", "video", "music"])
        if not query and not has(t, r"\b(open|kholo|khol|youtube|yt)\b"):
            return clarify("play")
        return {"intent": "youtube", "query": song_query(query)}

    # ---- Instagram DM ----
    if has(t, r"\b(instagram|insta|ig)\b") and has(t, r"\b(message|msg|dm|bhejo|chat|text|send|baat)\b"):
        who = next((n for n in sorted(INSTAGRAM, key=len, reverse=True) if has(t, r"\b" + re.escape(n) + r"\b")), None) \
            or find_contact(t)
        m = re.search(r"\b(saying|that|ki|bolo|likho)\b(.*)$", t)
        return {"intent": "ig_dm", "to": who, "text": m.group(2).strip() if m else ""}

    # "open Tanish chat" / "tanish ki chat kholo" (WhatsApp is the default chat app)
    if has(t, r"\bchat\b") and not has(t, r"\b(instagram|insta|chatgpt|gpt|claude|gemini|ai)\b"):
        who = guess_name(t)
        if who:
            m = re.search(r"\b(saying|that|bolo|likho)\b(.*)$", t)
            return {"intent": "whatsapp", "text": m.group(2).strip() if m else "", "to": who}

    # instagram DM (before whatsapp: both use "message")
    if has(t, r"\b(instagram|insta)\b") and has(t, r"\b(message|msg|dm|text|bhejo|send|chat|reply)\b"):
        who = find_contact(t)
        m = re.search(r"\b(saying|that|ki|bolo|likho|:)\b(.*)$", t)
        body = m.group(2).strip() if m else ""
        return {"intent": "ig_dm", "to": who, "text": body}

    # whatsapp / message
    if has(t, r"\b(whatsapp|message|msg|text|bhejo)\b"):
        who = guess_name(t)
        m = re.search(r"\b(saying|that|ki|bolo|likho|:)\b(.*)$", t)
        body = m.group(2).strip() if m else strip_words(t, ["send", "a", "message", "msg", "on", "whatsapp",
                                                            "open", "to", "bhejo", "kholo", "text", "karo",
                                                            who or "zzz"])
        if not body and not has(t, r"\b(open|kholo|khol)\b"):
            return clarify("message", who=("to " + who) if who else "")
        return {"intent": "whatsapp", "text": body, "to": who}

    # call
    if has(t, r"\b(call|dial|phone|ring)\b"):
        digits = re.sub(r"\D", "", t)
        who = find_contact(t) or (guess_name(t) if len(digits) < 5 else None)
        if len(digits) < 5 and who:
            return {"intent": "call", "number": all_contacts().get(who, ""), "to": who}
        if len(digits) < 5:
            return clarify("call")
        return {"intent": "call", "number": digits}

    # maps: "I want to go to Raipur" -> live navigation from current location; "petrol pump near me" -> search
    nav = has(t, r"\b(go to|want to go|jana|jaana|jaana hai|le chalo|le chal|navigate|navigation|direction|directions|"
                 r"route|rasta|raasta|kaise jaye|kaise jau|pahunchna|pahuchna|take me|reach)\b")
    place_q = has(t, r"\b(near me|nearby|paas|where is|kahan hai|kaha hai|map|maps)\b")
    if nav or place_q:
        mode = ("walking" if has(t, r"\b(walk|walking|paidal|pedal)\b") else
                "transit" if has(t, r"\b(bus se|transit|metro)\b") else
                "two-wheeler" if has(t, r"\b(bike|scooty|scooter)\b") else "driving")
        dest = strip_words(t, ["open", "google", "maps", "map", "i", "want", "to", "go", "take", "me", "mujhe", "jana",
                               "jaana", "hai", "se", "tak", "kaise", "jaye", "jau", "rasta", "raasta", "batao", "dikhao",
                               "le", "chalo", "chal", "navigate", "navigation", "directions", "direction", "route", "the",
                               "please", "kholo", "khol", "aur", "and", "start", "karo", "ka", "ke", "ki", "pahunchna",
                               "pahuchna", "how", "reach", "show", "get", "give", "on", "in", "for", "find", "search",
                               "walk", "walking", "paidal", "bike", "scooty", "scooter", "metro", "transit", "by", "car",
                               "where", "is", "kahan", "kaha", "near", "nearby", "paas", "mere", "hum", "ko", "a", "chahiye"])
        dest = re.sub(r"\bbus$", "", dest).strip()
        if has(t, r"\b(near me|nearby|paas|where is|kahan hai|kaha hai)\b") and not nav:
            if not dest:
                return clarify("maps")
            return {"intent": "maps", "query": dest + (" near me" if has(t, r"\b(near me|nearby|paas)\b") else "")}
        if not dest:
            if has(t, r"\b(open|kholo|khol)\b"):
                return {"intent": "open_url", "url": "https://maps.google.com", "speak": "Opening Maps",
                        "speak_hi": "मैप खोल रही हूं"}
            return clarify("maps")
        return {"intent": "navigate", "dest": dest, "mode": mode}

    # weather
    if has(t, r"\b(weather|mausam|temperature|rain|baarish)\b"):
        return {"intent": "search", "query": strip_words(t, ["what's", "whats", "what", "is", "the", "tell", "me"]),
                "speak": "Here's the weather", "speak_hi": "मौसम दिखा रही हूं"}

    # explicit search
    if has(t, r"^(search|google|find|look up|search for)\b") or has(t, r"\b(search karo|dhundo|google par|google pe|google on)\b"):
        return {"intent": "search", "query": strip_words(t, ["search", "for", "google", "find", "look", "up",
                                                             "karo", "dhundo", "on", "par", "pe", "kya", "hai"])}

    # ---- photos / gallery -> Google Photos (each brand's own Gallery app has no web link) ----
    if has(t, r"\b(gallery|galary|photos|photo|pictures|tasveer|tasveeren)\b") and \
            has(t, r"\b(open|kholo|khol|dikhao|show|dekhna|dekhni|dekho|chalu|meri|mere|my)\b"):
        return {"intent": "open_url", "url": "https://photos.google.com", "speak": "Opening your photos",
                "speak_hi": "आपकी फोटो खोल रही हूं"}

    # open an app/site
    for name in sorted(APPS, key=len, reverse=True):
        if has(t, r"\b" + re.escape(name) + r"\b") and has(t, r"\b(open|kholo|khol|launch|start|go to|chalu)\b|^" + re.escape(name)):
            return {"intent": "open_url", "url": APPS[name], "speak": f"Opening {name.title()}",
                    "speak_hi": f"{name.title()} खोल रही हूं"}
    m = re.search(r"\b(?:open|go to|kholo)\s+([a-z0-9-]+)\b", t)
    if m:
        site = m.group(1)
        return {"intent": "open_url", "url": f"https://www.{site}.com", "speak": f"Opening {site.title()}"}

    # greetings
    if has(t, r"^(hello|hi|hey|namaste|hii+)\b"):
        return {"intent": "chat", "reply": "Hi, I am Vaani. Tell me what to do. Open YouTube, check a stock, or send a WhatsApp message."}

    return None


# ---------------- Actions ----------------
def fetch_price(ticker):
    import yfinance as yf
    fi = yf.Ticker(ticker).fast_info
    return float(fi["last_price"]), (fi.get("currency") or "")


def out(intent, speak, url=None, data=None):
    return {"intent": intent, "speak": speak, "action": "open_url" if url else "none", "url": url,
            "app_url": android_link(url), "data": data}


def execute(p, raw_text, lang=None):
    # answer in the language the user picked with the हि · EN switch (else: the script they spoke in)
    hi = (lang == "hi") if lang in ("hi", "en") else re.search(r"[\u0900-\u097F]", raw_text) is not None

    def T(en, hin):
        return hin if hi else en

    i = p.get("intent", "chat")

    if i == "youtube":
        query = (p.get("query") or "").strip()
        url = f"https://www.youtube.com/results?search_query={q(query)}" if query else "https://www.youtube.com"
        wants_search = p.get("_search") or re.search(r"\b(search|dhundo|dhoondo|khojo|find|results|list)\b|ढूंढ|ढूँढ|खोज|सर्च", raw_text.lower() + " " + norm(raw_text))
        if query:
            try:
                vids = pool.submit(youtube_list, query, has(query, LATEST)).result(timeout=6)
            except Exception:
                vids = []
            yt = {"q": query, "ids": [v[0] for v in vids], "titles": [v[1] for v in vids]}
            if wants_search:   # "search Kishore Kumar songs" -> those exact search results
                return out(i, T(f"Here are YouTube results for {query}", f"यूट्यूब पर '{query}' के नतीजे दिखा रही हूं"), url, data={"_yt": yt})
            if vids:   # "play ..." -> open the first video so it starts playing
                return out(i, T(f"Playing {query} on YouTube", "यूट्यूब पर चला रही हूं"), f"https://www.youtube.com/watch?v={vids[0][0]}", data={"_yt": yt})
            return out(i, T(f"Playing {query} on YouTube", "यूट्यूब पर चला रही हूं"), url, data={"_yt": yt})
        return out(i, T(f"Playing {query} on YouTube", "यूट्यूब पर चला रही हूं") if query else T("Opening YouTube", "यूट्यूब खोल रही हूं"), url)

    if i == "stock":
        tick, name = p.get("ticker", ""), p.get("name") or p.get("ticker", "")
        try:
            price, cur = pool.submit(fetch_price, tick).result(timeout=7)
            unit = {"INR": "rupees", "USD": "dollars"}.get(cur, cur)
            return out(i, T(f"{name} is at {price:,.2f} {unit}", f"{name} का भाव {price:,.2f} {unit} है"), data={"ticker": tick, "price": price, "currency": cur})
        except Exception as e:
            print("stock fetch failed:", tick, e)
            return out(i, T(f"Here's the live {name} price", f"{name} का भाव दिखा रही हूं"),
                       f"https://www.google.com/search?q={q(name + (' price' if '-' in tick or '^' in tick else ' share price'))}")

    if i == "scam_check":
        return scam_check(p.get("text") or raw_text, hi)

    if i == "upi":
        return upi_confirm(p["u"], hi)

    if i == "prices":
        return price_card(p["product"], hi)

    if i == "search":
        query = p.get("query") or raw_text
        return out(i, T(p.get("speak") or f"Searching {query}", p.get("speak_hi") or "ढूंढ रही हूं"), f"https://www.google.com/search?q={q(query)}")

    if i == "clarify":
        use_hi = hi or p.get("_lang") == "hi"
        question = p.get("question") or (p.get("q_hi") if use_hi else p.get("q_en")) or "What exactly should I do?"
        opts = [(o[1] if use_hi else o[0]) if isinstance(o, (list, tuple)) else str(o) for o in (p.get("options") or [])]
        if p.get("kind") == "call":
            opts = [n.title() for n, num in CONTACTS.items() if num][:4]
        template = p.get("template") or "{}"
        if "{}" not in template:
            template = template + " {}"
        return {"intent": "clarify", "speak": question, "action": "listen", "url": None, "app_url": None,
                "data": {"options": opts[:4], "pending": template, "question": question}}

    if i == "pick_file":
        return {"intent": "pick_file", "speak": T("Choose the PDF and I'll explain it", "PDF चुनिए, मैं पढ़कर समझाऊंगी"),
                "action": "pick_file", "url": None, "app_url": None, "data": None}

    if i == "ig_dm":
        who, text = p.get("to"), p.get("text", "")
        handle = INSTAGRAM.get(who or "", "")
        hi_names = {"tanish": "तनिश", "naitik": "नैतिक", "mummy": "मम्मी", "papa": "पापा", "beta": "बेटे", "beti": "बेटी"}
        name = ((hi_names.get(who) if hi else None) or who.title()) if who else ""
        url = f"https://ig.me/m/{handle}" if handle else "https://www.instagram.com/direct/inbox/"
        if handle:
            en = f"Opening {name}'s Instagram chat." + (" Your message is copied, just paste and send." if text else "")
            hin = f"इंस्टाग्राम पर {name} की चैट खोल रही हूं।" + (" मैसेज कॉपी हो गया है, बस पेस्ट करके भेजिए।" if text else "")
        else:
            en = (f"{name}'s Instagram isn't saved, opening your messages." if name else "Opening Instagram messages.") + \
                 (" Your message is copied." if text else "")
            hin = (f"{name} का इंस्टाग्राम सेव नहीं है, आपके मैसेज खोल रही हूं।" if name else "इंस्टाग्राम मैसेज खोल रही हूं।") + \
                  (" मैसेज कॉपी हो गया है।" if text else "")
        return out(i, T(en, hin), url, data={"copy": text} if text else None)

    if i == "ai_app":
        bot, prompt = p.get("bot", "chatgpt"), (p.get("prompt") or "").strip()
        base = {"chatgpt": "https://chatgpt.com/?q=", "claude": "https://claude.ai/new?q=",
                "perplexity": "https://www.perplexity.ai/search?q=", "gemini": "https://gemini.google.com/app?q="}[bot]
        name = {"chatgpt": "ChatGPT", "claude": "Claude", "perplexity": "Perplexity", "gemini": "Gemini"}[bot]
        url = base + q(prompt) if prompt else base.split("?")[0]
        if prompt:
            return out(i, T(f"Asking {name}: {prompt}", f"{name} से पूछ रही हूं"), url)
        return out(i, T(f"Opening {name}", f"{name} खोल रही हूं"), url)

    if i == "ig_dm":
        who = p.get("to")
        user = INSTAGRAM.get(who or "", "")
        name = (who or "").title()
        if hi and who:
            name = {"tanish": "तनिश", "naitik": "नैतिक"}.get(who, name)
        extra_en = f" Type: {p['text']}" if p.get("text") else ""
        extra_hi = f" लिखिए: {p['text']}" if p.get("text") else ""
        if user:
            return out(i, T(f"Opening {name}'s Instagram chat.{extra_en}", f"{name} की इंस्टाग्राम चैट खोल रही हूं।{extra_hi}"),
                       f"https://ig.me/m/{user}", data={"text": p.get("text")})
        if who:
            return out(i, T(f"{name}'s Instagram username isn't saved. Opening your messages",
                            f"{name} का इंस्टाग्राम नाम सेव नहीं है, मैसेज खोल रही हूं"), "https://www.instagram.com/direct/inbox/")
        return out(i, T("Opening Instagram messages", "इंस्टाग्राम मैसेज खोल रही हूं"), "https://www.instagram.com/direct/inbox/")

    if i == "music":
        app_, song = p.get("app", "spotify"), (p.get("query") or "").strip()
        names = {"spotify": "Spotify", "saavn": "JioSaavn", "ytmusic": "YouTube Music"}
        name = names.get(app_, "Spotify")
        if app_ == "spotify" and song:
            try:
                tr = pool.submit(spotify_track, song).result(timeout=7)
            except Exception:
                tr = None
            if tr:
                label = tr[1] or song
                return out(i, T(f"Playing {label} on Spotify", f"स्पॉटिफाई पर {label} चला रही हूं"),
                           f"https://open.spotify.com/track/{tr[0]}", data={"card": "song", "title": label, "app": "Spotify"})
        if app_ == "spotify":
            url = f"https://open.spotify.com/search/{q(song)}" if song else "https://open.spotify.com"
        elif app_ == "saavn":
            url = f"https://www.jiosaavn.com/search/{q(song)}" if song else "https://www.jiosaavn.com"
        else:
            url = f"https://music.youtube.com/search?q={q(song)}" if song else "https://music.youtube.com"
        if song:
            return out(i, T(f"Playing {song} on {name}", f"{name} पर चला रही हूं"), url)
        return out(i, T(f"Opening {name}", f"{name} खोल रही हूं"), url)

    if i == "watch" and p.get("app") == "netflix" and (p.get("title") or "").strip():
        title = p["title"].strip()
        tid = next((v for k, v in NETFLIX_TITLES.items() if k in title.lower()), None)
        if tid:   # opens the show's own page: Netflix shows "Resume" at the episode the user was on
            return out("watch", T(f"Opening {title} on Netflix", f"नेटफ्लिक्स पर {title} खोल रही हूं"),
                       f"https://www.netflix.com/title/{tid}")

    if i == "watch":
        app_, title = p.get("app", "netflix"), (p.get("title") or "").strip()
        info = {"netflix": ("Netflix", "https://www.netflix.com", "https://www.netflix.com/search?q={}"),
                "prime": ("Prime Video", "https://www.primevideo.com", "https://www.primevideo.com/search/?phrase={}"),
                "hotstar": ("JioHotstar", "https://www.hotstar.com", None),
                "zee5": ("ZEE5", "https://www.zee5.com", None),
                "sonyliv": ("SonyLIV", "https://www.sonyliv.com", None)}[app_]
        name, home, search = info
        if title and search:
            return out(i, T(f"Finding {title} on {name}", f"{name} पर {title} ढूंढ रही हूं"), search.format(q(title)))
        if title:
            return out(i, T(f"Opening {name}. Search for {title} there", f"{name} खोल रही हूं, वहां {title} खोजिए"), home)
        return out(i, T(f"Opening {name}", f"{name} खोल रही हूं"), home)

    if i == "grocery":
        app_, item = p.get("app", "blinkit"), (p.get("query") or "").strip()
        info = {"zepto": ("Zepto", "https://www.zeptonow.com", "https://www.zeptonow.com/search?query={}"),
                "instamart": ("Instamart", "https://www.swiggy.com/instamart", "https://www.swiggy.com/instamart/search?query={}"),
                "bigbasket": ("BigBasket", "https://www.bigbasket.com", "https://www.bigbasket.com/ps/?q={}"),
                "blinkit": ("Blinkit", "https://blinkit.com", "https://blinkit.com/s/?q={}")}[app_]
        name, home, search = info
        if item:
            return out(i, T(f"Showing {item} on {name}. Tap add when you're sure", f"{name} पर {item} दिखा रही हूं। पक्का हो तो ऐड दबाइए"),
                       search.format(q(item)))
        return out(i, T(f"Opening {name}", f"{name} खोल रही हूं"), home)

    if i == "navigate":
        dest, mode = p.get("dest", ""), p.get("mode", "driving")
        url = ("https://www.google.com/maps/dir/?api=1&destination=" + q(dest) +
               "&travelmode=" + mode + "&dir_action=navigate")
        return out(i, T(f"Starting directions to {dest} from your location", f"आपकी जगह से {dest} का रास्ता शुरू कर रही हूं"), url)

    if i == "compare":
        item, budget = (p.get("query") or "").strip(), p.get("budget")
        tbs = "p_ord:p" + (f",price:1,ppr_max:{budget}" if budget else "")   # cheapest first, optional max price
        url = f"https://www.google.com/search?tbm=shop&q={q(item)}&tbs={tbs}"
        en = f"Comparing {item} prices on Flipkart, Amazon and other stores. Cheapest is on top. Tap the best one to buy"
        hin = f"{item} का दाम फ्लिपकार्ट, अमेज़न और बाकी दुकानों में मिला रही हूं। सबसे सस्ता ऊपर है, उसे दबाकर खरीदें"
        return out(i, T(en, hin), url, data={"query": item, "budget": budget})

    if i == "shop":
        store, item, budget = p.get("store", "flipkart"), (p.get("query") or "").strip(), p.get("budget")
        term = item + (f" under {budget}" if budget else "")
        if not item:
            home = {"flipkart": "https://www.flipkart.com", "amazon": "https://www.amazon.in",
                    "meesho": "https://www.meesho.com", "blinkit": "https://blinkit.com"}[store]
            return out("open_url", T(f"Opening {store.title()}", f"{store.title()} खोल रही हूं"), home)
        urls = {"flipkart": f"https://www.flipkart.com/search?q={q(term)}",
                "amazon": f"https://www.amazon.in/s?k={q(item)}" + (f"&rh=p_36%3A-{budget * 100}" if budget else ""),
                "meesho": f"https://www.meesho.com/search?q={q(term)}",
                "blinkit": f"https://blinkit.com/s/?q={q(item)}"}
        name = store.title()
        en = f"Showing {item or 'products'} on {name}" + (f" under {budget} rupees" if budget else "") + ". Tap Buy when you're sure"
        hin = f"{name} पर {item} दिखा रही हूं" + (f", {budget} रुपये तक" if budget else "") + "। पक्का हो तो खरीदें दबाइए"
        return out(i, T(en, hin), urls[store])

    if i == "food":
        dish = (p.get("query") or "").strip()
        if p.get("app") == "zomato":
            url = "https://www.zomato.com/search?q=" + q(dish) if dish else "https://www.zomato.com"
        else:
            url = "https://www.swiggy.com/search?query=" + q(dish) if dish else "https://www.swiggy.com"
        if not dish:
            name = (p.get("app") or "swiggy").title()
            return out(i, T(f"Opening {name}", f"{name} खोल रही हूं"), url)
        return out(i, T(f"Finding {dish} near you", f"आपके पास {dish} ढूंढ रही हूं"), url)

    if i == "cab":
        dest = (p.get("dest") or "").strip()
        url = "https://m.uber.com/ul/?action=setPickup&pickup=my_location" + \
              (f"&dropoff[formatted_address]={q(dest)}" if dest else "")
        return out(i, T(f"Booking a cab{' to ' + dest if dest else ''}. Confirm in the app",
                        f"{dest + ' के लिए ' if dest else ''}कैब बुक करने के लिए ऐप खोल रही हूं"), url)

    if i == "news":
        url = "https://news.google.com/?hl=hi&gl=IN&ceid=IN:hi" if hi else "https://news.google.com/?hl=en-IN&gl=IN&ceid=IN:en"
        return out(i, T("Here's today's news", "आज की खबरें दिखा रही हूं"), url)

    if i == "hotel":
        place, budget = p.get("place") or "", p.get("budget")
        query = "best hotels" + (f" in {place}" if place else " near me") + (f" under ₹{budget}" if budget else "")
        en = f"Here are the best hotels{' in ' + place if place else ' near you'}{f' under {budget} rupees' if budget else ''}"
        hin = f"{place + ' में ' if place else 'पास के '}{f'{budget} रुपये तक के ' if budget else ''}सबसे अच्छे होटल दिखा रही हूं"
        return out(i, T(en, hin), f"https://www.google.com/search?q={q(query)}")

    HI_NAMES = {"beta": "बेटे", "beti": "बेटी", "mummy": "मम्मी", "papa": "पापा", "tanish": "तनिश", "naitik": "नैतिक"}
    if p.get("to") and hi:
        p = dict(p, _hi=HI_NAMES.get(p["to"], p["to"].title()))

    if i == "save_contact":
        who, num = p["to"], p["number"]
        return out(i, T(f"Saved {who.title()}'s number", f"{who} का नंबर याद रख लिया"),
                   data={"save_contact": {"name": who, "number": num}})

    if i in ("call", "whatsapp") and p.get("to") and not (p.get("number") or all_contacts().get(p["to"])):
        who = p["to"]
        mode = "call" if i == "call" else "wa"
        text = (p.get("text") or "").replace("|", " ")
        q_ = T(f"I don't have {who.title()}'s number yet. Say the number, I'll remember it.",
               f"{who} का नंबर मेरे पास नहीं है। नंबर बोलिए, मैं याद रख लूंगी।")
        return {"intent": "clarify", "speak": q_, "action": "listen", "url": None, "app_url": None,
                "data": {"options": [], "pending": f"__setnum|{mode}|{who}|{text}|{{}}", "question": q_}}

    if i == "call" and p.get("to"):
        who = p.get("_hi") or p["to"].title()
        num = p.get("number") or all_contacts().get(p["to"], "")
        return out(i, T(f"Calling {who}", f"{who} को कॉल लगा रही हूं"), f"tel:+{num}", data=p.get("_save"))

    if i == "whatsapp" and p.get("to"):
        who, text = p.get("_hi") or p["to"].title(), p.get("text", "")
        num = all_contacts().get(p["to"], "")
        if num:
            if text:
                return out(i, T(f"Your message to {who} is ready. Just tap send", f"{who} के लिए मैसेज तैयार है, बस भेजें दबाइए"),
                           f"https://wa.me/{num}?text={q(text)}", data=p.get("_save"))
            return out(i, T(f"Opening {who}'s chat", f"{who} की चैट खोल रही हूं"), f"https://wa.me/{num}", data=p.get("_save"))
        return out(i, T(f"{who}'s number isn't saved. Pick {who} in WhatsApp", f"{who} का नंबर सेव नहीं है, व्हाट्सएप में {who} चुनिए"),
                   f"https://wa.me/?text={q(text)}")

    if i == "call":
        num = p.get("number", "")
        return out(i, T(f"Calling {num}", f"{num} पर कॉल लगा रही हूं") if num else T("Opening the dialer", "फोन खोल रही हूं"), f"tel:{num}")

    if i == "whatsapp":
        text = p.get("text", "")
        return out(i, T("Opening WhatsApp with your message", "व्हाट्सएप पर आपका मैसेज तैयार है") if text else T("Opening WhatsApp", "व्हाट्सएप खोल रही हूं"),
                   f"https://wa.me/?text={q(text)}" if text else "https://wa.me/")

    if i == "maps":
        query = p.get("query", "")
        return out(i, T(f"Finding {query}", "मैप पर दिखा रही हूं"), f"https://www.google.com/maps/search/?api=1&query={q(query)}")

    if i == "open_url" and p.get("url"):
        return out(i, T(p.get("speak") or "Opening it", p.get("speak_hi") or "खोल रही हूं"), p["url"])

    if i == "chat" and p.get("reply"):
        r = p.get("reply_hi") if (hi and p.get("reply_hi")) else p["reply"]
        if hi and r.startswith("It's "):
            r = "अभी " + r[5:] + " बजे हैं"
        elif hi and r.startswith("Today is "):
            r = "आज " + r[9:] + " है"
        elif hi and r.startswith("Hi, I am Vaani"):
            r = "नमस्ते, मैं वाणी हूं। बोलिए, क्या करना है?"
        return out("chat", r)

    # last resort: a short unclear command -> ask back; a longer one -> Google it
    if len(raw_text.split()) <= 3 and not p:
        return execute(dict(clarify("unknown"), _lang=lang), raw_text, lang)
    return out("search", T("Here's what I found", "यह मिला"), f"https://www.google.com/search?q={q(raw_text)}")


# =====================================================================================
#  TASK MEMORY: Vaani remembers what the user is doing, asks one short question at a time,
#  understands "haan / wahi number / Flipkart / ₹500 / badal do / rehne do" in context, and
#  lets the user fix one detail without starting over. The state lives on the user's phone and
#  comes back with every request (the server keeps nothing).
# =====================================================================================
IST = timezone(timedelta(hours=5, minutes=30))
DV = lambda w: r"(?<![\u0900-\u097F])(?:" + w + r")(?![\u0900-\u097F])"   # whole Hindi word (\b breaks on matras)
YES = (r"\b(haan|han|ha|haa|hanji|yes|yeah|yup|ok|okay|theek|thik|sahi|ji|bilkul|kar do|chalo|continue|aage|go ahead|"
       r"sure|done|proceed)\b|" + DV("हाँ|हां|जी|ठीक|सही|बिल्कुल|आगे"))
CANCEL = (r"\b(rehne do|rahne do|rehne dijiye|cancel|chhodo|chodo|chhod do|mat karo|band karo|stop|nahi chahiye|"
          r"forget it|never ?mind|leave it)\b|रहने दो|रहने दीजिए|छोड़ो|छोड़ दो|कैंसल|मत करो|बंद करो")
NO = r"\b(nahi|nahin|nahee|na|no|nope|mat)\b|" + DV("नहीं|नही|ना|मत")
CHANGE = r"\b(badal do|badlo|badalna|change|edit|galat hai|sudharo)\b|बदल दो|बदलो|बदलिए|बदलना|गलत है"
SAME_NUM = r"\b(wahi|wohi|vahi|same|that|usi|wo|woh|yahi|ye|is|isi)\s+(number|no|nambar)\b|वही नंबर|उसी नंबर|यही नंबर|ये नंबर|इस नंबर"

# ---------- amounts: 500, ५००, पाँच सौ, paanch sau, dedh hazaar ----------
NUM_WORDS = {}
for _v, _ws in {1: "ek एक", 2: "do दो", 3: "teen tin तीन", 4: "char chaar चार", 5: "paanch panch paach पांच पाँच पाच",
                6: "chhe chhah che chah छह छः छे", 7: "saat सात", 8: "aath आठ", 9: "nau नौ", 10: "das दस",
                11: "gyarah gyara ग्यारह", 12: "barah bara बारह", 13: "terah तेरह", 14: "chaudah chauda चौदह",
                15: "pandrah pandra पंद्रह पन्द्रह", 16: "solah sola सोलह", 17: "satrah satra सत्रह",
                18: "atharah athara अठारह", 19: "unnis उन्नीस", 20: "bees bis बीस", 25: "pachchees pachis pachees पच्चीस",
                30: "tees तीस", 40: "chalis chaalis चालीस", 50: "pachas pachaas पचास", 60: "saath साठ",
                70: "sattar सत्तर", 75: "pachhattar पचहत्तर", 80: "assi अस्सी", 90: "nabbe नब्बे",
                1.5: "dedh dedh डेढ़ डेढ", 2.5: "dhai dhaai ढाई"}.items():
    for _w in _ws.split():
        NUM_WORDS[_w] = _v
MULT = {"sau": 100, "so": 100, "सौ": 100, "hazar": 1000, "hazaar": 1000, "hajar": 1000, "hazzar": 1000, "thousand": 1000,
        "हज़ार": 1000, "हजार": 1000, "lakh": 100000, "lac": 100000, "लाख": 100000, "crore": 10 ** 7, "करोड़": 10 ** 7,
        "hundred": 100}
CURRENCY = r"^(rupaye|rupay|rupaiye|rupees|rupee|rupiya|rs|रुपये|रुपए|रुपया|रूपये)$"


def words_amount(text):
    toks = re.findall(r"[a-z]+|[ऀ-ॿ]+", (text or "").lower())
    best = None
    i = 0
    while i < len(toks):
        if toks[i] in NUM_WORDS or toks[i] in MULT:
            total, cur, j, has_mult = 0, 0, i, False
            while j < len(toks) and (toks[j] in NUM_WORDS or toks[j] in MULT):
                w = toks[j]
                if w in NUM_WORDS:
                    cur += NUM_WORDS[w]
                elif MULT[w] == 100:
                    cur = (cur or 1) * 100
                    has_mult = True
                else:
                    total += (cur or 1) * MULT[w]
                    cur, has_mult = 0, True
                j += 1
            val = total + cur
            nxt = toks[j] if j < len(toks) else ""
            # "do" / "saath" / "nau" alone are ordinary words; count them only with sau/hazaar or "rupaye"
            if val and (has_mult or re.match(CURRENCY, nxt)):
                best = val
            i = j
        else:
            i += 1
    if best is None:
        return None
    return int(best) if best == int(best) else best


def amount_in(text):
    """Rupee amount in a sentence: digits (500, ५००, 5 hazaar, ₹1,250) or words (paanch sau, ढाई हज़ार)."""
    raw = (text or "").lower().translate(DEV_DIGITS)
    t = norm(text)
    for src in (raw, t):
        for m in re.finditer(r"(?:rs\.?|₹|inr)?\s*(\d[\d,]*(?:\.\d+)?)\s*(k|hazar|hazaar|thousand|lakh|lac|हजार|हज़ार|लाख)?(?![a-z\u0900-\u097F])", src):
            digits = m.group(1).replace(",", "")
            if len(re.sub(r"\D", "", digits)) >= 10:   # a phone number, not money
                continue
            n = float(digits)
            n *= {"k": 1e3, "hazar": 1e3, "hazaar": 1e3, "thousand": 1e3, "हजार": 1e3, "हज़ार": 1e3,
                  "lakh": 1e5, "lac": 1e5, "लाख": 1e5}.get(m.group(2) or "", 1)
            if n > 0:
                return int(n) if n == int(n) else round(n, 2)
    return words_amount(raw) or words_amount(t)


def say_digits(num):
    """'919876543210' -> '9 8 7 6 5, 4 3 2 1 0' so the user can catch a wrong digit."""
    d = num[-10:] if len(num) >= 10 else num
    return " ".join(d[:5]) + ", " + " ".join(d[5:])


def show_num(num):
    d = num[-10:] if len(num) >= 10 else num
    return d[:5] + " " + d[5:]


def number_in(text, ctx=None):
    if re.search(SAME_NUM, (text or "").lower()) and (ctx or {}).get("num"):
        if not re.search(r"\d{5}", (text or "").translate(DEV_DIGITS)):
            return ctx["num"]
    return norm_number(text) or None


def which(hi, a, b):
    return a if hi else b


def reply(intent, speak, task=None, ctx=None, url=None, data=None, listen=False, options=None, app_url="auto"):
    d = dict(data or {})
    if listen:
        d["options"] = options or []
    return {"intent": intent, "speak": speak, "action": "listen" if listen else ("open_url" if url else "none"),
            "url": url, "app_url": android_link(url) if app_url == "auto" else app_url, "data": d or None,
            "task": task, "ctx": ctx}


# ---------- contacts & UPI IDs saved on the phone ----------
REQ_UPIS = contextvars.ContextVar("REQ_UPIS", default={})
UPI_RE = r"\b([a-z0-9][a-z0-9.\-_]{1,})@([a-z][a-z0-9]{1,})\b"


def vpa_in(text):
    t = re.sub(r"\s*(at the rate of|at the rate|at ?rate|एट द रेट|एट)\s*", "@", (text or "").lower())
    t = re.sub(r"\s*@\s*", "@", t)
    m = re.search(UPI_RE, t)
    return m.group(0) if m else None


def name_matches(name):
    """All saved people whose name contains this name (so two 'Ravi's can be told apart)."""
    n = (name or "").lower().strip()
    if not n:
        return []
    keys = set(all_contacts()) | set((REQ_UPIS.get() or {}))
    ks = sound(n.split()[0]) if n.split() else ""
    hits = [k for k in keys if k == n or n in k.split() or (len(ks) >= 3 and any(sound(w) == ks for w in k.split()))
            or (len(n) > 3 and k.startswith(n))]
    return sorted(set(hits))


UPI_PKG = {"paytm": ("Paytm", "net.one97.paytm", "paytmmp"), "phonepe": ("PhonePe", "com.phonepe.app", "phonepe"),
           "gpay": ("Google Pay", "com.google.android.apps.nbu.paisa.user", "tez"), "bhim": ("BHIM", "in.org.npci.upiapp", "upi")}


def pay_app_in(t):
    for k, pat in [("paytm", r"paytm|pay ?tm|पेटीएम"), ("phonepe", r"phone ?pe|फोनपे|फोन पे"),
                   ("gpay", r"google ?pay|gpay|g pay|गूगल पे|जीपे"), ("bhim", r"\bbhim\b|भीम")]:
        if re.search(pat, t):
            return k
    return None


# ---------- travel parsing ----------
MONTHS = {}
for _i, _ws in enumerate(["jan january janvari जनवरी", "feb february farvari फरवरी फ़रवरी", "mar march मार्च",
                          "apr april aprail अप्रैल", "may mai मई", "jun june joon जून", "jul july julai जुलाई",
                          "aug august agast अगस्त", "sep sept september sitambar सितंबर सितम्बर",
                          "oct october aktubar अक्टूबर अक्तूबर", "nov november navambar नवंबर नवम्बर",
                          "dec december disambar दिसंबर दिसम्बर"], 1):
    for _w in _ws.split():
        MONTHS[_w] = _i
MON_RE = "|".join(sorted(MONTHS, key=len, reverse=True))
WEEKDAYS = {"monday": 0, "somvar": 0, "सोमवार": 0, "tuesday": 1, "mangalvar": 1, "मंगलवार": 1, "wednesday": 2,
            "budhvar": 2, "बुधवार": 2, "thursday": 3, "guruvar": 3, "veervar": 3, "गुरुवार": 3, "friday": 4,
            "shukravar": 4, "शुक्रवार": 4, "saturday": 5, "shanivar": 5, "शनिवार": 5, "sunday": 6, "ravivar": 6, "रविवार": 6}


def _mkdate(day, mon, today):
    y = today.year
    try:
        d = datetime(y, mon, day, tzinfo=IST).date()
        if d < today:
            d = datetime(y + 1, mon, day, tzinfo=IST).date()
        return d
    except ValueError:
        return None


def dates_in(text):
    """All travel dates in a sentence, in order (ISO strings)."""
    raw = (text or "").lower().translate(DEV_DIGITS)
    s = raw + " " + norm(text)
    today = datetime.now(IST).date()
    out_ = []
    m = re.search(r"\b(\d{1,2})\s*(?:se|to|-|से|till|tak)\s*(\d{1,2})\s*(?:tarikh|तारीख)?\s*(" + MON_RE + r")", s)
    if m:
        a, b = _mkdate(int(m.group(1)), MONTHS[m.group(3)], today), _mkdate(int(m.group(2)), MONTHS[m.group(3)], today)
        return [x.isoformat() for x in (a, b) if x]
    for m in re.finditer(r"\b(\d{1,2})\s*(?:st|nd|rd|th)?\s*(?:tarikh|tareekh|तारीख|of)?\s*(" + MON_RE + r")\b|\b(" + MON_RE + r")\s+(\d{1,2})\b", s):
        day = int(m.group(1) or m.group(4))
        mon = MONTHS[m.group(2) or m.group(3)]
        d = _mkdate(day, mon, today)
        if d and d.isoformat() not in out_:
            out_.append(d.isoformat())
    for m in re.finditer(r"\b(\d{1,2})[/.\-](\d{1,2})(?:[/.\-](\d{2,4}))?\b", raw):
        dd, mm = int(m.group(1)), int(m.group(2))
        if 1 <= mm <= 12 and 1 <= dd <= 31:
            d = _mkdate(dd, mm, today)
            if m.group(3):
                yy = int(m.group(3)) + (2000 if len(m.group(3)) == 2 else 0)
                try:
                    d = datetime(yy, mm, dd).date()
                except ValueError:
                    d = None
            if d and d.isoformat() not in out_:
                out_.append(d.isoformat())
    if not out_:
        for pat, add in [(r"\b(parso|parson|day after tomorrow)\b|परसों", 2), (r"\b(kal|tomorrow)\b|कल", 1), (r"\b(aaj|today|tonight)\b|आज", 0)]:
            if re.search(pat, s):
                out_.append((today + timedelta(days=add)).isoformat())
                break
    if not out_:
        m = re.search(r"\b(\d{1,2})\s*(?:tarikh|tareekh|तारीख)", s)
        if m:
            day = int(m.group(1))
            mon = today.month if day >= today.day else today.month % 12 + 1
            d = _mkdate(day, mon, today)
            if d:
                out_.append(d.isoformat())
    if not out_:
        for w, wd in WEEKDAYS.items():
            if re.search(r"(?<![a-zऀ-ॿ])" + w + r"(?![a-zऀ-ॿ])", s):
                ahead = (wd - today.weekday()) % 7 or 7
                out_.append((today + timedelta(days=ahead)).isoformat())
                break
    return out_


def nights_in(text):
    s = (text or "").lower().translate(DEV_DIGITS) + " " + norm(text)
    m = re.search(r"\b(\d{1,2})\s*(?:night|nights|raat|raaten|raatein|din|days|day|रात|दिन)\b", s)
    if m:
        return int(m.group(1))
    w = words_amount(s.replace("raat", "rupaye").replace("din", "rupaye"))   # "do raat" -> 2
    return int(w) if w and w < 31 else None


def pax_in(text):
    s = (text or "").lower().translate(DEV_DIGITS) + " " + norm(text)
    if re.search(r"\b(akela|akele|akeli|sirf main|just me|only me|myself|single|ek log|1 log)\b|अकेला|अकेले|अकेली|सिर्फ मैं", s):
        return 1
    if re.search(r"\b(hum do|couple|husband wife|pati patni|mai aur meri|main aur meri|me and my wife)\b|हम दो|पति पत्नी", s):
        return 2
    m = re.search(r"\b(\d{1,2})\s*(?:log|logo|logon|people|persons?|adults?|travell?ers|yatri|guests?|jan|janon|members?|tickets?|seats?|admi|aadmi)\b|(\d{1,2})\s*(?:लोग|यात्री|जन|टिकट)", s)
    if m:
        return int(m.group(1) or m.group(2))
    m = re.search(r"(?<![a-zऀ-ॿ])([a-z]+|[ऀ-ॿ]+)\s+(?:log|logon|people|adults|guests|yatri|tickets|लोग|यात्री|टिकट)\b", s)
    if m and m.group(1) in NUM_WORDS:
        return int(NUM_WORDS[m.group(1)])
    return None


def budget_in(text):
    s = (text or "").lower().translate(DEV_DIGITS)
    n = norm(text)
    if re.search(r"\b(koi budget nahi|no budget|koi nahi|any budget|kitna bhi|koi bhi)\b|कोई बजट नहीं|कोई नहीं|कितना भी", s + " " + n):
        return 0
    b = parse_budget(n)
    if b:
        return b
    m = re.search(r"(?:rs\.?|₹)?\s*(\d[\d,]*)\s*(?:(k|hazar|hazaar|thousand|हजार|हज़ार)(?![a-z]))?\s*(?:rupaye|rupees|rs|रुपये|रुपए)?\s*"
                  r"(?:mein|me|में|tak|तक|ke andar|budget|का बजट|ka budget|max)\b", s + " ")
    if m:
        v = int(m.group(1).replace(",", ""))
        return v * 1000 if m.group(2) else v
    m = re.search(r"(?:budget|बजट)\s*(?:hai|है|of|:)?\s*(?:rs\.?|₹)?\s*(\d[\d,]*)\s*(k|hazar|hazaar|thousand)?(?![a-z])", s)
    if m:
        v = int(m.group(1).replace(",", ""))
        return v * 1000 if m.group(2) else v
    return None


TRAVEL_STOP = set("""book booking booked karo kar karna karni karwa do dena mere mera meri liye mujhe for me a an the please
chahiye ek one want i ticket tickets flight flights plane hawai jahaz jahaj train trains rail irctc bus buses hotel hotels
room rooms stay manage plan aur and ka ki ke ko mein me jana jaana jaane hai hain date on tarikh log logon people budget
under rupaye rupees rs class sleeper ac karo kara wala wali return wapas trip ticketon search dekho dikhao dhundo find
travel tour safar yatra se to from tak kal parso aaj tomorrow today night nights raat din days adult adults person persons
passenger passengers traveller travellers traveler travelers guest guests yatri member members seat seats""".split())


def place_clean(s):
    s = re.sub(r"(rs\.?|₹)?\s*\d[\d,]*\s*(k|hazar|hazaar|thousand)?", " ", s)
    s = re.sub(r"\b(" + MON_RE + r")\b", " ", s)
    words = [w for w in re.findall(r"[a-zऀ-ॿ]+", s) if w not in TRAVEL_STOP and w not in NUM_WORDS and w not in WEEKDAYS]
    return " ".join(words).strip().title() or None


def route_in(text):
    t = norm(text)
    m = re.search(r"\bfrom\s+(.+?)\s+to\s+(.+)", t)
    if not m:
        m = re.search(r"(?:^|\s)([a-zऀ-ॿ ]+?)\s+(?:se|से)\s+([a-zऀ-ॿ ]+?)(?:\s+(?:tak|ka|ki|ke|jana|jaana|jaane|on|for|kal|parso|aaj|ko)\b|\s*\d|$)", t)
    if not m:
        m = re.search(r"(?:^|\s)([a-zऀ-ॿ]+(?: [a-zऀ-ॿ]+)?)\s+to\s+([a-zऀ-ॿ ]+)", t)
    if m:
        a, b = place_clean(m.group(1)), place_clean(m.group(2))
        if a or b:
            return a, b
    m = re.search(r"\bto\s+([a-zऀ-ॿ ]+)", t) or \
        re.search(r"([a-zऀ-ॿ]+(?: [a-zऀ-ॿ]+)?)\s+(?:ka|ki|ke|jane ka|jaane ka|ke liye)\s+(?:flight|train|ticket|hotel|bus|trip)", t)
    if m:
        return None, place_clean(m.group(1))
    return None, None


CLASSES = [("1A", r"\b(1a|first ac|first class)\b"), ("2A", r"\b(2a|2 ?ac|second ac|two ac)\b"), ("3A", r"\b(3a|3 ?ac|third ac|three ac)\b"),
           ("SL", r"\b(sleeper|sl)\b|स्लीपर"), ("CC", r"\b(chair car|cc)\b"), ("2S", r"\b(general|2s|second sitting)\b"),
           ("Economy", r"\b(economy)\b"), ("Business", r"\b(business)\b")]
AIRLINES = ["indigo", "air india", "akasa", "spicejet", "vistara", "air india express"]


def nice_date(iso, hi):
    if not iso:
        return ""
    d = datetime.fromisoformat(iso)
    hm = ["", "जनवरी", "फरवरी", "मार्च", "अप्रैल", "मई", "जून", "जुलाई", "अगस्त", "सितंबर", "अक्टूबर", "नवंबर", "दिसंबर"]
    return f"{d.day} {hm[d.month]}" if hi else d.strftime("%d %b").lstrip("0")


# ---------- the questions each task asks (one at a time) ----------
Q = {
    "pay.payee": ("किसे पैसे भेजने हैं?", "Who should I send the money to?"),
    "pay.amount": ("कितने रुपये?", "How many rupees?"),
    "pay.vpa": ("{who} की UPI ID क्या है? जैसे ravi@paytm। या बोलिए 'ऐप में खुद चुनूँगा'।",
                "What is {who}'s UPI ID? Like ravi@paytm. Or say 'I'll pick in the app'."),
    "pay.pick": ("कौन से {name}? {opts}", "Which {name}? {opts}"),
    "save.number": ("कौन सा नंबर सेव करूँ? नंबर बोलिए।", "Which number should I save? Please say it."),
    "save.name": ("नंबर {digits}। इसे किस नाम से सेव करूँ?", "Number {digits}. What name should I save it as?"),
    "check.number": ("कौन सा नंबर जाँचूँ? नंबर बोलिए।", "Which number should I check? Please say it."),
    "check.go": ("Truecaller पर नाम और रिपोर्ट देखकर बताइए, नंबर ठीक लगा? आगे बढ़ूँ?",
                 "Look at the name and reports on Truecaller. Did the number look okay? Shall I continue?"),
    "check.unsure": ("नंबर की पुष्टि नहीं हुई। फिर भी आगे बढ़ूँ?", "The number is not verified. Continue anyway?"),
    "scam.message": ("वह मैसेज Vaani को शेयर कीजिए, यहाँ चिपकाइए, या पढ़कर सुनाइए।",
                     "Share that message with Vaani, paste it here, or read it aloud to me."),
    "shop.app": ("किस ऐप पर देखना है?", "Which app should I search on?"),
    "travel.to": ("कहाँ जाना है?", "Where do you want to go?"),
    "travel.frm": ("कहाँ से जाना है?", "Where will you start from?"),
    "travel.date": ("किस तारीख को जाना है?", "On which date?"),
    "travel.ret": ("वापसी किस तारीख को है?", "What is the return date?"),
    "travel.pax": ("कितने लोग जा रहे हैं?", "How many people are travelling?"),
    "travel.budget": ("बजट कितना है? न हो तो 'कोई बजट नहीं' बोलिए।", "What's the budget? Say 'no budget' if none."),
    "travel.cls": ("कौन सी क्लास? स्लीपर, 3AC, 2AC या जनरल?", "Which class? Sleeper, 3AC, 2AC or general?"),
    "travel.air": ("कोई एयरलाइन पसंद है? न हो तो 'कोई भी' बोलिए।", "Any airline preference? Say 'any' if not."),
    "travel.city": ("किस शहर में होटल चाहिए?", "In which city do you need the hotel?"),
    "travel.cin": ("किस तारीख से रुकना है (चेक-इन)?", "Check-in date?"),
    "travel.cout": ("कब तक रुकना है (चेक-आउट)? या कितनी रातें?", "Check-out date? Or how many nights?"),
    "travel.guests": ("कितने लोग रुकेंगे?", "How many guests?"),
    "travel.basis": ("₹{b} एक रात का है या पूरे रुकने का?", "Is ₹{b} per night or for the whole stay?"),
    "repo.name": ("Repository का नाम क्या रखूँ?", "What should the repository be called?"),
    "repo.vis": ("Public रखूँ या Private?", "Public or private?"),
    "change": ("क्या बदलूँ? {opts}", "What should I change? {opts}"),
}
OPTS = {
    "shop.app": (["Flipkart", "Amazon", "Myntra", "Meesho", "Google"], ["Flipkart", "Amazon", "Myntra", "Meesho", "Google"]),
    "pay.vpa": (["ऐप में खुद चुनूँगा"], ["I'll pick in the app"]),
    "check.go": (["हाँ, ठीक है", "नहीं", "पता नहीं"], ["Yes, looks fine", "No", "Not sure"]),
    "check.unsure": (["हाँ, आगे बढ़ो", "नहीं, रुको"], ["Yes, continue", "No, stop"]),
    "scam.message": (["📋 चिपकाऊँगा", "🎤 पढ़कर सुनाऊँगा"], ["📋 I'll paste it", "🎤 I'll read it"]),
    "travel.budget": (["कोई बजट नहीं"], ["No budget"]),
    "travel.cls": (["Sleeper", "3AC", "2AC", "General"], ["Sleeper", "3AC", "2AC", "General"]),
    "travel.air": (["कोई भी", "IndiGo", "Air India"], ["Any", "IndiGo", "Air India"]),
    "travel.pax": (["अकेला", "2 लोग", "3 लोग", "4 लोग"], ["Just me", "2 people", "3 people", "4 people"]),
    "travel.basis": (["एक रात का", "पूरे रुकने का"], ["Per night", "Whole stay"]),
    "repo.vis": (["Public", "Private"], ["Public", "Private"]),
}
SLOT_NAMES = {  # for "badal do" -> which detail?
    "pay": [("payee", "नाम", "name"), ("amount", "रकम", "amount"), ("app", "ऐप", "app")],
    "save": [("number", "नंबर", "number"), ("name", "नाम", "name")],
    "shop": [("query", "सामान", "item"), ("app", "ऐप", "app")],
    "travel": [("frm", "कहाँ से", "from"), ("to", "कहाँ तक", "to"), ("date", "तारीख", "date"), ("pax", "लोग", "people"),
               ("budget", "बजट", "budget"), ("city", "शहर", "city"), ("cin", "चेक-इन", "check-in"), ("cout", "चेक-आउट", "check-out")],
    "repo": [("name", "नाम", "name"), ("vis", "public/private", "public/private")],
}


def ask_q(task, slot, hi, ctx, extra=None, **fmt):
    task["need"] = slot
    key = f"{task['k']}.{slot}" if f"{task['k']}.{slot}" in Q else slot
    qh, qe = Q[key]
    text = (qh if hi else qe).format(**fmt) if fmt else (qh if hi else qe)
    opts = list((OPTS.get(key) or ([], []))[0 if hi else 1])
    if extra:
        opts = extra
    return reply("task", text, task=task, ctx=ctx, listen=True, options=opts[:5])


def start_task(task, ctx, hi, text=""):
    task.setdefault("s", {})
    return step(task, ctx, hi)


# ---------- PAY ----------
def pay_fill(task, text, ctx):
    s, t = task["s"], fix_mishear(norm(text))
    a = amount_in(text)
    if a:
        s["amount"] = a
    app_ = pay_app_in(t + " " + text.lower())
    if app_:
        s["app"] = app_
    v = vpa_in(text)
    if v:
        s["vpa"] = v
    m = re.search(r"^(.*?)\s+(?:ko|को)(?=\s|$)", text.lower().strip()) or re.search(r"^(.*?)\s+(?:ko|को)(?=\s|$)", t)
    if not m:
        m = re.search(r"\bto\s+([a-zऀ-ॿ][a-zऀ-ॿ ]*?)(?:\s+(?:on|via|using|through|by|from|with|se|rs|₹|\d)\b|\s*$)", t)
    if not m:
        m = re.search(r"\b(?:pay|send|bhejo)\s+([a-z\u0900-\u097F][a-z\u0900-\u097F ]*?)\s+(?:rs\.?\s*|₹\s*)?\d", t)
    if m:
        name = m.group(1)
        name = re.sub(r"(rs\.?|₹)?\s*[\d०-९][\d,.०-९]*", " ", name)
        name = re.sub(r"\b(paytm|phonepe|phone pe|gpay|google pay|bhim|upi|se|pe|par|from|using|via|send|pay|transfer|please|"
                      r"vaani|mujhe|main|mai|aaj|abhi|rupaye|rupees|rupee|rs|paise|paisa|money|the|a|ek)\b|पेटीएम|से", " ", name)
        name = re.sub(r"\b(" + "|".join(sorted(NUM_WORDS, key=len, reverse=True)) + r"|sau|hazar|hazaar|सौ|हज़ार|हजार)\b", " ", name)
        name = re.sub(UPI_RE, " ", name)
        name = re.sub(r"\s+", " ", name).strip(" ,.")
        if name and name not in NAME_STOP:
            s["payee"] = name
    if task.get("need") == "payee" and not s.get("payee"):
        guess = re.sub(r"\s+", " ", re.sub(r"\b(ko|को|ka|ki|ke|hai|है|bhai|ji)\b", " ", text.lower())).strip(" .,")
        if guess and len(guess.split()) <= 4 and not re.search(r"\d", guess):
            s["payee"] = guess
    if task.get("need") == "pick":
        for k in task.get("cands", []):
            if k in t or k in text.lower() or any(w in t.split() for w in k.split()[1:]):
                s["payee"], s["picked"] = k, True
        m = re.search(r"\b(pehla|pehle|first|1|ek|pahla)\b|पहला|पहले", t + " " + text)
        if m and task.get("cands"):
            s["payee"], s["picked"] = task["cands"][0], True
        m = re.search(r"\b(dusra|doosra|dusre|second|2)\b|दूसरा|दूसरे", t + " " + text)
        if m and len(task.get("cands", [])) > 1:
            s["payee"], s["picked"] = task["cands"][1], True
    if task.get("need") == "vpa" and re.search(r"khud|khud hi|myself|app (me|mein)|in the app|पिक|खुद|ऐप में", t + " " + text.lower()):
        s["manual"] = True


def pay_step(task, ctx, hi):
    s = task["s"]
    if not s.get("payee"):
        return ask_q(task, "payee", hi, ctx)
    if not s.get("amount"):
        return ask_q(task, "amount", hi, ctx)
    if not s.get("vpa") and not s.get("manual"):
        upis = REQ_UPIS.get() or {}
        cands = name_matches(s["payee"])
        if len(cands) > 1 and not s.get("picked"):
            task["cands"] = cands[:4]
            pretty = ", ".join(c.title() for c in cands[:4])
            return ask_q(task, "pick", hi, ctx, extra=[c.title() for c in cands[:4]], name=s["payee"].title(), opts=pretty)
        if len(cands) == 1:
            s["payee"] = cands[0]
        if upis.get(s["payee"]):
            s["vpa"] = upis[s["payee"]]
        else:   # never guess a UPI ID from a name or phone number
            return ask_q(task, "vpa", hi, ctx, who=s["payee"].title() if s["payee"].isascii() else s["payee"])
    return pay_ready(task, ctx, hi)


def pay_ready(task, ctx, hi):
    s = task["s"]
    who = s["payee"].title() if s["payee"].isascii() else s["payee"]
    amt = s["amount"]
    app_key = s.get("app")
    name, pkg, scheme = UPI_PKG.get(app_key, ("UPI ऐप" if hi else "UPI app", None, None))
    alts = []
    if s.get("vpa"):
        qs = f"pa={q(s['vpa'], safe='@')}&pn={q(who)}&am={amt}&cu=INR&tn={q('Vaani')}"
        url = f"upi://pay?{qs}"
        app_url = f"intent://pay?{qs}#Intent;scheme=upi;" + (f"package={pkg};" if pkg else "") + "end"
        alts.append({"label": "दूसरा UPI ऐप चुनें" if hi else "Choose another UPI app", "app_url": f"intent://pay?{qs}#Intent;scheme=upi;end", "url": url})
    else:   # no UPI ID: open the app itself; the user picks the person there (amount can't be pre-filled)
        if not pkg:
            app_key, (name, pkg, scheme) = "gpay", UPI_PKG["gpay"]
        url = f"https://play.google.com/store/apps/details?id={pkg}"
        app_url = f"intent://#Intent;scheme={scheme};package={pkg};end"
        for k, (n2, p2, sc2) in UPI_PKG.items():
            if k != app_key and k != "bhim":
                alts.append({"label": n2, "app_url": f"intent://#Intent;scheme={sc2};package={p2};end", "url": None})
    store = f"https://play.google.com/store/apps/details?id={pkg}" if pkg else None
    btn = f"{who} को ₹{fmt_inr(amt)} · {name} खोलें" if hi else f"₹{fmt_inr(amt)} to {who} · Open {name}"
    if s.get("vpa"):
        speak = which(hi, f"{who} को {fmt_inr(amt)} रुपये। नीचे '{name} खोलें' दबाइए। वहाँ नाम और रकम देखकर PIN खुद डालिए। Vaani कभी PIN नहीं पूछेगी।",
                      f"{fmt_inr(amt)} rupees to {who}. Tap 'Open {name}' below. Check the name and amount there and enter your PIN yourself. Vaani will never ask for your PIN.")
    else:
        speak = which(hi, f"{who} को {fmt_inr(amt)} रुपये। नीचे '{name} खोलें' दबाइए, वहाँ {who} को चुनकर {fmt_inr(amt)} डालिए और PIN खुद डालिए।",
                      f"{fmt_inr(amt)} rupees to {who}. Tap 'Open {name}', pick {who} there, enter {fmt_inr(amt)} and type your PIN yourself.")
    task["need"] = "ready"   # stays open so "nahi, 300" or "PhonePe se" can still correct it; "haan" never pays
    data = {"card": "pay", "payee": who, "amount": fmt_inr(amt), "app": name, "button": btn, "open_url": url, "open_app_url": app_url,
            "prefilled": bool(s.get("vpa")), "vpa": s.get("vpa"), "alts": alts, "store_url": store,
            "fail": f"{name} नहीं खुला" if hi else f"{name} didn't open"}
    if s.get("vpa") and s.get("vpa_new"):
        data["save_upi"] = {"name": s["payee"], "vpa": s["vpa"]}
    return reply("pay", speak, task=task, ctx=ctx, data=data)


# ---------- SAVE CONTACT ----------
def vcard(name, num):
    return f"BEGIN:VCARD\nVERSION:3.0\nFN:{name}\nTEL;TYPE=CELL:+{num}\nEND:VCARD\n"


def save_step(task, ctx, hi):
    s = task["s"]
    if not s.get("number"):
        return ask_q(task, "number", hi, ctx)
    if not s.get("name"):
        return ask_q(task, "name", hi, ctx, digits=say_digits(s["number"]))
    return save_done(task, ctx, hi)


def save_done(task, ctx, hi, then=None):
    s = task["s"]
    name, num = s["name"], s["number"]
    nm = name.title() if name.isascii() else name
    ctx = dict(ctx or {}, who=name, num=num)
    speak = which(hi, f"{nm} — {say_digits(num)} — Vaani में सेव हो गया। फ़ोन की कॉन्टैक्ट लिस्ट में भी चाहिए तो 'फ़ोन में जोड़ें' दबाइए।",
                  f"Saved {nm}, {say_digits(num)}, in Vaani. To add it to your phone's contacts too, tap 'Add to phone'.")
    data = {"card": "contact", "name": nm, "number": show_num(num), "save_contact": {"name": name.lower(), "number": num},
            "vcf": vcard(nm, num), "vcf_name": re.sub(r"[^A-Za-z0-9ऀ-ॿ]+", "_", nm) + ".vcf"}
    return reply("save", speak, task=then, ctx=ctx, data=data)


# ---------- NUMBER CHECK (+ chained steps) ----------
def check_card(num, hi):
    url = f"https://www.truecaller.com/search/in/{num[-10:]}"
    return {"card": "caller", "number": show_num(num), "lookup_url": url,
            "status": "जाँच नहीं हुई (unverified)" if hi else "Not verified",
            "note": which(hi, "Vaani Truecaller का नतीजा खुद नहीं देख सकती। वहाँ दिखने वाला नाम और spam रिपोर्ट लोगों की दी हुई जानकारी है। अगर कोई रिपोर्ट नहीं है, तब भी नंबर पक्का सुरक्षित नहीं है।",
                          "Vaani can't see Truecaller's result itself. The name and spam reports there come from other users. No reports does not mean the number is safe."),
            "label": "Truecaller पर देखें" if hi else "Look up on Truecaller"}


def chain_step(task, ctx, hi):
    s = task["s"]
    steps = task.setdefault("steps", [])
    if not s.get("number"):
        r = ask_q(dict(task, k="check"), "number", hi, ctx)
        task["need"] = "number"
        r["task"] = task
        return r
    ctx = dict(ctx or {}, num=s["number"])
    while steps:
        st = steps[0]
        if st == "check":
            if not s.get("checked"):
                s["checked"] = "shown"
                task["need"] = "go" if len(steps) > 1 else None
                data = check_card(s["number"], hi)
                if len(steps) > 1:
                    qh, qe = Q["check.go"]
                    sp = which(hi, f"नंबर {say_digits(s['number'])}। Vaani इसे खुद नहीं जाँच सकती, इसलिए Truecaller पर खोलने का बटन दे रही हूं। " + qh,
                               f"Number {say_digits(s['number'])}. Vaani can't verify it by itself, so here is a Truecaller button. " + qe)
                    return reply("task", sp, task=task, ctx=ctx, data=data, listen=True, options=OPTS["check.go"][0 if hi else 1])
                steps.pop(0)
                return reply("check", which(hi, f"नंबर {say_digits(s['number'])}। Vaani इसे खुद नहीं जाँच सकती। Truecaller पर देखिए, और याद रखिए: कोई रिपोर्ट न हो तब भी नंबर पक्का सुरक्षित नहीं है।",
                                            f"Number {say_digits(s['number'])}. Vaani can't verify it itself. Check it on Truecaller, and remember: no reports doesn't mean it's safe."),
                             task=None, ctx=ctx, data=data)
            if s.get("checked") in ("ok", "unsure_ok"):
                steps.pop(0)
                continue
            return None
        if st == "save":
            if not s.get("name"):
                r = ask_q(dict(task, k="save"), "name", hi, ctx, digits=say_digits(s["number"]))
                task["need"] = "name"
                r["task"] = task
                return r
            steps.pop(0)
            rest = dict(task) if steps else None
            res = save_done({"k": "save", "s": {"name": s["name"], "number": s["number"]}}, ctx, hi, then=None)
            if steps:   # do the WhatsApp step in the same turn, as a tap target
                wa = wa_draft(s.get("name"), s["number"], s.get("text") or "", hi)
                res["speak"] = res["speak"].split("।")[0] + "। " + wa["speak"] if hi else res["speak"].split(".")[0] + ". " + wa["speak"]
                res["data"]["wa"] = wa["data"]
                steps.clear()
            return res
        if st == "wa":
            steps.pop(0)
            wa = wa_draft(s.get("name"), s["number"], s.get("text") or "", hi)
            return reply("whatsapp", wa["speak"], task=None, ctx=ctx, data={"card": "wa", **wa["data"]})
    return reply("chat", which(hi, "हो गया।", "Done."), task=None, ctx=ctx)


def wa_draft(name, num, text, hi):
    url = f"https://wa.me/{num}" + (f"?text={q(text)}" if text else "")
    who = (name or show_num(num))
    who = who.title() if who.isascii() else who
    if text:
        sp = which(hi, f"'{text}' तैयार है। भेजने के लिए WhatsApp में Send दबाएँ।", f"'{text}' is ready. Tap Send in WhatsApp to send it.")
    else:
        sp = which(hi, f"{who} की चैट खोलने के लिए नीचे बटन दबाइए।", f"Tap below to open {who}'s chat.")
    return {"speak": sp, "data": {"wa_url": url, "wa_app_url": android_link(url), "wa_label": (f"WhatsApp पर {who}" if hi else f"WhatsApp {who}"), "text": text}}


# ---------- SHOP ----------
SHOP_APPS = {"flipkart": "Flipkart", "amazon": "Amazon", "myntra": "Myntra", "meesho": "Meesho", "google": "Google", "blinkit": "Blinkit", "ajio": "AJIO"}


def shop_urls(app_, query, budget):
    term = query + (f" under {budget}" if budget else "")
    return {"flipkart": f"https://www.flipkart.com/search?q={q(term)}",
            "amazon": f"https://www.amazon.in/s?k={q(query)}" + (f"&rh=p_36%3A-{budget * 100}" if budget else ""),
            "myntra": f"https://www.myntra.com/{q(re.sub(r'[^a-z0-9]+', '-', query.lower()).strip('-'))}" + (f"?rawQuery={q(query)}" ),
            "meesho": f"https://www.meesho.com/search?q={q(term)}", "ajio": f"https://www.ajio.com/search/?text={q(query)}",
            "blinkit": f"https://blinkit.com/s/?q={q(query)}", "google": f"https://www.google.com/search?tbm=shop&q={q(term)}"}[app_]


def shop_step(task, ctx, hi):
    s = task["s"]
    if not s.get("query"):
        task["need"] = "query"
        return reply("task", which(hi, "क्या ढूँढना है?", "What should I look for?"), task=task, ctx=ctx, listen=True)
    if not s.get("app"):
        return ask_q(task, "app", hi, ctx)
    name = SHOP_APPS[s["app"]]
    url = shop_urls(s["app"], s["query"], s.get("budget"))
    web = url
    bud = s.get("budget")
    speak = which(hi, f"{name} पर '{s['query']}'" + (f", {fmt_inr(bud)} रुपये तक" if bud else "") + " दिखा रही हूं।",
                  f"Showing '{s['query']}'" + (f" under {fmt_inr(bud)} rupees" if bud else "") + f" on {name}.")
    ctx = dict(ctx or {}, svc=s["app"], **({"budget": bud} if bud else {}))
    res = reply("shop", speak, task=None, ctx=ctx, url=url)
    res["data"] = {"web_url": web, "label": name}
    return res


# ---------- TRAVEL ----------
def travel_fill(task, text, ctx):
    s, t, need = task["s"], fix_mishear(norm(text)), task.get("need")
    ds = dates_in(text)
    kind = s.get("kind")
    if ds:
        if kind == "hotel":
            if need == "cout" and s.get("cin"):
                s["cout"] = ds[0]
            else:
                s["cin"] = ds[0]
                if len(ds) > 1:
                    s["cout"] = ds[1]
        else:
            if need == "ret" and s.get("date"):
                s["ret"] = ds[0]
            else:
                s["date"] = ds[0]
                if len(ds) > 1:
                    s["ret"] = ds[1]
    n = nights_in(text)
    if kind == "hotel" and n and s.get("cin") and need in ("cout", None):
        s["cout"] = (datetime.fromisoformat(s["cin"]) + timedelta(days=n)).date().isoformat()
    p = pax_in(text)
    if p:
        s["guests" if kind == "hotel" else "pax"] = p
    b = budget_in(text)
    if b is not None and (b == 0 or b >= 100):
        s["budget"] = b
    elif need == "budget":
        a = amount_in(text)
        if a and a >= 100:
            s["budget"] = a
    if need == "basis" or s.get("budget"):
        if re.search(r"\b(per night|ek raat|1 raat|night ka|raat ka|har raat|daily)\b|एक रात|रात का|हर रात", t + " " + text.lower()):
            s["basis"] = "night"
        elif re.search(r"\b(total|poore|pure|whole|sab milake|pura|poora)\b|पूरे|कुल|पूरा", t + " " + text.lower()):
            s["basis"] = "total"
    for code, pat in CLASSES:
        if re.search(pat, t):
            s["cls"] = code
    al = next((a for a in AIRLINES if a in t), None)
    if al:
        s["air"] = al.title()
    elif need == "air" and re.search(r"\b(koi bhi|any|kuch bhi|nahi|no)\b|कोई भी", t + " " + text.lower()):
        s["air"] = "any"
    if need == "cls" and not s.get("cls") and re.search(r"\b(koi bhi|any)\b|कोई भी", t + " " + text.lower()):
        s["cls"] = "any"
    frm, to = route_in(text)
    if kind == "hotel":
        if need == "city" or (to and not s.get("city")):
            city = to or place_clean(t)
            if city:
                s["city"] = city
    else:
        if frm:
            s["frm"] = frm
        if to:
            s["to"] = to
        if need in ("to", "frm") and not (frm or to):
            pc = place_clean(t)
            if pc:
                s[need] = pc
        if kind == "combo" and s.get("to"):
            s["city"] = s["to"]


def travel_step(task, ctx, hi):
    s = task["s"]
    k = s.get("kind", "flight")
    if k == "hotel":
        order = ["city", "cin", "cout", "guests", "budget"]
    elif k == "combo":
        order = ["to", "frm", "date", "ret", "pax"]
    elif k == "train":
        order = ["to", "frm", "date", "pax", "cls"]
    elif k == "bus":
        order = ["to", "frm", "date", "pax"]
    else:
        order = ["to", "frm", "date", "pax", "budget", "air"]
    for slot in order:
        if s.get(slot) in (None, ""):
            return ask_q(task, slot, hi, ctx)
    if k == "hotel" and s.get("budget") and not s.get("basis"):
        return ask_q(task, "basis", hi, ctx, b=fmt_inr(s["budget"]))
    return travel_done(task, ctx, hi)


def travel_done(task, ctx, hi):
    s = task["s"]
    k = s.get("kind", "flight")
    links, lines = [], []
    pax = s.get("pax") or s.get("guests") or 1
    if k in ("flight", "combo"):
        qtxt = f"Flights from {s['frm']} to {s['to']} on {s['date']}" + (f" returning {s['ret']}" if s.get("ret") else "") + f" for {pax} adults"
        if s.get("air") and s["air"] != "any":
            qtxt += f" {s['air']}"
        links.append({"label": "Google Flights", "url": "https://www.google.com/travel/flights?q=" + q(qtxt)})
        lines.append(which(hi, f"✈️ {s['frm']} → {s['to']}, {nice_date(s['date'], hi)}" + (f", वापसी {nice_date(s.get('ret'), hi)}" if s.get("ret") else "") + f", {pax} यात्री",
                           f"✈️ {s['frm']} → {s['to']}, {nice_date(s['date'], hi)}" + (f", back {nice_date(s.get('ret'), hi)}" if s.get("ret") else "") + f", {pax} " + ("person" if pax == 1 else "people")))
    if k in ("hotel", "combo"):
        city = s.get("city") or s.get("to")
        cin = s.get("cin") or s.get("date")
        cout = s.get("cout") or s.get("ret")
        nights = max(1, (datetime.fromisoformat(cout) - datetime.fromisoformat(cin)).days) if cin and cout else 1
        per_night = None
        if k == "hotel" and s.get("budget"):
            per_night = s["budget"] if s.get("basis") == "night" else max(500, s["budget"] // nights)
        bk = f"https://www.booking.com/searchresults.html?ss={q(city)}&checkin={cin}&checkout={cout}&group_adults={s.get('guests') or pax}&no_rooms=1"
        if per_night:
            bk += f"&nflt={q(f'price=INR-min-{per_night}-1')}"
        links.append({"label": "Booking.com", "url": bk})
        links.append({"label": "Google Hotels", "url": "https://www.google.com/search?q=" + q(f"hotels in {city} {cin} to {cout}")})
        lines.append(which(hi, f"🏨 {city}, {nice_date(cin, hi)} – {nice_date(cout, hi)} ({nights} रात), {s.get('guests') or pax} लोग" + (f", ₹{fmt_inr(per_night)}/रात तक" if per_night else ""),
                           f"🏨 {city}, {nice_date(cin, hi)} – {nice_date(cout, hi)} ({nights} nights), {s.get('guests') or pax} guests" + (f", up to ₹{fmt_inr(per_night)}/night" if per_night else "")))
    if k == "train":
        links.append({"label": "IRCTC", "url": "https://www.irctc.co.in/nget/train-search"})
        links.append({"label": "Google", "url": "https://www.google.com/search?q=" + q(f"trains from {s['frm']} to {s['to']} on {s['date']}")})
        lines.append(which(hi, f"🚆 {s['frm']} → {s['to']}, {nice_date(s['date'], hi)}, {pax} यात्री" + (f", {s['cls']}" if s.get("cls") not in (None, "any") else ""),
                           f"🚆 {s['frm']} → {s['to']}, {nice_date(s['date'], hi)}, {pax} " + ("person" if pax == 1 else "people") + (f", {s['cls']}" if s.get("cls") not in (None, "any") else "")))
    if k == "bus":
        slug = lambda x: re.sub(r"[^a-z0-9]+", "-", (x or "").lower()).strip("-")
        links.append({"label": "redBus", "url": f"https://www.redbus.in/bus-tickets/{slug(s['frm'])}-to-{slug(s['to'])}"})
        lines.append(f"🚌 {s['frm']} → {s['to']}, {nice_date(s['date'], hi)}, {pax}")
    bud = s.get("budget")
    if bud:
        lines.append(which(hi, f"💰 बजट: ₹{fmt_inr(bud)}" + (" (फ्लाइट + होटल मिलाकर)" if k == "combo" else (" (एक रात)" if s.get("basis") == "night" else "")),
                           f"💰 Budget: ₹{fmt_inr(bud)}" + (" (flight + hotel together)" if k == "combo" else (" (per night)" if s.get("basis") == "night" else ""))))
    warn = which(hi, "दाम और सीटें Vaani ने जाँची नहीं हैं (असली दाम उसी साइट पर दिखेंगे)। बुकिंग और भुगतान उसी साइट या ऐप में होगा।",
                 "Vaani has not verified prices or availability (the site shows the real price). Booking and payment happen inside that site or app.")
    if k == "combo" and bud:
        warn += which(hi, f" दोनों का कुल दाम ₹{fmt_inr(bud)} से ज़्यादा न हो, ये ध्यान रखिए।", f" Keep the two together under ₹{fmt_inr(bud)}.")
    speak = which(hi, "सब जानकारी मिल गई। " + "। ".join(lines[:2]).replace("✈️ ", "").replace("🏨 ", "").replace("🚆 ", "").replace("💰 ", "") + "। नीचे से विकल्प देखिए। " + warn,
                  "Got everything. " + ". ".join(lines[:2]).replace("✈️ ", "").replace("🏨 ", "").replace("🚆 ", "").replace("💰 ", "") + ". See the options below. " + warn)
    return reply("travel", speak, task=None, ctx=ctx, data={"card": "travel", "lines": lines, "links": links, "warn": warn,
                                                             "title": {"flight": "फ्लाइट" if hi else "Flight", "hotel": "होटल" if hi else "Hotel",
                                                                       "combo": "फ्लाइट + होटल" if hi else "Flight + hotel", "train": "ट्रेन" if hi else "Train",
                                                                       "bus": "बस" if hi else "Bus"}[k]})


# ---------- GITHUB repo ----------
def gh_client():
    return os.getenv("GITHUB_CLIENT_ID", "").strip()


def repo_step(task, ctx, hi, token):
    s = task["s"]
    if not s.get("name"):
        return ask_q(task, "name", hi, ctx)
    if not s.get("vis"):
        return ask_q(task, "vis", hi, ctx)
    if not token:
        if not gh_client():
            url = f"https://github.com/new?name={q(s['name'])}&visibility={s['vis']}"
            return reply("repo", which(hi, f"GitHub से जुड़ना अभी सेट नहीं है। इसलिए '{s['name']}' नाम भरकर GitHub का New repository पेज खोल रही हूं। वहाँ Create दबाइए। Repo तभी बनेगा।",
                                       f"GitHub sign-in isn't set up yet, so I'm opening GitHub's New repository page with '{s['name']}' filled in. Tap Create there; it isn't created until you do."),
                         task=None, ctx=dict(ctx, svc="github"), url=url, app_url=None)
        import httpx
        try:
            r = httpx.post("https://github.com/login/device/code", data={"client_id": gh_client(), "scope": "repo"},
                           headers={"Accept": "application/json"}, timeout=6).json()
            task["need"] = "_auth"
            return reply("task", which(hi, f"पहले अपना GitHub जोड़ना होगा। नीचे बटन दबाइए और यह कोड डालिए: {' '.join(r['user_code'])}।",
                                       f"First connect your GitHub. Tap the button below and enter this code: {r['user_code']}."),
                         task=task, ctx=ctx, data={"card": "gh_auth", "code": r["user_code"], "verify_url": r["verification_uri"],
                                                   "device_code": r["device_code"], "interval": r.get("interval", 5)})
        except Exception as e:
            print("github device flow failed:", e)
            return reply("repo", which(hi, "GitHub से अभी जुड़ नहीं पाई। Repo नहीं बना। थोड़ी देर बाद फिर कोशिश कीजिए।",
                                       "Couldn't reach GitHub right now. The repo was not created. Please try again later."), task=task, ctx=ctx)
    import httpx
    try:
        r = httpx.post("https://api.github.com/user/repos", json={"name": s["name"], "private": s["vis"] == "private"},
                       headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"}, timeout=8)
    except Exception as e:
        print("github create failed:", e)
        return reply("repo", which(hi, "GitHub से जवाब नहीं आया। Repo बना या नहीं, पक्का नहीं है। GitHub खोलकर देख लीजिए।",
                                   "GitHub didn't answer, so I can't confirm the repo was created. Please check on GitHub."),
                     task=None, ctx=ctx, url="https://github.com/new", app_url=None)
    if r.status_code == 201:
        u = r.json()["html_url"]
        return reply("repo", which(hi, f"GitHub ने '{s['name']}' बना दिया।", f"GitHub created '{s['name']}'."),
                     task=None, ctx=dict(ctx, svc="github"), data={"card": "answer", "question": "GitHub", "answer": u, "more_url": u,
                                                                   "more_label": "Repo खोलें" if hi else "Open repo"})
    if r.status_code == 422:
        s.pop("name", None)
        return reply("task", which(hi, f"'{task['s'].get('old', '')}' इस नाम का repo पहले से है, या नाम सही नहीं है। कोई दूसरा नाम बोलिए।".replace("''", ""),
                                   "A repo with that name already exists or the name isn't allowed. Please say another name."),
                     task=dict(task, need="name"), ctx=ctx, listen=True)
    if r.status_code in (401, 403):
        return reply("repo", which(hi, "GitHub की अनुमति खत्म हो गई है। फिर से जोड़ना होगा। Repo नहीं बना।",
                                   "GitHub permission expired. Please connect again. The repo was not created."),
                     task=dict(task, need="vis"), ctx=ctx, data={"gh_logout": True})
    return reply("repo", which(hi, f"GitHub ने मना किया ({r.status_code})। Repo नहीं बना।", f"GitHub refused ({r.status_code}). The repo was not created."),
                 task=None, ctx=ctx)


# ---------- the dispatcher ----------
def step(task, ctx, hi, token=None):
    k = task["k"]
    if k == "pay":
        return pay_step(task, ctx, hi)
    if k == "save":
        return save_step(task, ctx, hi)
    if k == "chain":
        return chain_step(task, ctx, hi)
    if k == "shop":
        return shop_step(task, ctx, hi)
    if k == "travel":
        return travel_step(task, ctx, hi)
    if k == "repo":
        return repo_step(task, ctx, hi, token)
    if k == "scam":
        return ask_q(task, "message", hi, ctx)
    return None


def new_request(text, ctx):
    """True when the reply is clearly a fresh command, not an answer to the open question."""
    if detect_task(text, ctx):
        return True
    p = rule_parse(text)
    return bool(p) and p.get("intent") not in ("search", "chat", "clarify", "open_url") or \
        bool(re.search(ASK_TRIGGER, fix_mishear(norm(text)) + " " + text))


def continue_task(task, text, ctx, hi, token=None):
    """Use the reply in the context of the open task. Returns None if the reply is really a new request."""
    k, need, s = task["k"], task.get("need"), task.setdefault("s", {})
    t = fix_mishear(norm(text))
    low = text.lower()
    has_info = bool(amount_in(text) or dates_in(text) or norm_number(text) or vpa_in(text))
    # 1) cancel: clear everything so a later "haan" can't trigger it
    if re.search(CANCEL, t + " " + low) or (re.search(NO, t + " " + low) and not has_info and need not in ("go", "unsure", "air", "budget", "cls") and len(t.split()) <= 3):
        return reply("chat", which(hi, "ठीक है, रहने दिया। कुछ नहीं किया गया।", "Okay, cancelled. Nothing was done."), task=None, ctx=ctx,
                     data={"card": "stopped"})
    # 2) "badal do": which detail?
    if re.search(CHANGE, t + " " + low) and not has_info and need != "_which":
        opts = SLOT_NAMES.get(k, [])
        task["need"] = "_which"
        labels = [o[1] if hi else o[2] for o in opts if k != "travel" or o[0] in s]
        return reply("task", (Q["change"][0] if hi else Q["change"][1]).format(opts=", ".join(labels)), task=task, ctx=ctx,
                     listen=True, options=labels[:5])
    if need == "_which":
        for slot, lh, le in SLOT_NAMES.get(k, []):
            if lh in text or le in t or slot in t:
                s.pop(slot, None)
                if slot == "payee":
                    s.pop("vpa", None), s.pop("picked", None)
                return step(task, ctx, hi, token) if k != "travel" else ask_q(task, slot, hi, ctx)
        task["need"] = None
    # 3) fill details from the reply (any detail can be corrected at any time)
    if k == "pay":
        before = dict(s)
        if need == "vpa":
            v = vpa_in(text)
            if v:
                s["vpa"], s["vpa_new"] = v, True
        pay_fill(task, text, ctx)
        if need == "ready" and s == before and re.search(YES, t + " " + low):
            return reply("pay", which(hi, f"नीचे वाला बटन दबाइए, पैसे वहीं से जाएंगे। PIN खुद डालिए।", "Tap the button below; the payment happens there. Enter your PIN yourself."),
                         task=task, ctx=ctx)
        if s == before and new_request(text, ctx):
            return None
        if s.get("payee") != before.get("payee"):
            s.pop("vpa", None) if not vpa_in(text) else None
            s.pop("picked", None) if need != "pick" else None
        return pay_step(task, ctx, hi)
    if k == "save":
        if need == "number" or (need == "name" and re.search(r"\d{6}", text.translate(DEV_DIGITS))):
            n = number_in(text, ctx)
            if n:
                s["number"] = n
                if need == "name":
                    return save_step(task, ctx, hi)
            elif need == "number":
                return reply("task", which(hi, "नंबर समझ नहीं आया। दस अंक धीरे-धीरे बोलिए।", "I didn't catch the number. Please say the 10 digits slowly."),
                             task=task, ctx=ctx, listen=True)
        elif need == "name":
            if new_request(text, ctx):
                return None
            nm = re.sub(r"\b(naam|name|se|save|karo|kar do|is|as|ka|ke|ki|hai|rakho|rakh do|mera|meri|mere)\b|नाम|से|सेव|करो|रखो", " ", low)
            nm = re.sub(r"\s+", " ", nm).strip(" .,")
            if not nm:
                return save_step(task, ctx, hi)
            s["name"] = nm
        return save_step(task, ctx, hi)
    if k == "chain":
        if need == "number":
            n = number_in(text, ctx)
            if n:
                s["number"] = n
            return chain_step(task, ctx, hi)
        if need == "name":
            s["name"] = re.sub(r"\s+", " ", re.sub(r"\b(naam|name|se|save|karo|is|as)\b|नाम|से|सेव|करो", " ", low)).strip(" .,")
            return chain_step(task, ctx, hi)
        if need in ("go", "unsure"):
            if re.search(r"\b(pata nahi|maloom nahi|not sure|dont know|don't know|unsure|samajh nahi)\b|पता नहीं|मालूम नहीं|समझ नहीं", t + " " + low):
                task["need"] = "unsure"
                qh, qe = Q["check.unsure"]
                return reply("task", which(hi, qh, qe), task=task, ctx=ctx, listen=True, options=OPTS["check.unsure"][0 if hi else 1])
            if re.search(NO, t + " " + low):
                return reply("chat", which(hi, "ठीक है, मैंने आगे कुछ नहीं किया। उस नंबर से सावधान रहिए।", "Okay, I stopped there. Be careful with that number."),
                             task=None, ctx=ctx, data={"card": "stopped"})
            if re.search(YES, t + " " + low):
                s["checked"] = "ok" if need == "go" else "unsure_ok"
                task["need"] = None
                return chain_step(task, ctx, hi)
            return reply("task", which(hi, "हाँ या नहीं बोलिए। नंबर ठीक लगा?", "Please say yes or no. Did the number look okay?"),
                         task=task, ctx=ctx, listen=True, options=OPTS["check.go"][0 if hi else 1])
        return chain_step(task, ctx, hi)
    if k == "shop":
        app_ = next((a for a in SHOP_APPS if re.search(r"\b" + a + r"\b", t)), None)
        if app_:
            s["app"] = app_
        b = parse_budget(t)
        if b:
            s["budget"] = b
        if not app_ and new_request(text, ctx):
            return None
        if need == "query" and not app_:
            s["query"] = strip_words(t, ["search", "find", "show", "dikhao", "dhundo", "for", "me"]) or t
        if not app_ and need == "app":
            if rule_parse(text) is not None:
                return None
            return ask_q(task, "app", hi, ctx)
        return shop_step(task, ctx, hi)
    if k == "travel":
        before = json.dumps(s, sort_keys=True)
        travel_fill(task, text, ctx)
        if json.dumps(s, sort_keys=True) == before:
            if need == "budget" and re.search(NO + "|" + r"\b(koi bhi|any)\b", t + " " + low):
                s["budget"] = 0
            elif new_request(text, ctx) and not re.search(YES, t):
                return None
            else:
                return reply("task", which(hi, "माफ़ कीजिए, समझ नहीं आया। ", "Sorry, I didn't get that. ") + ask_q(task, need or "to", hi, ctx)["speak"],
                             task=task, ctx=ctx, listen=True, options=ask_q(task, need or "to", hi, ctx)["data"]["options"])
        return travel_step(task, ctx, hi)
    if k == "repo":
        if need == "_auth":
            return repo_step(task, ctx, hi, token)
        if need == "vis" or re.search(r"\b(public|private|praivet|pablik)\b|पब्लिक|प्राइवेट", t + " " + low):
            if re.search(r"\b(private|praivet|privet|niji)\b|प्राइवेट|निजी", t + " " + low):
                s["vis"] = "private"
            elif re.search(r"\b(public|pablik|sabke liye)\b|पब्लिक|सबके", t + " " + low):
                s["vis"] = "public"
        if need == "name" and not s.get("name"):
            nm = re.sub(r"\b(naam|name|named|called|repo|repository|rakho|rakh do|ka|hai|is|it|call)\b|नाम|रखो", " ", text, flags=re.I)
            nm = re.sub(r"[^A-Za-z0-9._\- ]", " ", nm).strip()
            nm = re.sub(r"\s+", "-", nm).strip("-")
            if nm:
                s["name"] = nm
        return repo_step(task, ctx, hi, token)
    if k == "scam":
        if re.search(r"chipka|paste|चिपका", t + " " + low):
            return reply("task", which(hi, "ऊपर वाले बॉक्स में मैसेज चिपकाइए और 'जांचें' दबाइए।", "Paste the message in the box and tap Check."),
                         task=None, ctx=ctx, data={"open_sheet": True})
        if re.search(r"padh|sunau|read|पढ़|सुना", t + " " + low) and len(t.split()) <= 4:
            return reply("task", which(hi, "ठीक है, मैसेज पढ़िए। मैं सुन रही हूं।", "Okay, read the message. I'm listening."),
                         task=task, ctx=ctx, listen=True)
        res = scam_check(text, hi)
        res["task"], res["ctx"] = None, ctx
        return res
    return None


# ---------- spotting new multi-step tasks in a fresh sentence ----------
def detect_task(text, ctx):
    t = fix_mishear(norm(text))
    low = text.lower().translate(DEV_DIGITS)
    ctx = ctx or {}
    # GitHub follow-ups: "make a repo named Nexora" (after "open GitHub")
    if re.search(r"\b(repo|repository|repositry)\b|रिपॉजिटरी|रिपो", t + " " + low) and \
            re.search(r"\b(make|create|new|bana|banao|banado|bana do)\b|बनाओ|बना दो|बनाइए", t + " " + low):
        m = re.search(r"([A-Za-z0-9._\-]+)\s+(?:naam|name)\s+(?:ka|ki|ke|se)\b", text, re.I) or re.search(r"\b(?:named|called|name)\s+([A-Za-z0-9._\-]+)", text, re.I) or \
            re.search(r"\brepo(?:sitory)?\s+([A-Za-z0-9._\-]{2,})\b", text, re.I)
        name = m.group(1) if m and m.group(1).lower() not in ("a", "the", "new", "ek", "banao", "named", "called", "bana", "banado", "ka", "ki", "ke", "se") else None
        vis = "private" if re.search(r"private|प्राइवेट", low) else ("public" if re.search(r"public|पब्लिक", low) else None)
        return {"k": "repo", "s": {k: v for k, v in {"name": name, "vis": vis}.items() if v}}
    num = norm_number(text) or (ctx.get("num") if re.search(SAME_NUM, low) else None)
    wants_check = re.search(r"\b(check|jaanch|janch|verify|kaun hai|kiska|truecaller|spam|fraud number)\b|जांच|जाँच|किसका|कौन है", t + " " + low)
    wants_save = re.search(r"\b(save|sev|add)\b|सेव", t + " " + low)
    wants_wa = re.search(r"\b(whatsapp|message|msg)\b|व्हाट्सएप", t + " " + low)
    is_number_talk = num or re.search(r"\b(number|nambar|no)\b|नंबर", t + " " + low)
    # "Ye number check karo. Agar theek lage toh Ravi naam se save karo aur WhatsApp par 'Hello' bhejo."
    if is_number_talk and wants_check and not re.search(r"\b(message|sms|msg|link)\b", t) or (is_number_talk and wants_check and wants_save):
        steps = ["check"]
        s = {"number": num} if num else {}
        if wants_save:
            steps.append("save")
            m = re.search(r"([a-zऀ-ॿ]+)\s+(?:naam|name|नाम)\s+(?:se|से)", low) or re.search(r"\b(?:as|naam)\s+([a-zऀ-ॿ]+)", low)
            if m and m.group(1) not in NAME_STOP:
                s["name"] = m.group(1)
        if wants_wa:
            steps.append("wa")
            m = re.search(r"['\"‘’“”]([^'\"‘’“”]+)['\"‘’“”]", text) or re.search(r"\b(?:saying|likho|bolo)\s+(.+)$", low)
            if m:
                s["text"] = m.group(1).strip()
        return {"k": "chain", "s": s, "steps": steps}
    # a bare number, or "ye number save karo" -> ask the name (read the digits back)
    digits_only = re.sub(r"[\s\-+]", "", low)
    if (num and re.fullmatch(r"\d{10,13}", digits_only)) or (wants_save and is_number_talk and not wants_wa and not re.search(UPI_RE, low)):
        if not re.search(r"\b(upi)\b", t):
            m = re.search(r"([a-z\u0900-\u097F]+)\s+(?:naam|name|नाम)\s+(?:se|से)", low) or \
                re.search(r"\bas\s+([a-z\u0900-\u097F]+)", low) or \
                re.search(r"([a-z\u0900-\u097F]+)\s+(?:ka|ki|ke|का|की)?\s*(?:number|nambar|नंबर)", low)
            bad = ("ye", "is", "yeh", "wahi", "wohi", "vahi", "same", "that", "this", "my", "mera", "usi", "isi", "yahi", "वही", "ये", "यह", "इस")
            name = m.group(1) if m and m.group(1) not in NAME_STOP and m.group(1) not in bad else None
            return {"k": "save", "s": {k: v for k, v in {"number": num, "name": name}.items() if v}}
    # "Mera WhatsApp message check karo" (no message given yet) -> ask for it
    if re.search(r"\b(check|jaanch|janch|dekho|dekh lo|verify)\b|जांच|जाँच|देखो", t + " " + low) and \
            re.search(r"\b(message|messages|sms|msg|mail|email|whatsapp)\b|मैसेज|मेसेज", t + " " + low) and len(t.split()) <= 8:
        sc = scam_check(text, False)
        if sc["data"]["level"] == "safe" or not sc["data"]["reasons"]:
            return {"k": "scam", "s": {}}
    # "Ravi ke UPI ravi@okaxis save karo"
    v = vpa_in(text)
    if v and wants_save:
        m = re.search(r"^([a-zऀ-ॿ ]+?)\s+(?:ka|ki|ke|का|की)\s+upi", low)
        return {"k": "_save_upi", "s": {"name": (m.group(1).strip() if m else None), "vpa": v}}
    # payments
    if re.search(PAY_VERB, t + " " + low) and not re.search(NOT_PAY, t) and \
            not (re.search(QUESTION, t + " " + low) and not amount_in(text)) and \
            (amount_in(text) or re.search(r"rupa|rupee|rs\b|₹|रुप|paise|पैसे|paytm|phonepe|phone pe|gpay|google pay|upi|पेटीएम", low + " " + t)):
        task = {"k": "pay", "s": {}}
        pay_fill(task, text, ctx)
        return task
    # travel
    combo = re.search(r"\b(flight|flights|hawai)\b", t) and re.search(r"\b(hotel|hotels|stay|room)\b", t)
    if combo or re.search(r"\b(flight|flights|plane|hawai jahaz|hawai)\b|फ्लाइट", t + " " + low) and re.search(r"\b(book|booking|ticket|plan|manage|chahiye|dekho|search|find|karo|jana)\b|बुक", t + " " + low) \
            or re.search(r"\b(train|rail|irctc)\b|ट्रेन", t + " " + low) and re.search(r"\b(book|booking|ticket|tickets|chahiye|karo)\b|टिकट|बुक", t + " " + low) \
            or re.search(r"\bbus\b|बस", t + " " + low) and re.search(r"\b(ticket|tickets|book|booking)\b|टिकट", t + " " + low):
        kind = "combo" if combo else ("flight" if re.search(r"flight|plane|hawai|फ्लाइट", t + " " + low) else
                                      ("train" if re.search(r"train|rail|irctc|ट्रेन", t + " " + low) else "bus"))
        task = {"k": "travel", "s": {"kind": kind}}
        travel_fill(task, text, ctx)
        return task
    if re.search(r"\b(hotel|hotels|room|stay|lodge|resort|homestay|oyo)\b|होटल", t + " " + low) and \
            not re.search(r"\b(near me|nearby|paas)\b", t):
        task = {"k": "travel", "s": {"kind": "hotel"}}
        travel_fill(task, text, ctx)
        if not task["s"].get("city"):
            pc = place_clean(re.sub(r"\b(hotel|hotels|room|stay|lodge|resort|homestay|oyo|in|at|best|good|cheap|find|show|me|batao|dikhao|chahiye)\b", " ", t))
            if pc:
                task["s"]["city"] = pc
        return task
    # shopping without an app: remember the query, ask which app
    named_shop = next((a for a in ["flipkart", "amazon", "myntra", "meesho", "ajio"] if re.search(r"\b" + a + r"\b", t)), None)
    if named_shop and re.search(r"^(search|find|show|dhundo|dikhao|khojo)\b|\b(search|find|dhundo|dikhao|khojo)$", t):
        item = strip_words(drop_budget(t), ["search", "find", "show", "dhundo", "dikhao", "khojo", "me", "for", "on", "in", "par", "pe",
                                            "flipkart", "amazon", "myntra", "meesho", "ajio", "app", "karo"])
        if item:
            b = parse_budget(t)
            return {"k": "shop", "s": {"query": item, "app": named_shop, **({"budget": b} if b else {})}}
    shopish = re.search(r"^(search|find|show|dhundo|dikhao|khojo)\b|\b(search|find|dhundo|dikhao|khojo)$|\b(buy|kharidna|kharid|mangana|mangao|order)\b|खरीद|मंगा", t) or re.search(r"खरीद|मंगा|ढूंढ|ढूँढ|दिखाओ", low)
    if shopish and not re.search(r"\b(flipkart|amazon|meesho|myntra|ajio|blinkit|google|youtube|spotify|maps|swiggy|zomato|zepto|instamart|bigbasket|1mg|pharmeasy|netflix|prime|hotstar)\b", t) \
            and not re.search(QUESTION, t + " " + low) and not re.search(r"\b(food|khana|pizza|biryani|medicine|dawai|dawa|grocery|ration|cab|taxi|ticket)\b", t):
        budget = parse_budget(t)
        item = strip_words(drop_budget(t), ["search", "find", "show", "dhundo", "dikhao", "khojo", "me", "for", "buy", "kharidna", "kharid",
                                            "mangana", "mangao", "order", "karo", "hai", "chahiye", "i", "want", "to", "a", "an", "some", "online"])
        if item and len(item.split()) <= 8:
            return {"k": "shop", "s": {"query": item, **({"budget": budget} if budget else {})}}
    return None


# =====================================================================================
#  "HEY VAANI" + "THIS": wake phrase, stop words, and requests about the item in front of the user
#  (a shared / pasted / selected message, Vaani's own YouTube results, a price, a hotel listing).
#  Vaani never guesses what the user received: if it can't see the item, it asks for it.
# =====================================================================================
WAKE_RE = (r"^\s*(?:(?:hey|hello|helo|hallo|hi|ok|okay|hay|he|हे|हेलो|हैलो|हेल्लो|हाय|ओके)\s*[,!.]?\s*"
           r"(?:vaani|vani|wani|baani|bani|vaanee|vaniji|वाणी|वानी|बानी|वाणि)|(?:vaani|vaanee|वाणी))"
           r"(?![a-zऀ-ॿ])[\s,!.।:?\-]*")
STOP_ALL = (r"^\s*(bas|bas karo|bas kar|bas kar do|bas vaani|stop|stop it|stop vaani|vaani stop|ruko|ruk jao|ruko vaani|"
            r"chup|chup ho jao|band karo|that's all|thats all|enough)\s*[.!।]*$|^\s*(बस|बस करो|बस कर दो|रुको|रुक जाओ|स्टॉप|चुप|बंद करो)\s*[.!।]*$")


def strip_wake(text):
    """('hey vaani, youtube par bhajan search karo') -> (True, 'youtube par bhajan search karo')"""
    m = re.match(WAKE_RE, text or "", re.I)
    if not m:
        return False, (text or "").strip()
    return True, text[m.end():].strip()


OTPISH = r"(otp|o\.t\.p|pin|cvv|password|passcode|code|ओटीपी|पिन|कोड|पासवर्ड)"


def redact(text):
    """Keep OTPs / PINs out of logs and storage: mask 4-8 digit codes when the text is about OTP/PIN/codes."""
    t = text or ""
    if re.search(OTPISH, t, re.I):
        t = re.sub(r"(?<!\d)\d{4,8}(?!\d)", "••••", t.translate(DEV_DIGITS))
    return t


THIS_WORD = (r"\b(this|that|it|ye|yeh|yah|is|isko|ise|iska|iski|isme|ismein|wo|woh|vo|us|usko|uska|upar wala|wala)\b|"
             + DV("ये|यह|इस|इसे|इसको|इसका|इसकी|इसमें|वो|वह|उस|उसे|उसको"))
CHECK_WORD = (r"\b(fraud|scam|dhokha|fake|farzi|sahi|asli|sach|check|jaanch|janch|samjhao|samjha do|samjhaiye|explain|understand|"
              r"help|madad|kya karu|kya karun|kya karna|what to do|what should i do|matlab|safe|real|genuine|bataiye|batao)\b|"
              r"धोखा|फ्रॉड|फर्जी|सही|असली|जांच|जाँच|समझाओ|समझा दो|मदद|क्या करूं|क्या करूँ|मतलब|बताओ|बताइए")
AFTER_RE = [
    ("otp", r"(otp|pin|cvv|password|ओटीपी|पिन|पासवर्ड).{0,25}(de diya|de di|bata diya|bata di|share kar|share kiya|daal diya|dal diya|gave|shared|told|entered|दे दिया|दे दी|बता दिया|बता दी|डाल दिया)"
            r"|(de diya|bata diya|gave|shared|told|दे दिया|बता दिया).{0,20}(otp|pin|ओटीपी|पिन)"),
    ("money", r"(paise|paisa|money|rupaye|amount|पैसे|पैसा|रुपये).{0,25}(bhej diye|bhej diya|de diye|transfer|sent|paid|भेज दिए|भेज दिया|दे दिए)"
              r"|(pay kar diya|payment kar diya|maine pay|i paid|i sent)"),
    ("app", r"(anydesk|teamviewer|quick ?support|app|apk|ऐप).{0,25}(install|daal li|dal liya|download|डाउनलोड|इंस्टॉल)"),
    ("link", r"(link|लिंक).{0,25}(daba diya|dabaa diya|click|khol diya|open|press|दबा दिया|खोल दिया|क्लिक)"),
    ("details", r"(card|aadhaar|pan|account|details|जानकारी|कार्ड|आधार).{0,25}(de diya|bhar diya|daal diya|share|bata diya|दे दिया|भर दिया|बता दिया)"),
]
ORD = [(1, r"\b(pehla|pehle|pahla|pahle|first|1st|ek number)\b|पहला|पहले|पहली"), (2, r"\b(doosra|dusra|doosre|dusre|second|2nd|do number)\b|दूसरा|दूसरे|दूसरी"),
       (3, r"\b(teesra|tisra|teesre|third|3rd)\b|तीसरा|तीसरे|तीसरी"), (4, r"\b(chautha|chauthe|fourth|4th)\b|चौथा|चौथे"),
       (5, r"\b(paanchva|panchva|fifth|5th)\b|पांचवां|पाँचवाँ")]


def msg_label(text, hi):
    t = (text or "").lower()
    for pat, h, e in [(r"bank|sbi|hdfc|icici|axis|kotak|a/c|account|khata|खाता|बैंक|upi", "बैंक वाला", "the bank one"),
                      (r"deliver|courier|parcel|order|shipment|amazon|flipkart|dtdc|india post|डिलीवरी|पार्सल", "डिलीवरी वाला", "the delivery one"),
                      (r"electric|bijli|बिजली|power|light bill", "बिजली वाला", "the electricity one"),
                      (r"lottery|prize|kbc|won|reward|इनाम|लॉटरी", "इनाम वाला", "the prize one"),
                      (r"job|work from home|part time|task|salary|नौकरी", "नौकरी वाला", "the job one"),
                      (r"kyc|pan|aadhaar|आधार|केवाईसी", "KYC वाला", "the KYC one"),
                      (r"police|cbi|customs|arrest|पुलिस", "पुलिस वाला", "the police one"),
                      (r"otp|ओटीपी", "OTP वाला", "the OTP one")]:
        if re.search(pat, t):
            return h if hi else e
    words = re.findall(r"\w+", text or "")[:3]
    return ("'" + " ".join(words) + "…' वाला") if hi else ("the '" + " ".join(words) + "…' one")


REQ_ITEMS = contextvars.ContextVar("REQ_ITEMS", default=[])


def item_by_id(i):
    return next((x for x in (REQ_ITEMS.get() or []) if x.get("id") == i), None)


def ask_share(hi, ctx, kind="message"):
    q_ = which(hi, "मैसेज को Vaani के साथ शेयर कीजिए या यहाँ पेस्ट कीजिए। मैं देखकर बताऊँगी।",
               "Share the message with Vaani or paste it here. I'll look at it and tell you.") if kind == "message" else \
        which(hi, "Vaani को यह स्क्रीन नहीं दिखती। उसकी जानकारी शेयर या पेस्ट कीजिए, मैं देखकर बताऊँगी।",
              "Vaani can't see that screen. Share or paste its details and I'll check.")
    return reply("task", q_, task={"k": "scam", "s": {}, "need": "message"}, ctx=ctx, listen=True,
                 options=OPTS["scam.message"][0 if hi else 1], data={"share_needed": True})


def explain_item(item, hi, ctx, question=""):
    """3-part answer about a specific message: how suspicious, the clue in THIS message, what to do next."""
    sc = scam_check(item["text"], hi)
    d = sc["data"]
    lvl = d["level"]
    clue = ""
    if d["reasons"]:
        r = d["reasons"][:2]
        clue = which(hi, "इसमें " + " और ".join(x.rstrip("।") for x in r) + "।", "In this message: " + " and ".join(r).lower() + ".")
    if lvl == "danger":
        head = which(hi, "यह धोखा लगता है।", "This looks like a fraud.")
    elif lvl == "caution":
        head = which(hi, "यह शायद विज्ञापन या स्पैम है।", "This is probably spam or an advert.")
    elif lvl == "unknown":
        head = which(hi, "इतने से पक्का नहीं कह सकती।", "I can't be sure from this much.")
    else:
        head = which(hi, "इसमें धोखे के साफ़ निशान नहीं दिखे।", "I don't see clear signs of fraud in this.")
    nxt = d["advice"][0] if d["advice"] else ""
    if lvl == "danger" and re.search(r"otp|ओटीपी", " ".join(d["reasons"]).lower() + (item["text"] or "").lower()):
        nxt = which(hi, "OTP मत बताइए। बैंक के ऑफ़िशियल ऐप से अपना खाता जाँचिए।", "Don't share the OTP. Check your account in the bank's official app.")
    if lvl == "safe" and groq_key() and re.search(r"samjha|explain|understand|matlab|समझा|मतलब", question.lower()):
        try:
            nxt = groq_chat([{"role": "system", "content": DOC_SYSTEM.format(lang="simple Hindi in Devanagari" if hi else "simple English")},
                             {"role": "user", "content": item["text"][:1500]}], max_tokens=160, timeout=8).strip()
        except Exception as e:
            print("explain failed:", e)
    sc["speak"] = " ".join(x for x in [head, clue, nxt] if x)
    d["title"] = d["title"]
    d["item_id"] = item.get("id")
    ctx = dict(ctx or {}, last_msg={"id": item.get("id"), "label": item.get("label") or msg_label(item["text"], hi), "level": lvl})
    sc["ctx"], sc["task"] = ctx, None
    return sc


AFTER_STEPS = {
    "otp": (["अभी अपने बैंक की ऑफ़िशियल हेल्पलाइन पर कॉल करके कार्ड और UPI ब्लॉक करवाइए (नंबर बैंक के ऐप या कार्ड के पीछे लिखा होता है, मैसेज में दिया नंबर नहीं)।",
             "1930 पर कॉल कीजिए या cybercrime.gov.in पर शिकायत कीजिए।", "UPI PIN और नेट बैंकिंग पासवर्ड बदलिए।"],
            ["Call your bank's official helpline now and block your card and UPI (the number in the bank's app or on your card, not the one in the message).",
             "Call 1930 or file a complaint at cybercrime.gov.in.", "Change your UPI PIN and net banking password."]),
    "money": (["तुरंत 1930 पर कॉल कीजिए। जितनी जल्दी, पैसा रुकने की उम्मीद उतनी ज़्यादा।", "अपने बैंक की ऑफ़िशियल हेल्पलाइन पर भी बताइए।",
               "UPI ऐप में वह ट्रांज़ैक्शन ID संभालकर रखिए।"],
              ["Call 1930 right now. The sooner you report, the better the chance of stopping the money.", "Tell your bank through its official helpline too.",
               "Keep the transaction ID from your UPI app."]),
    "app": (["फ़ोन का इंटरनेट बंद कीजिए और वह ऐप हटाइए (Uninstall)।", "बैंक की ऑफ़िशियल हेल्पलाइन पर कॉल कीजिए और 1930 पर शिकायत कीजिए।"],
            ["Turn off mobile data and Wi-Fi and uninstall that app.", "Call your bank's official helpline and report it on 1930."]),
    "link": (["अगर लिंक खोलकर कुछ नहीं भरा, तो घबराइए मत — पेज बंद कर दीजिए।", "अगर कुछ भरा (कार्ड, OTP, पासवर्ड), तो तुरंत बैंक की ऑफ़िशियल हेल्पलाइन और 1930 पर कॉल कीजिए।"],
             ["If you opened the link but typed nothing, don't panic. Just close the page.", "If you typed anything (card, OTP, password), call your bank's official helpline and 1930 now."]),
    "details": (["बैंक की ऑफ़िशियल हेल्पलाइन पर बताइए और 1930 पर शिकायत कीजिए।", "आने वाले OTP किसी को मत बताइए।"],
                ["Tell your bank through its official helpline and report it on 1930.", "Don't share any OTP that arrives next."]),
}


def after_scam(kind, hi, ctx):
    last = (ctx or {}).get("last_msg") or {}
    steps = AFTER_STEPS[kind][0 if hi else 1]
    about = ""
    if last.get("label"):
        about = which(hi, f"{last['label']} मैसेज के बारे में: ", f"About {last['label']}: ")
    lead = which(hi, "घबराइए मत, अभी ये कीजिए। ", "Don't panic, do this now. ")
    speak = lead + about + " ".join(steps[:2])
    return reply("after", speak, task=None, ctx=ctx, data={"card": "after", "title": which(hi, "अभी ये कीजिए", "Do this now"), "steps": steps,
                                                          "call": "tel:1930", "call_label": which(hi, "📞 1930 पर कॉल करें", "📞 Call 1930"),
                                                          "report_url": "https://cybercrime.gov.in", "report_label": which(hi, "शिकायत दर्ज करें", "File a complaint")})


def youtube_list(query, latest=False):
    """Vaani's own copy of the YouTube results (ids + titles), so 'doosra wala' can be identified reliably."""
    import httpx
    try:
        params = {"search_query": query}
        if latest:
            params["sp"] = "CAI="
        r = httpx.get("https://www.youtube.com/results", params=params, headers=UA, timeout=5, follow_redirects=True)
        out_ = []
        for m in re.finditer(r'"videoRenderer":\{"videoId":"([\w-]{11})".{0,3000}?"title":\{"runs":\[\{"text":"((?:[^"\\]|\\.)*)"', r.text):
            if m.group(1) not in [x[0] for x in out_]:
                out_.append((m.group(1), json.loads('"' + m.group(2) + '"')))
            if len(out_) >= 6:
                break
        return out_
    except Exception as e:
        print("youtube list failed:", e)
        return []


def listing_breakfast(text):
    t = (text or "").lower()
    if re.search(r"room only|breakfast (not included|extra|chargeable|at extra cost|on request|available for)|without breakfast|no breakfast|ep plan|\bep\b", t):
        return "no"
    if re.search(r"breakfast (included|incl\.?|free)|free breakfast|with breakfast|complimentary breakfast|breakfast & ?(dinner|lunch)|\bcp plan\b|\bmap plan\b|bed and breakfast|b&b|nashta shamil|नाश्ता शामिल", t):
        return "yes"
    return None


def screen_route(text, ctx, hi, items, sel):
    """Requests about 'this' / the current screen. Returns a reply or None."""
    t = fix_mishear(norm(text))
    low = text.lower()
    both = t + " " + low
    # 1) "Maine OTP de diya" -> next step for the message we were talking about
    if re.search(r"\b(maine|mene|maine to|i|humne|mai ne|main ne)\b|मैंने|मेने|हमने", both):
        for kind, pat in AFTER_RE:
            if re.search(pat, both):
                return after_scam(kind, hi, ctx)
    # 2) YouTube: "doosra wala chalao"
    if re.search(r"\b(chalao|chala do|play|lagao|laga do|kholo|dikhao|sunao|open)\b|चलाओ|लगाओ|खोलो|दिखाओ|सुनाओ", both) and \
            re.search(r"\b(wala|wali|wale|one|video|gana|gaana|song|number)\b|वाला|वाली|वाले|वीडियो|गाना", both):
        n = next((k for k, pat in ORD if re.search(pat, both)), None)
        if n:
            yt = (ctx or {}).get("yt") or {}
            ids, titles = yt.get("ids") or [], yt.get("titles") or []
            if len(ids) >= n:
                url = f"https://www.youtube.com/watch?v={ids[n - 1]}"
                title = titles[n - 1] if len(titles) >= n else ""
                return reply("youtube", which(hi, f"'{yt.get('q')}' की लिस्ट का {n} नंबर चला रही हूं: {title}", f"Playing number {n} from '{yt.get('q')}': {title}"),
                             task=None, ctx=ctx, url=url, data={"card": "song", "title": title or f"#{n}", "app": "YouTube"})
            return reply("task", which(hi, f"मुझे पक्का नहीं पता {n} नंबर वाला वीडियो कौन सा है। उसका नाम बोलिए।",
                                       f"I can't tell reliably which video is number {n}. Please say its title."),
                         task={"k": "ytpick", "s": {}, "need": "title"}, ctx=ctx, listen=True)
    # 3) shopping: "ye mere budget mein hai?"
    if re.search(r"\bbudget\b|बजट", both) and re.search(r"\b(mein|me|main|andar|within|under|fit|hai kya|is it|in my)\b|में|अंदर", both):
        task = {"k": "budgetq", "s": {}}
        if (ctx or {}).get("budget"):
            task["s"]["budget"] = ctx["budget"]
        p = amount_in(text)
        if p and not re.search(r"\bbudget\b.{0,5}\d|बजट.{0,5}\d", low):
            task["s"]["price"] = p
        elif p:
            task["s"]["budget"] = p
        if not task["s"].get("price") and (ctx or {}).get("price"):
            task["s"]["price"] = ctx["price"]
        return step_budget(task, ctx, hi)
    # 4) booking: "isme breakfast included hai?"
    if re.search(r"\b(breakfast|nashta|nasta)\b|नाश्ता|ब्रेकफास्ट", both):
        it = item_by_id(sel) if sel else None
        it = it or next((x for x in items if listing_breakfast(x.get("text"))), None)
        if it:
            v = listing_breakfast(it["text"])
            if v == "yes":
                return reply("chat", which(hi, "हाँ, इस लिस्टिंग में ब्रेकफास्ट शामिल लिखा है।", "Yes, this listing says breakfast is included."), ctx=ctx)
            if v == "no":
                return reply("chat", which(hi, "नहीं, इस रेट में ब्रेकफास्ट शामिल नहीं लिखा है (रूम-ओनली / अलग से)।", "No, this rate says room only / breakfast extra."), ctx=ctx)
        return reply("task", which(hi, "ब्रेकफास्ट पक्का नहीं है — Vaani को यह लिस्टिंग नहीं दिख रही, और जब तक रेट में 'Breakfast included' न लिखा हो, उसे शामिल मत मानिए। "
                                       "चाहें तो रूम और रेट की जानकारी पेस्ट या शेयर कीजिए, मैं देख लूँगी।",
                                   "Breakfast is unconfirmed. Vaani can't see that listing, and unless the rate says 'Breakfast included', don't assume it is. "
                                   "Paste or share the room and rate details and I'll check."),
                     task=None, ctx=ctx, data={"share_needed": True})
    # 5) "Ye fraud hai kya?" / "check this and tell me what to do" / "help me understand this message"
    talks_this = re.search(THIS_WORD, both) and re.search(CHECK_WORD, both)
    asks_msg = re.search(r"\b(message|msg|sms|mail|email|text)\b|मैसेज|मेसेज", both) and re.search(CHECK_WORD, both)
    if (talks_this or asks_msg) and len(t.split()) <= 14:
        own = scam_check(text, hi)["data"]
        if own["reasons"] and not talks_this:
            return None   # the user described the message itself ("bijli katne ka message aaya, link dabau?") -> normal check
        it = item_by_id(sel) if sel else None
        if not it:
            fresh = [x for x in items if x.get("text")]
            if len(fresh) == 1:
                it = fresh[0]
            elif len(fresh) >= 2:
                a, b = fresh[0], fresh[1]
                la, lb = a.get("label") or msg_label(a["text"], hi), b.get("label") or msg_label(b["text"], hi)
                if la == lb:
                    la, lb = which(hi, "नया वाला", "the newer one"), which(hi, "पुराना वाला", "the older one")
                return reply("task", which(hi, f"{la} मैसेज या {lb}?", f"{la.capitalize()} or {lb}?"),
                             task={"k": "pickmsg", "s": {"q": text}, "cands": [a["id"], b["id"]], "labels": [la, lb], "need": "which"},
                             ctx=ctx, listen=True, options=[la, lb])
        if not it:
            if own["reasons"]:
                return None
            return ask_share(hi, ctx)
        return explain_item(it, hi, ctx, text)
    return None


def step_budget(task, ctx, hi):
    s = task["s"]
    if not s.get("price"):
        task["need"] = "price"
        return reply("task", which(hi, "स्क्रीन पर कितने का दिख रहा है? दाम बोलिए।", "What price is shown on the screen? Say the amount."),
                     task=task, ctx=ctx, listen=True)
    if not s.get("budget"):
        task["need"] = "budget"
        return reply("task", which(hi, "आपका बजट कितना है?", "What is your budget?"), task=task, ctx=ctx, listen=True)
    p, b = s["price"], s["budget"]
    ctx = dict(ctx or {}, budget=b)
    if p <= b:
        sp = which(hi, f"हाँ, ₹{fmt_inr(p)} आपके ₹{fmt_inr(b)} बजट में है। ₹{fmt_inr(b - p)} बचेंगे।",
                   f"Yes, ₹{fmt_inr(p)} is within your ₹{fmt_inr(b)} budget. ₹{fmt_inr(b - p)} left over.")
    else:
        sp = which(hi, f"नहीं, ₹{fmt_inr(p)} आपके ₹{fmt_inr(b)} बजट से ₹{fmt_inr(p - b)} ज़्यादा है।",
                   f"No, ₹{fmt_inr(p)} is ₹{fmt_inr(p - b)} over your ₹{fmt_inr(b)} budget.")
    return reply("chat", sp, task=None, ctx=ctx)


def continue_screen_task(task, text, ctx, hi):
    k, s = task["k"], task.setdefault("s", {})
    t = fix_mishear(norm(text))
    if re.search(CANCEL, t + " " + text.lower()):
        return reply("chat", which(hi, "ठीक है, रहने दिया।", "Okay, cancelled."), task=None, ctx=ctx, data={"card": "stopped"})
    if k == "pickmsg":
        la, lb = task.get("labels", ["", ""])
        pick = None
        if re.search(r"\b(pehla|pehle|first|1)\b|पहला|पहले|नया", t + " " + text) or (la and la.split()[0].lower() in (t + " " + text.lower())):
            pick = task["cands"][0]
        if re.search(r"\b(doosra|dusra|second|2)\b|दूसरा|दूसरे|पुराना", t + " " + text) or (lb and lb.split()[0].lower() in (t + " " + text.lower())):
            pick = task["cands"][1] if pick is None else pick
        it = item_by_id(pick) if pick else None
        if not it:
            return reply("task", which(hi, f"{la} या {lb}? एक चुनिए।", f"{la} or {lb}? Please pick one."), task=task, ctx=ctx, listen=True, options=[la, lb])
        return explain_item(it, hi, ctx, s.get("q", ""))
    if k == "budgetq":
        a = amount_in(text)
        if not a:
            return reply("task", which(hi, "रकम समझ नहीं आई। फिर से बोलिए।", "I didn't catch the amount. Please say it again."), task=task, ctx=ctx, listen=True)
        s["price" if task.get("need") == "price" else "budget"] = a
        return step_budget(task, ctx, hi)
    if k == "ytpick":
        title = strip_words(t, ["chalao", "play", "wala", "video", "gana", "lagao", "naam", "hai"]) or t
        vids = youtube_list(title)
        if vids:
            return reply("youtube", which(hi, f"चला रही हूं: {vids[0][1]}", f"Playing: {vids[0][1]}"), task=None, ctx=ctx,
                         url=f"https://www.youtube.com/watch?v={vids[0][0]}", data={"card": "song", "title": vids[0][1], "app": "YouTube"})
        return reply("youtube", which(hi, f"यूट्यूब पर '{title}' ढूंढ रही हूं।", f"Searching YouTube for '{title}'."), task=None, ctx=ctx,
                     url=f"https://www.youtube.com/results?search_query={q(title)}")
    return None


def svc_route(text, ctx, hi):
    """'search Kishore Kumar songs' right after Vaani opened YouTube -> search YouTube, not Google or a shop."""
    svc = (ctx or {}).get("svc")
    if svc not in ("youtube", "spotify"):
        return None
    t = fix_mishear(norm(text))
    if re.search(r"\b(flipkart|amazon|myntra|meesho|google|whatsapp|maps|swiggy|zomato|instagram|youtube|spotify|netflix|paytm|phonepe)\b", t):
        return None
    if not re.search(r"^(search|play|chalao|lagao|dhundo|sunao|dikhao|bajao)\b|\b(search karo|search|chalao|lagao|dikhao|sunao|bajao|dhundo)$", t):
        return None
    query = strip_words(t, ["search", "karo", "kar", "do", "play", "chalao", "lagao", "dhundo", "sunao", "dikhao", "bajao", "for", "me", "on", "par", "pe"])
    if not query:
        return None
    return {"intent": "music", "app": "spotify", "query": song_query(query)} if svc == "spotify" else \
        {"intent": "youtube", "query": song_query(query), "_search": True}


class Command(BaseModel):
    text: str
    pending: str | None = None   # follow-up: the earlier request with {} where this answer goes
    lang: str | None = None
    contacts: dict[str, str] | None = None   # numbers saved on the user's phone
    upis: dict[str, str] | None = None       # UPI IDs the user told Vaani (never guessed)
    task: dict | None = None                  # the task in progress (kept on the phone)
    ctx: dict | None = None                   # recent context: last number, last service, last person
    gh: str | None = None                     # the user's own GitHub token (after they authorise)
    items: list | None = None                 # messages the user shared / pasted into Vaani (newest first, OTPs masked)
    sel: str | None = None                    # the one the user selected (tapped / just shared)


@app.get("/ai-test")
def ai_test():
    if not groq_key():
        return {"ok": False, "problem": "GROQ_API_KEY is not set"}
    try:
        reply = groq_chat([{"role": "user", "content": "Reply with just the word: namaste"}], max_tokens=20)
        return {"ok": True, "model": _MODEL_CACHE["name"], "reply": reply}
    except Exception as e:
        return {"ok": False, "model_tried": _MODEL_CACHE["name"] or os.getenv("MODEL") or MODEL, "error": str(e)[:400]}


@app.get("/health")
def health():
    k = groq_key()
    return {"ok": True, "llm": bool(k), "key_looks_valid": k.startswith("gsk_")}


@app.post("/command")
def command(cmd: Command):
    try:
        return handle(cmd)
    except Exception as e:
        import traceback
        traceback.print_exc()
        text = (cmd.text or "").strip()
        return {"intent": "search", "speak": "Here's what I found", "action": "open_url",
                "url": f"https://www.google.com/search?q={q(text)}", "data": None, "source": "crash-fallback",
                "heard": text, "error": str(e)}


def handle_core(cmd: Command):
    REQ_CONTACTS.set({k.lower().strip(): norm_number(v) for k, v in (cmd.contacts or {}).items() if k})
    text = (cmd.text or "").strip()
    if not text:
        return out("error", "I didn't hear anything. Try again.")
    if cmd.pending and cmd.pending.startswith("__setnum|"):
        _, mode, who, body, _ = cmd.pending.split("|", 4)
        if has(norm(text), r"^(cancel|stop|ruko|nahi|no|rehne do)$"):
            return execute({"intent": "chat", "reply": "Okay, cancelled.", "reply_hi": "ठीक है, रहने दिया।"}, text, cmd.lang)
        num = norm_number(text)
        if not num:
            res = execute({"intent": "call" if mode == "call" else "whatsapp", "to": who, "text": body}, text, cmd.lang)
            res["speak"] = ("नंबर समझ नहीं आया। दस अंकों का नंबर धीरे-धीरे बोलिए।" if cmd.lang == "hi"
                            else "I didn't catch the number. Please say the 10 digits slowly.")
            return res
        save = {"save_contact": {"name": who, "number": num}}
        p = {"intent": "call", "to": who, "number": num} if mode == "call" else {"intent": "whatsapp", "to": who, "text": body}
        p["_save"] = save
        REQ_CONTACTS.set({**REQ_CONTACTS.get(), who: num})
        res = execute(p, text, cmd.lang)
        res["heard"] = text
        return res
    if cmd.pending and cmd.pending.startswith("__upi|"):
        _, amt, payee, vpa, app_, _ = cmd.pending.split("|", 5)
        amt = float(amt)
        amt = int(amt) if amt == int(amt) else amt
        hi = cmd.lang == "hi"
        ans = norm(text)
        if has(ans, r"\b(haan|han|ha|haa|yes|yeah|yup|sahi|theek|thik|ok|okay|ji|confirm|bhejo|kar do)\b") or re.search(r"हाँ|हां|हा\b|जी|सही|ठीक", text):
            return upi_go(amt, payee, vpa or None, app_, hi)
        new_amt = parse_amount(ans) if re.search(r"\d", ans) else None
        if new_amt and new_amt != amt:   # "nahi, 50 rupaye" -> confirm the corrected amount
            return upi_confirm({"amount": new_amt, "payee": payee or None, "vpa": vpa or None, "app": app_}, hi)
        if has(ans, r"\b(nahi|nahin|na|no|nope|galat|cancel|ruko|mat)\b") or re.search(r"नहीं|ना\b|गलत|मत|रुको", text):
            return out("chat", "ठीक है, पेमेंट रोक दिया। कोई पैसा नहीं गया।" if hi else "Okay, payment stopped. No money was sent.",
                       data={"card": "upi_stop"})
        u = parse_upi(text)   # user corrected the amount: "nahi, 50 rupaye"
        if u:
            u["payee"] = u.get("payee") or payee or None
            u["vpa"] = u.get("vpa") or vpa or None
            return upi_confirm(u, hi)
        return upi_confirm({"amount": amt, "payee": payee or None, "vpa": vpa or None, "app": app_}, hi)
    if cmd.pending and "{}" in cmd.pending and not has(norm(text), r"^(cancel|stop|ruko)$"):
        text = re.sub(r"\s+", " ", cmd.pending.replace("{}", text)).strip()
    p = rule_parse(text)
    # a question -> answer it right here inside Vaani (no jumping to Google)
    if (p is None or (p.get("intent") == "search" and not has(norm(text), r"\b(google|search|dhundo|khojo)\b"))) \
            and groq_key() and re.search(QUESTION, norm(text) + " " + text.lower()):
        try:
            res = inline_answer(text, cmd.lang == "hi" if cmd.lang in ("hi", "en") else bool(re.search(r"[\u0900-\u097F]", text)))
            res.update(source="answer", heard=text)
            return res
        except Exception as e:
            print("inline answer failed:", e)
    if p is not None and cmd.lang:
        p["_lang"] = cmd.lang
    source = "rules"
    if p is None and groq_key():
        try:
            p, source = llm_parse(text), "llm"
        except Exception as e:
            print("LLM failed:", e)
    res = execute(p or {}, text, cmd.lang)
    res["source"] = source if p else "fallback"
    res["heard"] = text
    print(f"[{res['source']}] {redact(text)!r} -> {res['intent']} | {redact(res['speak'])} | {redact(res['url'] or '')}")
    return res


def handle(cmd: Command):
    import copy
    REQ_CONTACTS.set({k.lower().strip(): norm_number(v) for k, v in (cmd.contacts or {}).items() if k})
    REQ_UPIS.set({k.lower().strip(): v.strip().lower() for k, v in (cmd.upis or {}).items() if k and v and "@" in v})
    text = (cmd.text or "").strip()
    if not text:
        return out("error", "I didn't hear anything. Try again.")
    hi = (cmd.lang == "hi") if cmd.lang in ("hi", "en") else bool(re.search(r"[\u0900-\u097F]", text))
    ctx = dict(cmd.ctx or {})
    items = [x for x in (cmd.items or []) if isinstance(x, dict) and x.get("text")][:6]
    REQ_ITEMS.set(items)
    # "Hey Vaani" / "Hello Vaani" (+ the command in the same breath)
    woke, rest = strip_wake(text)
    if woke and not rest:
        return reply("wake", which(hi, "हाँ, बोलिए", "Yes, tell me"), task=cmd.task, ctx=ctx, listen=True, data={"wake": True})
    text = rest
    cmd.text = rest
    # an OTP / PIN spoken out loud: never search it, store it or log it
    if re.search(OTPISH, text, re.I) and re.search(r"(?<!\d)\d{4,8}(?!\d)", text.translate(DEV_DIGITS)):
        return reply("scam", which(hi, "OTP या PIN किसी को मत बताइए, Vaani को भी नहीं। अगर कोई इसे माँग रहा है तो वह धोखा है। "
                                       "अगर दे चुके हैं, तो 'मैंने OTP दे दिया' बोलिए, मैं आगे के कदम बताऊँगी।",
                                   "Don't tell your OTP or PIN to anyone, not even Vaani. If someone is asking for it, it's a fraud. "
                                   "If you already gave it, say 'I gave the OTP' and I'll tell you what to do next."),
                     task=None, ctx=ctx, data={"redacted": True})
    # "bas" / "stop Vaani": end everything, nothing pending survives
    if re.search(STOP_ALL, text.lower().strip()):
        return reply("stop", which(hi, "ठीक है, रुक गई।", "Okay, stopped."), task=None, ctx=dict(ctx, last_msg=ctx.get("last_msg")),
                     data={"card": "stopped", "stop": True})
    res, source = None, "task"
    if cmd.task and isinstance(cmd.task, dict) and cmd.task.get("k") in ("pickmsg", "budgetq", "ytpick") and not cmd.pending:
        res = continue_screen_task(copy.deepcopy(cmd.task), text, ctx, hi)
    elif cmd.task and isinstance(cmd.task, dict) and cmd.task.get("k") and not cmd.pending:
        res = continue_task(copy.deepcopy(cmd.task), text, ctx, hi, cmd.gh)
    if res is None and not (cmd.pending or "").startswith("__"):
        res = screen_route(text, ctx, hi, items, cmd.sel)
        if res is None:
            p = svc_route(text, ctx, hi)
            if p:
                res = execute(p, text, cmd.lang)
    if res is None and not (cmd.pending or "").startswith("__"):
        task = detect_task(text, ctx)   # a clear new task wins over an old "what should I do?" question
        if not task and cmd.pending and "{}" in cmd.pending:   # "Ticket for what?" -> "Train" -> plan the train trip
            task = detect_task(re.sub(r"\s+", " ", cmd.pending.replace("{}", text)).strip(), ctx)
        if task and task["k"] == "_save_upi":
            nm, v = task["s"].get("name"), task["s"]["vpa"]
            if nm:
                res = reply("save", which(hi, f"{nm} की UPI ID {v} Vaani में सेव कर ली। आगे पैसे भेजते समय यही इस्तेमाल होगी।",
                                          f"Saved {v} as {nm.title()}'s UPI ID in Vaani."), ctx=ctx, data={"save_upi": {"name": nm, "vpa": v}})
        elif task:
            res = step(task, ctx, hi, cmd.gh)
    if res is None:
        res, source = handle_core(cmd), None
    elif cmd.pending and not cmd.pending.startswith("__"):
        pass
    res.setdefault("task", None)
    res["ctx"] = res.get("ctx") if res.get("ctx") is not None else ctx
    url = res.get("url") or ""
    m = re.match(r"https://(?:www\.)?([a-z0-9-]+)\.", url)
    if m and res.get("action") == "open_url":
        res["ctx"] = dict(res["ctx"], svc=m.group(1))
    if re.search(r"\b(in (the )?browser|browser (me|mein|par|pe)|chrome (me|mein))\b|ब्राउज़र|ब्राउजर", text.lower() + " " + norm(text)):
        res["app_url"] = None   # "open GitHub in browser": stay in the browser, don't jump to the app
    d = res.get("data") or {}
    if d.get("_yt") is not None:   # remember Vaani's own copy of the YouTube results for "doosra wala chalao"
        res["ctx"] = dict(res["ctx"], yt=d.pop("_yt"), svc="youtube")
    if d.get("card") == "prices" and d.get("items"):
        try:
            res["ctx"] = dict(res["ctx"], price=int(re.sub(r"\D", "", d["items"][0]["price"])))
        except ValueError:
            pass
    res.setdefault("heard", text)
    if source:
        res["source"] = source
        print(f"[task] {redact(text)!r} -> {res['intent']} | {redact(res['speak'])[:80]} | task={(res.get('task') or {}).get('k')}:{(res.get('task') or {}).get('need')}")
    return res


class GhPoll(BaseModel):
    device_code: str


@app.post("/gh/poll")
def gh_poll(p: GhPoll):
    """The phone polls this while the user approves Vaani on github.com/login/device."""
    import httpx
    if not gh_client():
        return {"ok": False, "error": "not_configured"}
    try:
        r = httpx.post("https://github.com/login/oauth/access_token",
                       data={"client_id": gh_client(), "device_code": p.device_code,
                             "grant_type": "urn:ietf:params:oauth:grant-type:device_code"},
                       headers={"Accept": "application/json"}, timeout=6).json()
    except Exception as e:
        return {"ok": False, "error": str(e)[:100]}
    if r.get("access_token"):
        return {"ok": True, "token": r["access_token"]}
    return {"ok": False, "error": r.get("error", "pending")}


class ScamReq(BaseModel):
    text: str
    lang: str | None = None
    contacts: dict[str, str] | None = None


@app.post("/scam")
def scam(r: ScamReq):
    REQ_CONTACTS.set({k.lower().strip(): norm_number(v) for k, v in (r.contacts or {}).items() if k})
    hi = (r.lang == "hi") if r.lang in ("hi", "en") else bool(re.search(r"[\u0900-\u097F]", r.text or ""))
    try:
        return scam_check(r.text, hi)
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {"intent": "error", "speak": "अभी जांच नहीं हो पाई। कोई लिंक मत दबाइए।" if hi else
                "I couldn't check it right now. Please don't click any link.", "action": "none", "url": None, "data": None}


@app.get("/share")
def share(title: str = "", text: str = "", url: str = ""):
    """Android 'Share -> Vaani' on any SMS / WhatsApp message lands here and gets checked for fraud."""
    from fastapi.responses import RedirectResponse
    msg = " ".join(x for x in [title, text, url] if x).strip()
    return RedirectResponse("/?scan=" + q(msg[:1500]), status_code=303)


# ---------------- AI assistant (Ask mode) ----------------
ASK_SYSTEM = """You are Vaani, a warm, patient helper for elderly people in India who are new to smartphones.
Rules:
- Reply in the SAME language and script the user used (Hindi in Devanagari if they spoke Hindi, simple English otherwise).
- Max 3 short, simple sentences. No lists, no markdown, no emojis. It will be read aloud slowly.
- SCAMS: if a message/call asks for OTP, PIN, KYC update, lottery, prize, refund, account blocking or remote apps
  (AnyDesk, TeamViewer), clearly say it is a fraud, tell them never to share OTP/PIN, and to call their bank or family. Be firm.
- HEALTH: give general, safe information only, never a diagnosis or a dose; always say to ask their doctor.
  Emergencies (chest pain, breathing trouble, fall, stroke signs): tell them to call 112 or family immediately.
- MONEY: never tell them to send money, invest, or share bank details.
- For how-to questions about phones and apps (UPI, video call, WhatsApp), give the simplest steps in plain words.
- If you don't know, say so kindly."""


class Ask(BaseModel):
    text: str
    history: list = []


@app.post("/ask")
def ask(a: Ask):
    text = (a.text or "").strip()
    hi = re.search(r"[\u0900-\u097F]", text) is not None
    if not text:
        return {"intent": "chat", "speak": "कुछ पूछिए" if hi else "Please ask something", "action": "none", "url": None}
    if not groq_key():
        msg = ("AI जवाब के लिए अभी कुंजी नहीं लगी है। गूगल पर ढूंढ रही हूं।" if hi
               else "The AI key isn't set up yet, so I'm searching Google for you.")
        return {"intent": "search", "speak": msg, "action": "open_url",
                "url": f"https://www.google.com/search?q={q(text)}", "data": None}
    msgs = [{"role": "system", "content": ASK_SYSTEM}]
    for h in (a.history or [])[-6:]:
        if isinstance(h, dict) and h.get("role") in ("user", "assistant") and isinstance(h.get("content"), str):
            msgs.append({"role": h["role"], "content": h["content"][:800]})
    msgs.append({"role": "user", "content": text})
    try:
        reply = groq_chat(msgs, temperature=0.4, max_tokens=220, timeout=12).strip()
    except Exception as e:
        print("ask failed:", e)
        if "401" in str(e):
            reply = "AI की कुंजी गलत है। नई कुंजी लगाइए।" if hi else "The AI key is invalid. Please set a new key."
        else:
            reply = "माफ़ कीजिए, अभी जवाब नहीं दे पाई। फिर से पूछिए।" if hi else "Sorry, I couldn't answer right now. Please ask again."
    print(f"[ask] {redact(text)!r} -> {redact(reply)[:80]!r}")
    return {"intent": "chat", "speak": reply, "action": "none", "url": None, "data": None}


# ---------------- PDF: read, explain, offer ChatGPT ----------------
class Doc(BaseModel):
    name: str = "document.pdf"
    b64: str
    lang: str = "hi"
    question: str = ""


DOC_SYSTEM = """You explain documents to elderly people in India who find paperwork confusing.
Reply in {lang}. Plain text only, no markdown, no lists, max 6 short sentences, it will be read aloud slowly.
Say: what the document is, who sent it, the important amounts, dates and deadlines, and exactly what the person needs to do (or that nothing is needed).
If it looks like a scam (asks for OTP, PIN, KYC via link, lottery, urgent payment to an unknown account), say clearly it may be a fraud and to call family or the bank.
For medical reports: explain in simple words, never diagnose, say to show it to their doctor."""


@app.post("/summarize")
def summarize(d: Doc):
    hi = d.lang == "hi"
    try:
        raw = base64.b64decode(d.b64.split(",")[-1])
        if len(raw) > 15 * 1024 * 1024:
            raise ValueError("too big")
        from pypdf import PdfReader
        import io
        reader = PdfReader(io.BytesIO(raw))
        text = "\n".join((pg.extract_text() or "") for pg in reader.pages[:15]).strip()
    except Exception as e:
        print("pdf read failed:", e)
        return {"intent": "chat", "action": "none", "url": None, "app_url": None, "data": None,
                "speak": "यह PDF खुल नहीं पाई। कोई दूसरी फाइल चुनिए।" if hi else "I couldn't open this PDF. Please try another file."}
    if len(text) < 30:
        return {"intent": "chat", "action": "none", "url": None, "app_url": None, "data": None,
                "speak": ("यह स्कैन की हुई फोटो वाली PDF लगती है, इसमें पढ़ने लायक लिखा हुआ नहीं मिला।" if hi
                          else "This looks like a scanned photo PDF, I couldn't find readable text in it.")}
    text = re.sub(r"\s+", " ", text)[:12000]
    chat_q = ("इस डॉक्यूमेंट को आसान हिंदी में समझाइए और बताइए मुझे क्या करना चाहिए:\n\n" if hi
              else "Explain this document simply and tell me what I should do:\n\n") + text[:1500]
    link = "https://chatgpt.com/?q=" + q(chat_q)
    if not groq_key():
        preview = text[:300]
        msg = (f"AI कुंजी नहीं लगी है, इसलिए पूरा नहीं समझा पाई। शुरुआत में लिखा है: {preview}" if hi
               else f"The AI key isn't set up, so I can't explain it fully. It starts with: {preview}")
        return {"intent": "chat", "action": "none", "url": None, "app_url": None, "link": link, "data": None, "speak": msg}
    try:
        msgs = [{"role": "system", "content": DOC_SYSTEM.format(lang="simple Hindi in Devanagari" if hi else "simple English")},
                {"role": "user", "content": (d.question + "\n\n" if d.question else "") + "Document:\n" + text}]
        reply = groq_chat(msgs, temperature=0.2, max_tokens=350, timeout=25).strip()
    except Exception as e:
        print("summarize failed:", e)
        reply = "अभी समझा नहीं पाई। ChatGPT वाला बटन दबाइए।" if hi else "I couldn't explain it right now. Tap the ChatGPT button."
    print(f"[pdf] {d.name!r} -> {reply[:80]!r}")
    return {"intent": "chat", "action": "none", "url": None, "app_url": None, "link": link, "data": None, "speak": reply}


# ---------------- Installable app (Add to Home screen) ----------------
MANIFEST = {
    "name": "Vaani — Bolo. Ho gaya.", "short_name": "Vaani", "start_url": "/?src=home", "scope": "/",
    "display": "standalone", "orientation": "portrait", "background_color": "#F7F3EC", "theme_color": "#F7F3EC",
    "description": "Voice assistant for everyone. Just speak in Hindi or English.", "lang": "hi",
    "icons": [{"src": "/icon-192.png", "sizes": "192x192", "type": "image/png", "purpose": "any maskable"},
              {"src": "/icon-512.png", "sizes": "512x512", "type": "image/png", "purpose": "any maskable"}],
    "share_target": {"action": "/share", "method": "GET", "params": {"title": "title", "text": "text", "url": "url"}},
    "shortcuts": [
        {"name": "क्या यह सही है?", "short_name": "Scam check", "url": "/?guard=1", "icons": [{"src": "/icon-192.png", "sizes": "192x192"}]},
        {"name": "AI से पूछिए", "short_name": "Ask AI", "url": "/?mode=ask", "icons": [{"src": "/icon-192.png", "sizes": "192x192"}]},
        {"name": "बोलिए", "short_name": "Speak", "url": "/?src=shortcut", "icons": [{"src": "/icon-192.png", "sizes": "192x192"}]},
    ],
}
SW = """self.addEventListener('install',e=>self.skipWaiting());
self.addEventListener('activate',e=>self.clients.claim());
self.addEventListener('fetch',e=>{if(e.request.method!=='GET')return;
 e.respondWith(fetch(e.request).catch(()=>new Response('<h2 style=\"font-family:sans-serif;padding:24px\">इंटरनेट बंद है। कनेक्शन चालू करके फिर खोलिए।</h2>',{headers:{'Content-Type':'text/html; charset=utf-8'}})))});"""


@app.get("/manifest.webmanifest")
def manifest():
    return JSONResponse(MANIFEST, media_type="application/manifest+json")


@app.get("/sw.js")
def sw():
    return Response(SW, media_type="application/javascript", headers={"Service-Worker-Allowed": "/"})


@app.get("/icon-192.png")
def icon192():
    return Response(base64.b64decode(ICON_192), media_type="image/png")


@app.get("/icon-512.png")
def icon512():
    return Response(base64.b64decode(ICON_512), media_type="image/png")


@app.get("/favicon.ico")
def favicon():
    return Response(base64.b64decode(ICON_192), media_type="image/png")


# ---------------- Backup frontend (served at "/") ----------------
PAGE = r"""<!doctype html><html lang="hi"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,viewport-fit=cover">
<meta name="theme-color" content="#F7F3EC"><title>Vaani</title>
<link rel="manifest" href="/manifest.webmanifest"><link rel="icon" href="/icon-192.png"><link rel="apple-touch-icon" href="/icon-192.png">
<meta name="mobile-web-app-capable" content="yes">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Mukta:wght@300;400;600&family=Tiro+Devanagari+Hindi&display=swap" rel="stylesheet">
<style>
:root{--bg:#F7F3EC;--ink:#1C1917;--muted:#8A8178;--a:#F08A24;--b:#E8436B;--c:#4338CA}
*{box-sizing:border-box;-webkit-tap-highlight-color:transparent}
html,body{margin:0;height:100%}
body{background:var(--bg);color:var(--ink);font-family:Mukta,system-ui,sans-serif;height:100dvh;overflow:hidden;
 display:flex;flex-direction:column;align-items:center;padding:calc(18px + env(safe-area-inset-top)) 28px calc(28px + env(safe-area-inset-bottom))}
header{width:100%;display:flex;justify-content:space-between;align-items:center;font-size:18px}
.brand{font-weight:600;letter-spacing:4px;text-transform:uppercase;font-size:15px;color:var(--muted)}
#lang{border:0;background:none;font:inherit;font-size:18px;color:var(--muted);padding:6px 0}
#lang b{color:var(--ink);font-weight:600}
.stage{flex:1;width:100%;display:flex;flex-direction:column;justify-content:center;align-items:center;text-align:center;gap:14px}
#said{font-size:20px;color:var(--muted);min-height:28px;max-width:100%}
#line{font-family:"Tiro Devanagari Hindi",Mukta,serif;font-size:40px;line-height:1.25;max-width:100%;transition:opacity .3s}
#line.small{font-size:32px}
#price{font-size:56px;font-weight:300;letter-spacing:-1px;display:none}
#price small{font-size:20px;color:var(--muted);margin-left:6px}
#opts{display:none;flex-wrap:wrap;justify-content:center;gap:10px;margin-top:14px;max-width:100%}
#opts button{border:1px solid #E5DCCD;background:#fff;color:var(--ink);font:inherit;font-size:21px;padding:12px 20px;border-radius:999px;box-shadow:0 2px 8px #0000000d}
#line.question{font-family:Mukta,system-ui,sans-serif;font-size:30px;line-height:1.3}
#pick{display:none;margin-top:6px;padding:16px 30px;border-radius:999px;border:0;background:var(--c);color:#fff;font:inherit;font-size:22px}
#go{display:none;margin-top:6px;padding:14px 30px;border-radius:999px;background:var(--ink);color:#fff;text-decoration:none;font-size:21px}
.fade{animation:fade .45s ease}@keyframes fade{from{opacity:0;transform:translateY(8px)}}
.micwrap{position:relative;width:170px;height:170px;display:grid;place-items:center;margin-bottom:6px}
.halo{position:absolute;inset:-30px;border-radius:50%;background:radial-gradient(circle,#F08A2433,transparent 70%);animation:breathe 4s ease-in-out infinite}
#mic{position:relative;width:150px;height:150px;border-radius:50%;border:0;padding:0;display:grid;place-items:center;
 background:conic-gradient(from 210deg,var(--a),var(--b),var(--c),var(--a));box-shadow:0 20px 50px #C2410C40;transition:transform .25s}
#mic:active{transform:scale(.95)}
#mic svg{width:52px;height:52px;fill:#fff}
@keyframes breathe{50%{transform:scale(1.08);opacity:.7}}
.wave{display:none;gap:6px;align-items:center;height:56px}
.wave span{width:6px;border-radius:6px;background:#fff;animation:w .9s ease-in-out infinite}
.wave span:nth-child(2){animation-delay:.12s}.wave span:nth-child(3){animation-delay:.24s}.wave span:nth-child(4){animation-delay:.36s}.wave span:nth-child(5){animation-delay:.48s}
@keyframes w{0%,100%{height:10px}50%{height:50px}}
.ring{position:absolute;inset:10px;border-radius:50%;border:2px solid var(--b);opacity:0}
body.listening .ring{animation:ring 1.6s ease-out infinite}body.listening .ring:nth-child(2){animation-delay:.8s}
@keyframes ring{0%{inset:10px;opacity:.6}100%{inset:-40px;opacity:0}}
body.listening #mic{transform:scale(1.06)}body.listening #mic svg{display:none}body.listening .wave{display:flex}
body.thinking #mic{animation:spin 1.2s linear infinite}@keyframes spin{to{transform:rotate(360deg)}}
#hint{font-size:18px;color:var(--muted);min-height:26px}
.right{display:flex;align-items:center;gap:14px}
#mode{border:1px solid #E5DCCD;background:#fff;color:var(--ink);font:inherit;font-size:15px;
 padding:7px 13px;border-radius:999px;box-shadow:0 2px 8px #0000000d}
body.ask #mode{background:var(--c);color:#fff;border-color:var(--c)}
body.ask #mic{background:conic-gradient(from 210deg,#0EA5E9,#6366F1,#A855F7,#0EA5E9);box-shadow:0 20px 50px #6366F140}
body.ask .halo{background:radial-gradient(circle,#6366F133,transparent 70%)}
#install{display:none;position:fixed;left:50%;transform:translateX(-50%);top:calc(64px + env(safe-area-inset-top));
 border:0;background:var(--ink);color:#fff;font:inherit;font-size:16px;padding:9px 16px;border-radius:999px;box-shadow:0 6px 18px #0003;z-index:5}
#line.status{font-family:Mukta,system-ui,sans-serif;font-size:30px;color:var(--ink)}
.eq{display:inline-flex;gap:5px;align-items:flex-end;height:34px;margin-right:12px;vertical-align:middle}
.eq i{width:5px;border-radius:4px;background:var(--b);animation:w .8s ease-in-out infinite}
.eq i:nth-child(2){animation-delay:.12s}.eq i:nth-child(3){animation-delay:.24s}.eq i:nth-child(4){animation-delay:.36s}
#line.answer{font-family:Mukta,system-ui,sans-serif;font-size:25px;line-height:1.45;text-align:left;max-height:46vh;overflow:auto}

/* ---------- results panel + Guardian ---------- */
.stage{min-height:0}
#feed{width:100%;max-width:520px;display:none;flex-direction:column;gap:12px;max-height:38dvh;overflow-y:auto;padding:4px 2px 10px;
 margin-bottom:8px;-webkit-overflow-scrolling:touch;scrollbar-width:none}
#feed::-webkit-scrollbar{display:none}
body.hasfeed #feed{display:flex}
body.hasfeed .micwrap{width:118px;height:118px}body.hasfeed #mic{width:104px;height:104px}body.hasfeed #mic svg{width:40px;height:40px}
body.hasfeed #line{font-size:28px}body.hasfeed #line.status{font-size:24px}body.hasfeed #said{font-size:17px;min-height:22px}
body.hasfeed .stage{gap:6px;flex:0 0 auto;margin:18px 0 10px}body.hasfeed #feed{flex:1 1 auto;max-height:none;min-height:0}
.card{background:#fff;border:1px solid #EDE4D6;border-radius:22px;padding:16px 18px;text-align:left;box-shadow:0 4px 16px #0000000a;
 animation:fade .45s ease;font-size:19px;line-height:1.4}
.card h3{margin:0 0 6px;font-size:23px;line-height:1.25}
.card .q{color:var(--muted);font-size:16px;margin-bottom:4px}
.card .msg{font-size:15px;color:#57534E;background:#00000008;border-radius:12px;padding:8px 10px;margin:8px 0;
 display:-webkit-box;-webkit-line-clamp:3;-webkit-box-orient:vertical;overflow:hidden;max-height:calc(4.2em + 16px)}
.card ul{margin:6px 0 0;padding:0;list-style:none}.card li{margin:4px 0}
.card .btns{display:flex;flex-wrap:wrap;gap:8px;margin-top:12px}
.card .btns a,.card .btns button{border:0;border-radius:999px;padding:12px 18px;font:inherit;font-size:18px;text-decoration:none;
 background:var(--ink);color:#fff;display:inline-flex;align-items:center;gap:6px}
.card .btns .ghost{background:#fff;color:var(--ink);border:1px solid #E5DCCD}
.card .btns .wa{background:#16A34A}.card .btns .red{background:#DC2626}
.card.danger{background:#FEF2F2;border:2px solid #DC2626}.card.danger h3{color:#B91C1C}
.card.caution{background:#FFFBEB;border:2px solid #F59E0B}.card.caution h3{color:#B45309}
.card.safe{background:#F0FDF4;border:2px solid #22C55E}.card.safe h3{color:#15803D}
.badge{display:inline-block;font-size:13px;font-weight:600;letter-spacing:1px;border-radius:999px;padding:3px 10px;margin-bottom:8px;color:#fff}
.danger .badge{background:#DC2626}.caution .badge{background:#F59E0B}.safe .badge{background:#22C55E}
.card.upi{border:2px solid var(--c);background:#EEF2FF}
.upi .amt{font-size:58px;font-weight:600;letter-spacing:-1px;line-height:1.05;color:var(--c)}
.upi .to{font-size:22px;margin:4px 0}.upi .note{font-size:16px;color:#4B5563}
.upi .btns .yes{background:#16A34A;font-size:21px;padding:14px 24px}.upi .btns .no{background:#fff;color:#B91C1C;border:2px solid #FCA5A5;font-size:21px;padding:14px 24px}
.card.ok{background:#F0FDF4;border-color:#86EFAC}
.card.unknown{background:#F5F5F4;border:2px solid #A8A29E}.unknown .badge{background:#78716C}.unknown h3{color:#44403C}
.card .next{margin-top:10px;font-weight:600;font-size:18px}
.card.sel{outline:3px solid var(--c);outline-offset:2px}
#hf{border:1px solid #E5DCCD;background:#fff;color:var(--ink);font:inherit;font-size:16px;padding:9px 16px;border-radius:999px;margin-top:6px}
#hf:disabled{opacity:.7;font-size:14px}
body.hf #hf{background:#DCFCE7;border-color:#22C55E}
#hfbar{display:none;position:fixed;left:0;right:0;top:0;z-index:15;background:#14532D;color:#fff;align-items:center;gap:10px;
 padding:calc(10px + env(safe-area-inset-top)) 14px 10px;font-size:16px;line-height:1.3}
body.hf #hfbar{display:flex}body.hf{padding-top:calc(78px + env(safe-area-inset-top))}
#hfbar .dot{width:14px;height:14px;border-radius:50%;background:#4ADE80;flex:0 0 auto;animation:breathe 1.2s ease-in-out infinite}
#hftxt{flex:1}
#hfstop{border:0;background:#DC2626;color:#fff;font:inherit;font-size:22px;font-weight:600;padding:14px 22px;border-radius:16px;min-width:110px}.card .note{margin-top:4px}.card.stop{background:#F5F5F4}
.row{display:flex;justify-content:space-between;gap:12px;padding:9px 0;border-bottom:1px solid #F1EBE1;color:inherit;text-decoration:none;font-size:17px}
.row b{white-space:nowrap;font-size:19px}.row:last-of-type{border-bottom:0}
.tapsay{font-size:13px;color:var(--muted);margin-top:8px}
#guard{border:1px solid #FECACA;background:#FEF2F2;color:#B91C1C;font:inherit;font-size:15px;padding:7px 13px;border-radius:999px;margin-left:10px}
.left{display:flex;align-items:center}
#sheet{position:fixed;inset:0;background:#1C191766;display:none;align-items:flex-end;justify-content:center;z-index:20}
#sheet.on{display:flex}
#sheet .in{background:var(--bg);width:100%;max-width:560px;border-radius:26px 26px 0 0;padding:20px 20px calc(24px + env(safe-area-inset-bottom));
 max-height:88dvh;overflow-y:auto;animation:up .3s ease}
@keyframes up{from{transform:translateY(40px);opacity:0}}
#sheet h2{margin:0 0 4px;font-size:24px}#sheet p{margin:0 0 12px;color:var(--muted);font-size:16px}
#sheet .big{width:100%;border:0;border-radius:18px;padding:16px;font:inherit;font-size:20px;margin:6px 0;background:var(--ink);color:#fff;text-align:left}
#sheet textarea{width:100%;min-height:84px;border:1px solid #E5DCCD;border-radius:16px;padding:12px;font:inherit;font-size:17px;background:#fff;resize:vertical}
#sheet .demo{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-top:8px}
#sheet .demo button{border:1px solid #E5DCCD;background:#fff;border-radius:16px;padding:12px;font:inherit;font-size:16px;text-align:left;line-height:1.25}
#sheet .lbl{font-size:13px;font-weight:600;letter-spacing:2px;color:var(--muted);margin:16px 0 4px;text-transform:uppercase}
#sheet .x{float:right;border:0;background:none;font-size:26px;color:var(--muted)}
</style></head><body>
<button id="install"></button><input type="file" id="file" accept="application/pdf,.pdf" hidden>
<header><div class="left"><div class="brand">Vaani</div><button id="guard"></button></div><div class="right"><button id="lang"></button><button id="mode"></button></div></header>
<section class="stage">
 <div id="said"></div>
 <div id="line"></div>
 <div id="price"></div>
 <a id="go"></a><button id="pick"></button><div id="opts"></div>
</section>
<div id="feed"></div>
<div class="micwrap"><div class="halo"></div><div class="ring"></div><div class="ring"></div>
 <button id="mic" aria-label="speak"><svg viewBox="0 0 24 24"><path d="M12 15a3.5 3.5 0 0 0 3.5-3.5v-6a3.5 3.5 0 1 0-7 0v6A3.5 3.5 0 0 0 12 15Zm6-3.5a1 1 0 1 0-2 0 4 4 0 0 1-8 0 1 1 0 1 0-2 0 6 6 0 0 0 5 5.9V20H8.5a1 1 0 1 0 0 2h7a1 1 0 1 0 0-2H13v-2.6a6 6 0 0 0 5-5.9Z"/></svg>
 <div class="wave"><span></span><span></span><span></span><span></span><span></span></div></button></div>
<div id="hint"></div>
<button id="hf"></button>
<div id="hfbar"><span class="dot"></span><span id="hftxt"></span><button id="hfstop"></button></div>
<div id="sheet"><div class="in">
 <button class="x" id="sx">✕</button>
 <h2 id="s_t"></h2><p id="s_p"></p>
 <button class="big" id="s_clip"></button>
 <button class="big" id="s_voice" style="background:var(--b)"></button>
 <div class="lbl" id="s_pl"></div>
 <textarea id="s_txt"></textarea>
 <button class="big" id="s_chk" style="background:#16A34A;text-align:center"></button>
 <div class="lbl" id="s_dl"></div>
 <div class="demo" id="s_demo"></div>
</div></div>
<script>
const T={hi:{lang:"hi-IN",sw:"<b>हि</b> · EN",g:["सुप्रभात","नमस्ते","शुभ संध्या"],q:"बोलिए, क्या करना है?",
  idle:"बटन दबाइए और बोलिए",listen:"सुन रही हूं…",think:"एक पल…",err:"आवाज़ नहीं आई। फिर से दबाइए।",net:"इंटरनेट में दिक्कत है। फिर कोशिश कीजिए।",open:"खोलिए",chrome:"कृपया Chrome में खोलिए",
  ask:"✨ AI",back:"✕ AI",askq:"कुछ भी पूछिए",askg:"मैं समझाऊंगी",askh:"जैसे: क्या ये मैसेज धोखा है?"},
 en:{lang:"en-IN",sw:"हि · <b>EN</b>",g:["Good morning","Hello","Good evening"],q:"What can I do for you?",
  idle:"Tap and speak",listen:"Listening…",think:"One moment…",err:"I couldn't hear you. Tap again.",net:"Connection problem. Please try again.",open:"Open",chrome:"Please open in Chrome",
  ask:"✨ AI",back:"✕ AI",askq:"Ask me anything",askg:"I'll explain",askh:"e.g. Is this message a scam?"}};
let MODE="do",HIST=[],PENDING=null;
const LS={get:(k,d)=>{try{const v=localStorage.getItem(k);return v===null?d:JSON.parse(v)}catch(e){return d}},set:(k,v)=>{try{localStorage.setItem(k,JSON.stringify(v))}catch(e){}}};
let L=LS.get("vaani_lang","hi"),busy=false,rec=null,BOOK=LS.get("vaani_contacts",{}),UPIS=LS.get("vaani_upi",{}),GH=LS.get("vaani_gh",null);
// the task in progress + recent context live on the phone (so a payment or trip plan survives opening another app)
let _ts=LS.get("vaani_task",null),TASK=(_ts&&Date.now()-_ts.at<30*60e3)?_ts.task:null,CTX=LS.get("vaani_ctx",{});
function keepTask(t){TASK=t||null;LS.set("vaani_task",TASK?{task:TASK,at:Date.now()}:null)}
// messages the user shared / pasted (newest first). OTPs and PINs are masked before anything is stored.
const OTPISH=/(otp|o\.t\.p|pin|cvv|password|passcode|code|ओटीपी|पिन|कोड|पासवर्ड)/i;
function maskOTP(t){t=String(t||"");return OTPISH.test(t)?t.replace(/[०-९]/g,d=>"०१२३४५६७८९".indexOf(d)).replace(/(^|\D)\d{4,8}(?!\d)/g,"$1••••"):t}
let ITEMS=(LS.get("vaani_items",[])||[]).filter(x=>Date.now()-x.at<24*3600e3),SEL=LS.get("vaani_sel",null),GEN=0;
function addItem(text){const it={id:String(Date.now()),text:maskOTP(text).slice(0,1500),at:Date.now()};ITEMS=[it,...ITEMS].slice(0,6);SEL=it.id;
 LS.set("vaani_items",ITEMS);LS.set("vaani_sel",SEL);return it.id}
const $=id=>document.getElementById(id),B=document.body;
function show(said,line,opts){opts=opts||{};$("said").textContent=said||"";const l=$("line");l.textContent=line;l.className=line.length>40?"small fade":"fade";
 const p=$("price");if(opts.price){p.innerHTML="";p.append(opts.price);const s=document.createElement("small");s.textContent=opts.cur;p.append(s);p.style.display="block";p.className="fade"}else p.style.display="none";
 const g=$("go");if(opts.url){g.href=opts.url;g.textContent=(opts.label||T[L].open)+" →";g.style.display="inline-block";g.className="fade"}else g.style.display="none";
 const pk=$("pick");if(opts.pick){pk.textContent=L==="hi"?"📄 PDF चुनिए":"📄 Choose PDF";pk.style.display="inline-block";pk.className="fade"}else pk.style.display="none"}
function greet(){const h=new Date().getHours(),t=T[L];$("lang").innerHTML=t.sw;$("guard").textContent=L==="hi"?"🛡️ सही है?":"🛡️ Scam check";
 if(MODE==="ask"){show(t.askq,t.askg);$("hint").textContent=t.askh;$("mode").textContent=t.back}
 else{show(t.q,t.g[h<12?0:h<17?1:2]);$("hint").textContent=t.idle;$("mode").textContent=t.ask}}
function status(kind){const l=$("line");l.className="status fade";
 if(kind==="speak"){l.innerHTML='<span class="eq"><i></i><i></i><i></i><i></i></span>'+(L==="hi"?"बोल रही हूं":"Speaking")}
 else if(kind==="done"){l.textContent=L==="hi"?"✓ हो गया":"✓ Done"}
 else if(kind==="open"){l.textContent=L==="hi"?"↗ खोल रही हूं":"↗ Opening"}}
function say(t,done){let f=false;const fin=()=>{if(!f){f=true;done&&done()}};
 try{speechSynthesis.cancel();const u=new SpeechSynthesisUtterance(t);u.lang=/[ऀ-ॿ]/.test(t)?"hi-IN":"en-IN";u.rate=.85;u.onend=fin;speechSynthesis.speak(u)}catch(e){}
 setTimeout(fin,Math.min(25000,1500+t.length*80))}
async function send(text){if(STOPW.test(String(text).replace(WAKE,"")))return stopAll();
 if(GUARD_NEXT&&MODE!=="ask"){GUARD_NEXT=false;return scanText(text)}if(busy)return;busy=true;hfPause();const myGen=GEN;B.classList.add("thinking");show(maskOTP(text),T[L].think);$("hint").textContent="";
 try{const ctl=new AbortController(),to=setTimeout(()=>ctl.abort(),MODE==="ask"?20000:12000);
  const pend=PENDING;PENDING=null;hideOpts();
  const ep=MODE==="ask"?"/ask":"/command",payload=MODE==="ask"?{text,history:HIST}:{text,pending:pend,lang:L,contacts:BOOK,upis:UPIS,task:TASK,ctx:CTX,gh:GH,items:ITEMS.map(({id,text})=>({id,text})),sel:SEL};
  const r=await fetch(ep,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(payload),signal:ctl.signal});clearTimeout(to);
  if(!r.ok)throw new Error("Server "+r.status);
  const d=await r.json();if(myGen!==GEN)return;   // the user said "bas" meanwhile: drop this late reply
  B.classList.remove("thinking");const isAndroid=/Android/i.test(navigator.userAgent);const target=(isAndroid&&d.app_url)?d.app_url:d.url;const go=d.action==="open_url"&&target;
  const price=d.intent==="stock"&&d.data&&d.data.price?Number(d.data.price).toLocaleString("en-IN",{maximumFractionDigits:2}):null;
  if(d.data&&d.data.copy){try{navigator.clipboard.writeText(d.data.copy)}catch(e){}}
  if(d.data&&d.data.save_contact){const c=d.data.save_contact;BOOK[c.name]=c.number;LS.set("vaani_contacts",BOOK)}
  if(MODE!=="ask"){keepTask(d.task);if(d.ctx){CTX=d.ctx;LS.set("vaani_ctx",CTX)}}
  if(d.data&&d.data.save_upi){UPIS[d.data.save_upi.name]=d.data.save_upi.vpa;LS.set("vaani_upi",UPIS)}
  if(d.data&&d.data.gh_logout){GH=null;LS.set("vaani_gh",null)}
  if(d.data&&d.data.open_sheet)setTimeout(openSheet,600);
  if(d.data&&d.data.stop){stopAll(true);say(d.speak);return}
  if(d.action==="listen"){const q=d.data||{};PENDING=q.pending||null;show(text,"");
   const l=$("line");l.textContent=d.speak;l.className="question fade";if(q.card){addCard(d);l.textContent=""}showOpts(q.card==="upi"?[]:(q.options||[]));
   $("hint").textContent=L==="hi"?"बोलिए, या कोई बटन दबाइए":"Speak, or tap an answer";
   busy=false;if(d.data&&d.data.wake)AWAKE_UNTIL=Date.now()+12000;
   say(d.speak,()=>{if(myGen!==GEN)return;if(HF){AWAKE_UNTIL=Date.now()+12000;return}
     if((PENDING||TASK)&&!rec&&!q.card)setTimeout(()=>{try{startListen(false)}catch(e){}},250)});return}
  if(d.data&&d.data.card)addCard(d);
  else if(MODE==="ask"&&d.speak)addCard({speak:d.speak,data:{card:"answer",question:text,answer:d.speak}});
  if(d.action==="pick_file"){show(text,"",{pick:true});status("speak");say(d.speak,()=>{$("line").textContent=""});$("hint").textContent=T[L].idle;busy=false;return}
  show(text,"",{price:price,cur:d.data&&d.data.currency==="INR"?"₹":(d.data&&d.data.currency)||""});status("speak");
  if(MODE==="ask"){HIST.push({role:"user",content:text},{role:"assistant",content:d.speak});HIST=HIST.slice(-6);$("hint").textContent=T[L].askq}
  else $("hint").textContent=T[L].idle;
  say(d.speak,()=>{if(myGen!==GEN)return;if(go){status("open");setTimeout(()=>{if(myGen===GEN)tryOpen(d.app_url,d.url,{})},300)}
   else status("done")});
 }catch(e){if(myGen!==GEN)return;B.classList.remove("thinking");show(maskOTP(text),"");status("speak");say(T[L].net,()=>status("done"));
  $("hint").textContent=(e.name==="AbortError"?"Timeout: server took too long":String(e.message||e)).slice(0,80)}
 busy=false}

// ---------- results panel (answers, prices, scam alerts, UPI check) ----------
const IS_ANDROID=/Android/i.test(navigator.userAgent);
function el(tag,cls,txt){const e=document.createElement(tag);if(cls)e.className=cls;if(txt!=null)e.textContent=txt;return e}
function link(cls,txt,url,appUrl){const a=el("a",cls,txt);a.href=(IS_ANDROID&&appUrl)?appUrl:url;if(!/^(intent|tel|upi):/.test(a.href))a.target="_blank";a.rel="noopener";return a}
function stopVoice(){if(rec){try{rec.abort()}catch(e){}rec=null;B.classList.remove("listening")}speechSynthesis.cancel()}
function addCard(d){const x=d.data||{},hi=L==="hi",c=el("div","card");
 if(x.card==="scam"){c.classList.add(x.level);
  c.append(el("div","badge",x.verdict||x.level),el("h3","",x.title));
  if(x.message)c.append(el("div","msg","“"+x.message+"”"));
  const u=el("ul");(x.reasons||[]).forEach(r=>u.append(el("li","","• "+r)));c.append(u);
  if((x.evidence||[]).length)c.append(el("div","note",(hi?"किन शब्दों से पता चला: ":"Based on: ")+x.evidence.map(e=>"“"+e+"”").join(", ")));
  (x.advice||[]).forEach(r=>c.append(el("div","next","👉 "+r)));
  const b=el("div","btns");if(x.level==="danger")b.append(link("wa","💬 "+x.alert_label,x.alert_url,x.alert_app_url));
  if(x.level==="danger")b.append(link("red",hi?"📞 1930 साइबर हेल्पलाइन":"📞 1930 Cyber helpline","tel:1930"));c.append(b)}
 else if(x.card==="upi"){c.classList.add("upi");
  c.append(el("div","q",hi?"रुकिए, एक बार देख लीजिए":"Wait, check once"),el("div","amt","₹"+x.amount),
   el("div","to","→ "+x.payee),el("div","note",(hi?`${x.digits} अंक · ₹${x.tenx} नहीं · ${x.app}`:`${x.digits} digits · not ₹${x.tenx} · ${x.app}`)+(x.big?(hi?" · बड़ी रकम!":" · big amount!"):"")));
  const b=el("div","btns"),y=el("button","yes",hi?"✓ हाँ, सही है":"✓ Yes, correct"),n=el("button","no",hi?"✕ नहीं":"✕ No");
  y.onclick=()=>{stopVoice();b.remove();send(hi?"हाँ":"yes")};n.onclick=()=>{stopVoice();b.remove();send(hi?"नहीं":"no")};b.append(y,n);c.append(b)}
 else if(x.card==="upi_ok"){c.classList.add("ok");c.append(el("h3","",(hi?"✓ पुष्टि हुई: ₹":"✓ Confirmed: ₹")+x.amount+(x.payee?" → "+x.payee:"")),
  el("div","note",hi?`${x.app} में PIN सिर्फ आप खुद डालें। Vaani कभी पैसे नहीं भेजती।`:`Enter the PIN yourself in ${x.app}. Vaani never sends money.`))}
 else if(x.card==="upi_stop"){c.classList.add("stop");c.append(el("h3","",hi?"✕ पेमेंट रोका गया":"✕ Payment stopped"),el("div","note",hi?"कोई पैसा नहीं गया।":"No money was sent."))}
 else if(x.card==="answer"){if(x.question)c.append(el("div","q",x.question));c.append(el("div","",x.answer));
  if(x.more_url){const b=el("div","btns");b.append(link("ghost",x.more_label||"Google",x.more_url));c.append(b)}}
 else if(x.card==="prices"){c.append(el("div","q",hi?"दाम · Flipkart":"Prices · Flipkart"),el("h3","",x.product));
  if((x.items||[]).length)x.items.forEach(it=>{const r=link("row","",it.url);r.append(el("span","",it.title),el("b","",it.price));c.append(r)});
  else c.append(el("div","note",hi?"अभी दाम नहीं आ पाए, नीचे से देखिए।":"Couldn't load prices now, open below."));
  const b=el("div","btns");b.append(link("",x.label,x.open_url,x.open_app_url),link("ghost",x.compare_label,x.compare_url));c.append(b)}
 else if(x.card==="pay"){c.classList.add("upi");
  c.append(el("div","q",hi?"भुगतान · UPI":"Payment · UPI"),el("div","amt","₹"+x.amount),el("div","to","→ "+x.payee),
   el("div","note",x.prefilled?(hi?`${x.app} में नाम और रकम भरी हुई खुलेगी${x.vpa?" ("+x.vpa+")":""}`:`${x.app} opens with the name and amount filled in${x.vpa?" ("+x.vpa+")":""}`)
     :(hi?`${x.app} में ${x.payee} को चुनकर ₹${x.amount} डालिए`:`In ${x.app}, pick ${x.payee} and enter ₹${x.amount}`)),
   el("div","note",hi?"🔒 PIN सिर्फ पेमेंट ऐप में डालें। Vaani PIN कभी नहीं पूछेगी, और पैसे खुद नहीं भेजती।":"🔒 Enter your PIN only in the payment app. Vaani never asks for it and never sends money itself."));
  const b=el("div","btns"),go=el("button","yes",x.button);go.onclick=()=>{stopVoice();tryOpen(x.open_app_url,x.open_url,{name:x.app,alts:x.alts,store:x.store_url})};b.append(go);c.append(b)}
 else if(x.card==="launch_fail"){c.classList.add("caution");c.append(el("h3","",(hi?"⚠ ":"⚠ ")+x.name+(hi?" नहीं खुला":" didn't open")),
   el("div","note",hi?"इसका मतलब ये नहीं कि ऐप फ़ोन में नहीं है। फिर से दबाकर देखिए।":"That doesn't mean the app is missing. Try tapping again."));
  const b=el("div","btns"),r1=el("button","",hi?"↻ फिर से खोलें":"↻ Try again");r1.onclick=()=>tryOpen(x.appUrl,x.url,{name:x.name,alts:x.alts,store:x.store});b.append(r1);
  (x.alts||[]).forEach(a=>{const bb=el("button","ghost",a.label);bb.onclick=()=>tryOpen(a.app_url,a.url||a.app_url,{name:a.label});b.append(bb)});
  if(x.url&&/^https:/.test(x.url)&&!/play\.google\.com/.test(x.url)){const w=el("a","ghost",hi?"🌐 वेबसाइट पर खोलें":"🌐 Open the website");w.href=x.url;b.append(w)}
  if(x.store){const p=el("a","ghost",hi?"Play Store में देखें":"See in Play Store");p.href=x.store;p.target="_blank";b.append(p)}c.append(b)}
 else if(x.card==="contact"){c.classList.add("ok");c.append(el("h3","","👤 "+x.name),el("div","amt",x.number),
   el("div","note",hi?"✓ Vaani में सेव (सिर्फ इस फ़ोन के Vaani में)":"✓ Saved in Vaani (on this phone's Vaani only)"));
  const st=el("div","note",hi?"📇 फ़ोन की कॉन्टैक्ट लिस्ट में अभी नहीं है":"📇 Not in your phone contacts yet");c.append(st);
  const b=el("div","btns"),add=el("button","",hi?"📇 फ़ोन में जोड़ें":"📇 Add to phone");
  add.onclick=()=>{vcfDownload(x.vcf_name,x.vcf);st.textContent=hi?"📇 फ़ाइल तैयार है — उसे खोलकर 'Save' दबाइए, तब फ़ोन में जुड़ेगा":"📇 Ready to import: open the file and tap Save to add it to your phone"};b.append(add);
  if(x.wa){const w=el("button","wa","💬 "+x.wa.wa_label);w.onclick=()=>tryOpen(x.wa.wa_app_url,x.wa.wa_url,{name:"WhatsApp"});b.append(w);
   if(x.wa.text)c.append(el("div","note",hi?`💬 '${x.wa.text}' तैयार है — भेजने के लिए WhatsApp में Send दबाएँ (अभी भेजा नहीं गया)`:`💬 '${x.wa.text}' is ready. Tap Send in WhatsApp (not sent yet)`))}
  c.append(b)}
 else if(x.card==="wa"){c.append(el("h3","","💬 WhatsApp"));if(x.text)c.append(el("div","msg",x.text));
  c.append(el("div","note",hi?"अभी भेजा नहीं गया — WhatsApp में Send दबाइए":"Not sent yet. Tap Send in WhatsApp"));
  const b=el("div","btns"),w=el("button","wa",x.wa_label);w.onclick=()=>tryOpen(x.wa_app_url,x.wa_url,{name:"WhatsApp"});b.append(w);c.append(b)}
 else if(x.card==="caller"){c.classList.add("unknown");c.append(el("div","badge",x.status),el("div","amt",x.number),el("div","note",x.note));
  const b=el("div","btns");b.append(link("",("🔎 "+x.label),x.lookup_url));c.append(b)}
 else if(x.card==="travel"){c.append(el("div","q",hi?"यात्रा की योजना":"Trip plan"),el("h3","",x.title));const u=el("ul");(x.lines||[]).forEach(l=>u.append(el("li","",l)));c.append(u);
  c.append(el("div","msg",x.warn));const b=el("div","btns");(x.links||[]).forEach((k,i)=>b.append(link(i?"ghost":"",k.label,k.url)));c.append(b)}
 else if(x.card==="gh_auth"){c.append(el("h3","",hi?"GitHub जोड़िए":"Connect GitHub"),el("div","note",hi?"नीचे बटन दबाइए, यह कोड डालिए और Authorize दबाइए:":"Tap below, enter this code and press Authorize:"),el("div","amt",x.code));
  const b=el("div","btns"),o=link("",hi?"GitHub खोलें":"Open GitHub",x.verify_url),cp=el("button","ghost",hi?"कोड कॉपी करें":"Copy code");
  cp.onclick=()=>{try{navigator.clipboard.writeText(x.code)}catch(e){}};b.append(o,cp);c.append(b);ghPoll(x.device_code,x.interval)}
 else if(x.card==="after"){c.classList.add("danger");c.append(el("h3","","🚨 "+x.title));const u=el("ul");(x.steps||[]).forEach((st,i)=>u.append(el("li","",(i+1)+". "+st)));c.append(u);
  const b=el("div","btns");b.append(link("red",x.call_label,x.call),link("ghost",x.report_label,x.report_url));c.append(b)}
 else if(x.card==="stopped"){c.classList.add("stop");c.append(el("h3","",hi?"✕ रद्द":"✕ Cancelled"),el("div","note",hi?"कुछ नहीं किया गया।":"Nothing was done."))}
 else if(x.card==="song"){c.append(el("h3","","🎵 "+x.title),el("div","note",x.app))}
 else return;
 if(d.speak){c.append(el("div","tapsay",hi?"🔊 दोबारा सुनने के लिए दबाइए":"🔊 Tap to hear again"));
  c.onclick=e=>{if(e.target.closest("a,button"))return;if(x.item_id){SEL=x.item_id;LS.set("vaani_sel",SEL);
   document.querySelectorAll("#feed .card.sel").forEach(z=>z.classList.remove("sel"));c.classList.add("sel")}say(d.speak)}}
 if(x.item_id&&x.item_id===SEL)c.classList.add("sel");
 const f=$("feed");f.prepend(c);while(f.children.length>6)f.lastChild.remove();B.classList.add("hasfeed");f.scrollTop=0}


// ---------- opening apps: needs a tap on some phones; if it fails, say so and offer choices ----------
let LEFT=false;
document.addEventListener("visibilitychange",()=>{if(document.visibilityState==="hidden")LEFT=true});
window.addEventListener("pagehide",()=>{LEFT=true});window.addEventListener("blur",()=>{LEFT=true});
const PKG_NAMES={"net.one97.paytm":"Paytm","com.phonepe.app":"PhonePe","com.google.android.apps.nbu.paisa.user":"Google Pay","in.org.npci.upiapp":"BHIM",
 "com.whatsapp":"WhatsApp","com.flipkart.android":"Flipkart","in.amazon.mShop.android.shopping":"Amazon","com.myntra.android":"Myntra",
 "com.meesho.supply":"Meesho","in.swiggy.android":"Swiggy","com.application.zomato":"Zomato","com.google.android.youtube":"YouTube",
 "com.spotify.music":"Spotify","com.ubercab":"Uber","cris.org.in.prs.ima":"IRCTC","com.instagram.android":"Instagram"};
function pkgOf(u){const m=/package=([^;]+)/.exec(u||"");return m?m[1]:null}
function nameOf(appUrl,url,o){if(o&&o.name)return o.name;const p=pkgOf(appUrl);if(p&&PKG_NAMES[p])return PKG_NAMES[p];
 try{return new URL(url).hostname.replace(/^www\.|^m\./,"").split(".")[0].replace(/^./,c=>c.toUpperCase())}catch(e){return L==="hi"?"ऐप":"The app"}}
function tryOpen(appUrl,url,o){o=o||{};const target=(IS_ANDROID&&appUrl)?appUrl:url;if(!target)return;LEFT=false;
 try{location.href=target}catch(e){}
 setTimeout(()=>{if(LEFT||document.visibilityState!=="visible")return;const hi=L==="hi",nm=nameOf(appUrl,url,o);
  addCard({speak:hi?`${nm} नहीं खुला।`:`${nm} didn't open.`,data:{card:"launch_fail",name:nm,appUrl,url,alts:o.alts||[],
   store:o.store||(pkgOf(appUrl)?"https://play.google.com/store/apps/details?id="+pkgOf(appUrl):null)}});
  say(hi?`${nm} नहीं खुला। नीचे से फिर कोशिश कीजिए।`:`${nm} didn't open. Try again from the options below.`)},2600)}
function vcfDownload(name,vcf){try{const b=new Blob([vcf],{type:"text/vcard"}),a=document.createElement("a");a.href=URL.createObjectURL(b);a.download=name;document.body.append(a);a.click();a.remove()}catch(e){}}
function ghPoll(dc,iv){let n=0;const tick=async()=>{if(++n>60)return;try{const r=await fetch("/gh/poll",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({device_code:dc})});
  const j=await r.json();if(j.ok&&j.token){GH=j.token;LS.set("vaani_gh",GH);send(L==="hi"?"GitHub जुड़ गया":"GitHub connected");return}
  if(j.error==="expired_token"||j.error==="access_denied"||j.error==="not_configured")return}catch(e){}setTimeout(tick,(iv||5)*1000+500)};setTimeout(tick,(iv||5)*1000)}

// ---------- Guardian: "क्या यह सही है?" ----------
let GUARD_NEXT=false;
async function scanText(text){text=(text||"").trim();if(!text||busy)return;busy=true;closeSheet();stopVoice();hfPause();const myGen=GEN;const itemId=addItem(text);
 B.classList.add("thinking");show("🛡️ "+maskOTP(text.length>60?text.slice(0,60)+"…":text),L==="hi"?"जांच रही हूं…":"Checking…");$("hint").textContent="";
 try{const ctl=new AbortController(),to=setTimeout(()=>ctl.abort(),15000);
  const r=await fetch("/scam",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({text:maskOTP(text),lang:L,contacts:BOOK}),signal:ctl.signal});clearTimeout(to);
  if(!r.ok)throw new Error("Server "+r.status);const d=await r.json();if(myGen!==GEN)return;B.classList.remove("thinking");
  d.data.item_id=itemId;CTX=Object.assign({},CTX,{last_msg:{id:itemId,level:d.data.level}});LS.set("vaani_ctx",CTX);
  addCard(d);show("","");status("speak");say(d.speak,()=>status("done"))}
 catch(e){B.classList.remove("thinking");show("",L==="hi"?"जांच नहीं हो पाई। कोई लिंक मत दबाइए।":"Couldn't check. Don't click any link.")}
 $("hint").textContent=T[L].idle;busy=false}
const DEMO=[
 ["⚡ बिजली कटने का SMS","⚡ Electricity cut SMS","scan","Dear Consumer, your electricity power will be disconnected tonight at 9:30 PM because your previous month bill was not updated. Please contact our electricity officer 9876543210 immediately. Update now: http://bit.ly/mseb-bill-upd"],
 ["👮 डिजिटल अरेस्ट कॉल","👮 Digital arrest call","scan","This is CBI officer Rajesh. A parcel in your name with drugs was caught at Mumbai customs. You are under digital arrest. Do not tell your family. Transfer Rs 50,000 for verification now."],
 ["🎁 KBC लॉटरी","🎁 KBC lottery","scan","Congratulations! You have won Rs 25,00,000 in KBC Lucky Draw. To claim your prize pay Rs 4,999 processing fee and share the OTP sent to your mobile. WhatsApp 7012345678"],
 ["✅ असली बैंक SMS","✅ Real bank SMS","scan","Dear Customer, Rs 1,250 debited from A/c XX4321 on 01-12-26 for electricity bill payment via UPI. -SBI"],
 ["💸 Paytm: रमेश मेडिकल ₹500","💸 Paytm: Ramesh Medical ₹500","cmd",{hi:"पेटीएम से रमेश मेडिकल को पाँच सौ रुपये भेजो, UPI rameshmedical@paytm",en:"Paytm se Ramesh Medical ko paanch sau rupaye bhejo, UPI rameshmedical@paytm"}],
 ["🗣️ “लिंक दबाऊं क्या?”","🗣️ “Should I click the link?”","cmd",{hi:"अरे वो बिजली कटने का मैसेज आया है, लिंक दबाऊं क्या?",en:"I got a message that my electricity will be cut, should I click the link?"}]];
function openSheet(){const hi=L==="hi";
 $("s_t").textContent=hi?"🛡️ क्या यह सही है?":"🛡️ Is this real?";
 $("s_p").textContent=hi?"कोई अजीब मैसेज, कॉल या पेमेंट? Vaani जांच कर बताएगी।":"Strange message, call or payment? Vaani will check it.";
 $("s_clip").textContent=hi?"📋 कॉपी किया हुआ मैसेज जांचें":"📋 Check the message I copied";
 $("s_voice").textContent=hi?"🎤 बोलकर बताइए क्या हुआ":"🎤 Tell me by voice";
 $("s_pl").textContent=hi?"या मैसेज यहां चिपकाएं":"Or paste the message here";
 $("s_txt").placeholder=hi?"मैसेज यहां…":"Message here…";$("s_chk").textContent=hi?"🛡️ जांचें":"🛡️ Check";
 $("s_dl").textContent=hi?"डेमो · एक क्लिक में आज़माएं":"Demo scenarios · one tap";
 const box=$("s_demo");box.innerHTML="";DEMO.forEach(([h,e,kind,val])=>{const b=el("button","",hi?h:e);
  b.onclick=()=>{closeSheet();if(kind==="scan")scanText(val);else send(val[L])};box.append(b)});
 $("sheet").classList.add("on")}
function closeSheet(){$("sheet").classList.remove("on")}

// ---------- "Hey Vaani" / "Hello Vaani": hands-free listening while Vaani is open ----------
const WAKE=/^\s*(?:(?:hey|hello|helo|hallo|hi|ok|okay|hay|he|हे|हेलो|हैलो|हेल्लो|हाय|ओके)\s*[,!.]?\s*(?:vaani|vani|wani|baani|bani|vaanee|वाणी|वानी|बानी|वाणि)|(?:vaani|vaanee|वाणी))(?![a-zऀ-ॿ])[\s,!.।:?\-]*/i;
const STOPW=/^\s*(bas|bas karo|bas kar|bas kar do|bas vaani|stop|stop it|stop vaani|vaani stop|ruko|ruk jao|ruko vaani|chup|band karo|बस|बस करो|बस कर दो|रुको|रुक जाओ|स्टॉप|चुप|बंद करो)\s*[.!।]*$/i;
let HF=false,HFREC=null,AWAKE_UNTIL=0,HFPAUSE=0;
function hfUI(){const hi=L==="hi",b=$("hf");if(!b)return;
 if(!SR){b.textContent=hi?"🎤 इस ब्राउज़र में 'Hey Vaani' नहीं चलता — माइक दबाकर बोलिए":"🎤 'Hey Vaani' isn't available in this browser. Tap the mic to speak";b.disabled=true;return}
 b.textContent=HF?(hi?"👂 'Hey Vaani' चालू है":"👂 'Hey Vaani' is on"):(hi?"👂 'Hey Vaani' से बुलाना चालू करें":"👂 Turn on 'Hey Vaani'");
 B.classList.toggle("hf",HF);$("hftxt").textContent=hi?"माइक चालू है — “Hey Vaani” या “Hello Vaani” बोलिए":"Mic is on. Say “Hey Vaani” or “Hello Vaani”";
 $("hfstop").textContent=hi?"■ रोकें":"■ Stop"}
function hfPause(){HFPAUSE=Date.now();if(HFREC){try{HFREC.abort()}catch(e){}HFREC=null}}
function hfLoop(){if(!HF||HFREC||rec||speechSynthesis.speaking||Date.now()-HFPAUSE<700||document.visibilityState!=="visible")return;   // keeps listening while busy, so "bas" works
 const r=new SR();HFREC=r;r.lang=T[L].lang;r.continuous=true;r.interimResults=true;r.maxAlternatives=1;
 r.onresult=e=>{for(let i=e.resultIndex;i<e.results.length;i++){const txt=e.results[i][0].transcript.trim();
   if(STOPW.test(txt.replace(WAKE,""))&&txt.length<20){stopAll();return}       // "bas" acts at once, even mid-sentence
   if(e.results[i].isFinal)hfHeard(txt)}};
 r.onerror=e=>{if(e.error==="not-allowed"||e.error==="service-not-allowed"){HF=false;LS.set("vaani_hf",false);hfUI();
   show("",L==="hi"?"माइक की अनुमति नहीं मिली। माइक दबाकर बोलिए।":"Microphone permission was denied. Tap the mic to speak.")}};
 r.onend=()=>{if(HFREC===r)HFREC=null};
 try{r.start()}catch(e){HFREC=null}}
function hfHeard(txt){if(busy)return;   // while a request runs, only "bas" / Stop is acted on
 const m=WAKE.exec(txt);const hi=L==="hi";
 if(m){const rest=txt.slice(m[0].length).trim();hfPause();
  if(rest)send(rest);else{AWAKE_UNTIL=Date.now()+12000;show("",hi?"हाँ, बोलिए":"Yes, tell me");beep();say(hi?"हाँ, बोलिए":"Yes, tell me")}return}
 if(Date.now()<AWAKE_UNTIL||TASK||PENDING){AWAKE_UNTIL=0;hfPause();send(txt)}   // the answer to Vaani's question, or right after "Hey Vaani"
}
setInterval(hfLoop,800);
function hfToggle(){HF=!HF;LS.set("vaani_hf",HF);if(!HF)hfPause();else{AWAKE_UNTIL=0;beep()}hfUI()}
// "bas" / Stop: end listening, stop speaking, cancel whatever was pending, ignore late replies
function stopAll(silent){GEN++;HF=false;LS.set("vaani_hf",false);hfPause();STOPPED=true;
 if(rec){try{rec.abort()}catch(e){}rec=null}speechSynthesis.cancel();keepTask(null);PENDING=null;GUARD_NEXT=false;AWAKE_UNTIL=0;
 hideOpts();busy=false;B.classList.remove("listening","thinking");hfUI();
 if(!silent){show("",L==="hi"?"■ रुक गई — कुछ नहीं किया गया":"■ Stopped. Nothing was done");$("hint").textContent=T[L].idle}}
function hideOpts(){const o=$("opts");o.innerHTML="";o.style.display="none"}
function showOpts(list){const o=$("opts");o.innerHTML="";list.forEach(x=>{const b=document.createElement("button");b.textContent=x;
 b.onclick=()=>{if(rec){try{rec.abort()}catch(e){}rec=null;B.classList.remove("listening")}speechSynthesis.cancel();
  if(/^📋/.test(x)){hideOpts();keepTask(null);openSheet();return}send(x)};o.appendChild(b)});
 o.style.display=list.length?"flex":"none"}
const SR=window.SpeechRecognition||window.webkitSpeechRecognition;
$("mic").onclick=()=>{if(busy&&B.classList.contains("thinking"))return stopAll();hfPause();startListen(false)};
let AC=null;
function beep(){try{AC=AC||new (window.AudioContext||window.webkitAudioContext)();const o=AC.createOscillator(),g=AC.createGain();
 o.frequency.value=880;g.gain.setValueAtTime(.0001,AC.currentTime);g.gain.exponentialRampToValueAtTime(.25,AC.currentTime+.02);
 g.gain.exponentialRampToValueAtTime(.0001,AC.currentTime+.15);o.connect(g);g.connect(AC.destination);o.start();o.stop(AC.currentTime+.16)}catch(e){}}
// a sentence that stops on "ko / ki / and / to…" isn't finished: keep listening and join the parts
const DANGLING=/(^|\s)(ko|ki|ka|ke|se|par|pe|aur|to|and|the|on|in|for|with|of|mein|me|ya|or|को|की|का|के|से|पर|पे|और|में|या)$/i;
// "poora galat hai" / "wrong" / "phir se bolti hoon" -> forget what was said and listen again
const RESET=/((poora|pura|sab|bilkul|पूरा|सब|बिल्कुल)\s*(galat|गलत)|(galat|गलत)\s*(hai|है|ho gaya|हो गया|bol diya|बोल दिया)|\b(wrong|start again|scratch that|cancel that)\b|(phir|fir|फिर)\s*(se|से)\s*(bolta|bolti|boliye|bolo|बोलता|बोलती|बोलिए|बोलो)|(dobara|दोबारा)\s*(bolta|bolti|bolo|बोलता|बोलती|बोलो))/gi;
function afterReset(t){let last=-1,m;RESET.lastIndex=0;while((m=RESET.exec(t))){last=m.index+m[0].length}
 return last<0?null:t.slice(last).replace(/^[\s,.।]*((hoon|hu|hai|he|हूं|हूँ|है)(?=\s|$))?[\s,.।]*/i,"").trim()}
let HEARD="",RETRY=0,STOPPED=false,RESETS=0;
function startListen(cont){if(rec){STOPPED=true;rec.stop();return}if(busy)return;
 if(!SR){$("hint").textContent=T[L].chrome;return}
 if(!cont){HEARD="";RETRY=0;RESETS=0}STOPPED=false;
 speechSynthesis.cancel();rec=new SR();rec.lang=T[L].lang;rec.interimResults=true;rec.maxAlternatives=3;rec.continuous=false;
 let final="",interim="",errored="";
 rec.onstart=()=>{B.classList.add("listening");if(!cont){beep();show("",HEARD||"…")}$("hint").textContent=T[L].listen};
 rec.onresult=e=>{let f="",im="";for(const x of e.results){let best=x[0];for(let k=1;k<x.length;k++)if((x[k].confidence||0)>(best.confidence||0))best=x[k];
   if(x.isFinal)f+=best.transcript;else im+=best.transcript}
  final=f;interim=im;
  if(afterReset(HEARD+" "+f+" "+im)!==null){try{rec.stop()}catch(e){}}
  const live=(HEARD+" "+f+" "+im).trim();$("line").textContent=live;$("line").className=live.length>40?"small":""};
 rec.onerror=e=>{errored=e.error||"err"};
 rec.onend=()=>{rec=null;const got=(final||interim).trim();
  if(got)HEARD=(HEARD+" "+got).trim();
  const rest=afterReset(HEARD);
  if(rest!==null&&!STOPPED&&RESETS<4){RESETS++;RETRY=0;HEARD=rest;   // user said "galat hai": start over
   if(!rest){beep();show("",L==="hi"?"ठीक है, फिर से बोलिए":"Okay, say it again")}
   try{return startListen(true)}catch(e){}}
  if(rest!==null)HEARD=rest;
  // elderly users pause: if nothing was heard yet, or the sentence is unfinished, listen once more
  if(!STOPPED&&RETRY<2&&((!HEARD&&errored==="no-speech")||(HEARD&&DANGLING.test(HEARD)))){RETRY++;
   $("hint").textContent=HEARD?(L==="hi"?"बोलते रहिए…":"Go on…"):(L==="hi"?"फिर से बोलिए…":"Please speak…");
   try{return startListen(true)}catch(e){}}
  B.classList.remove("listening");const said=HEARD;HEARD="";
  if(said&&STOPW.test(said.replace(WAKE,"")))stopAll();
  else if(said)send(said);
  else if(errored==="not-allowed"||errored==="service-not-allowed"){show("",L==="hi"?"माइक की अनुमति दीजिए":"Please allow the microphone");$("hint").textContent=""}
  else if(PENDING){$("hint").textContent=L==="hi"?"माइक दबाकर जवाब दीजिए, या कोई बटन दबाइए":"Tap the mic to answer, or tap a button"}
  else{show("",T[L].err);$("hint").textContent=T[L].idle}};
 rec.start()}
$("lang").onclick=()=>{L=L==="hi"?"en":"hi";LS.set("vaani_lang",L);greet();hfUI();hfPause()};
$("pick").onclick=()=>$("file").click();
$("file").onchange=()=>{const f=$("file").files[0];$("file").value="";if(!f)return;
 if(f.size>15*1024*1024){show(f.name,L==="hi"?"फाइल बहुत बड़ी है":"File is too big");return}
 const rd=new FileReader();rd.onload=async()=>{busy=true;B.classList.add("thinking");show("📄 "+f.name,L==="hi"?"पढ़ रही हूं…":"Reading…");$("hint").textContent="";
  try{const ctl=new AbortController(),to=setTimeout(()=>ctl.abort(),40000);
   const r=await fetch("/summarize",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({name:f.name,b64:rd.result,lang:L}),signal:ctl.signal});clearTimeout(to);
   if(!r.ok)throw new Error("Server "+r.status);const d=await r.json();B.classList.remove("thinking");
   show("📄 "+f.name,"",{url:d.link||null,label:L==="hi"?"ChatGPT में हल पूछिए":"Get a solution in ChatGPT"});status("speak");say(d.speak,()=>status("done"));
  }catch(e){B.classList.remove("thinking");show("📄 "+f.name,"");status("speak");say(T[L].net,()=>status("done"));$("hint").textContent=String(e.message||e).slice(0,80)}
  $("hint").textContent=T[L].idle;busy=false};rd.readAsDataURL(f)};
let deferred=null;
window.addEventListener("beforeinstallprompt",e=>{e.preventDefault();deferred=e;const b=$("install");b.textContent=L==="hi"?"📲 होम स्क्रीन पर जोड़ें":"📲 Add to Home screen";b.style.display="block"});
$("install").onclick=async()=>{if(!deferred)return;deferred.prompt();await deferred.userChoice;deferred=null;$("install").style.display="none"};
window.addEventListener("appinstalled",()=>{$("install").style.display="none"});
if("serviceWorker" in navigator){navigator.serviceWorker.register("/sw.js").catch(()=>{})}
$("mode").onclick=()=>{if(busy)return;MODE=MODE==="ask"?"do":"ask";B.classList.toggle("ask",MODE==="ask");HIST=[];speechSynthesis.cancel();greet()};
if(new URLSearchParams(location.search).get("mode")==="ask"){MODE="ask";B.classList.add("ask")}
$("guard").onclick=()=>{if(!busy)openSheet()};
$("hf").onclick=hfToggle;$("hfstop").onclick=()=>stopAll();
if(LS.get("vaani_hf",false)&&SR){HF=true}$("sx").onclick=closeSheet;
$("sheet").onclick=e=>{if(e.target.id==="sheet")closeSheet()};
$("s_chk").onclick=()=>{const t=$("s_txt").value;if(t.trim()){$("s_txt").value="";scanText(t)}};
$("s_voice").onclick=()=>{closeSheet();GUARD_NEXT=true;startListen(false);setTimeout(()=>{$("hint").textContent=L==="hi"?"मैसेज पढ़कर सुनाइए या बताइए क्या हुआ":"Read the message aloud or tell me what happened"},400)};
$("s_clip").onclick=async()=>{try{const t=await navigator.clipboard.readText();if(t&&t.trim())scanText(t);
  else{closeSheet();show("",L==="hi"?"पहले मैसेज को दबाकर रखें और कॉपी करें":"First long-press the message and copy it")}}
 catch(e){$("s_txt").focus();$("s_p").textContent=L==="hi"?"कॉपी नहीं पढ़ पाई — मैसेज नीचे चिपकाइए":"Couldn't read the clipboard, paste it below"}};
greet();hfUI();
{const P=new URLSearchParams(location.search);if(P.get("scan"))setTimeout(()=>scanText(P.get("scan")),300);
 else if(P.get("guard"))openSheet();
 if(P.get("scan")||P.get("guard"))history.replaceState(null,"","/")}
</script></body></html>
"""


@app.get("/", response_class=HTMLResponse)
def home():
    return PAGE


# ---------------- App icons (generated) ----------------
ICON_192 = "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"
ICON_512 = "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7NNvAsBaBNx1n+9wdgLwOLp4/0uvl4Z7jel/FR/IcpClH1RL+U3cYB0Ksw9/2TtBy41Avfigj+yzefcz9/ndLicAj6OOW156Q7HbL8H3IfqPWQ7q6we0EAArs1QQgFgQlHX/BhWIY9/WmgDgznu/z381nAA8TiXe95IbM1wblO9H73ZEfDnln5IATJaArRFoGB9Uq0BCTbD73j597/f7r4MTgMcpxs0veXtN92cEoMP1H4MfwC6FbgLZ/gSg6f6Wk7zDZJ9aFYgpAj7l0O8E4P8KHu998Tvs9u8Q/WegA1wj+rN9n50JwKAI6Wm+zgcDVSBN9vnkPT/gL3sPJwCPKN7z4ncycn9v/ccgBzUYwpaW0CYCkFs/6wuCLjZAWQWK/wq7J3zinh/0F7mHE4CHFu9+0bs0+7eRDxK07Yz4dgJQmv1NN3itBKA1ApX4gPkOa1QghhI+/sUf8he2hxOAhzVuetFNpnYgs+DDv6tCah3ClpbW9SGAxoJAo6shQ79FK/iOL/6wv5g9nAA8GuNdL3y3oR2IUXg45C1YvqoDrBnCNgLQixLbWIDc+WMxfi0+cBfd/2Nf+BF/6Xo4AXh0i3e+8D1sgr9XP6BR9B+TANp1/4IoZCgRPvqFH/MXqocTgMdY8Y4XvFfWf4yCTwfEPygCGIEPKnT/1SMf+fyP+4vTwwnAY6K48QU3Q6EftJEPmhHfNhRWRQBjFQTZu02iEMCHP/cT/lL0cALw2Fvc8PxbbIJPyQAwGcI6AVgahKwEYO/9F96tMH5rbYDbP/eT/sLzcALwOKy4/nnvNxsAdXzAQnwF1I5CAPXfZNklFkWhD372p/wF5uEE4DGDuPZ5txYFH9UBzlqAZkoAFRDP2wAfuPth/nLycALwmGtc89zbBhvC7YjfiwAa+KDZ+L317p/2l42HE4DHscXVz7ldBVZjR9BQxB+xIKg1fjfv3nLXWf7y8HAC8DiVuPLZHzJavqV390AAyQRWA+IDwM2febi/DDycADw84IpnfaSVAJIGoWrEryMAwyiA1Bf0njsf4T9oDycAD49yXPbMOyx8wLSEFnerVRNAC+Lf9OlH+g/RwwnAw6NbXPqMT5SnwCYngHd86tH+o/FwAvDw2HNc8vTP9OCDCOKv//jj/B/WwwnAw8PDw+MYYuH/BB4eHh5OAB4eHh4eTgAeHh4eHk4AHh4eHh5OAB4eHh4eTgAeHh4eHk4AHh4eHh5OAB4eHh4eTgAeHh4eHk4AHh4eHh5OAB4eHh4eTgAeHh4eHk4AHh4eHh5OAB4eHh4eTgAeHh4eHk4AHh4eHh5OAB4eHh4eTgAeHh4eHk4AHh4eHh5OAB4eHh4eTgAeHh4eHk4AHh4eHh5OAB4eHh4eTgAeHh4eTgAeHh4eHk4AHh4eHh5OAB4eHh4eTgAeHh4eHk4AHh4eHh5OAB4eHh4eTgAeHh4eHk4AHh4eHh5OAB4eHh4eTgAeHh4eHk4AHh4eHh5OAB4eHh4eTgAeHh4eHk4AHh4eHh5OAB4eHh4eTgAeHh4eHk4AHh4eHh5OAB4eHh4eTgAeHh4eHk4AHh4eHh5OAB4eHh4eTgAeHh4eHk4AHh4eHk4AHh4eHh5OAB4eHh4eTgAeHh4eHkce/z/4102wz65VHwAAAABJRU5ErkJggg=="
