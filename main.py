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
GROQ_KEY = os.getenv("GROQ_API_KEY") or ""
llm = None
MODEL = os.getenv("MODEL", "llama-3.3-70b-versatile")
if GROQ_KEY:
    try:
        from openai import OpenAI
        llm = OpenAI(api_key=GROQ_KEY, base_url="https://api.groq.com/openai/v1")
    except Exception as e:
        print("LLM disabled:", e)

SYSTEM = """Turn the user's spoken command (English/Hindi/Hinglish) into ONE JSON object. JSON only.
{"intent":"youtube","query":"..."} | {"intent":"stock","ticker":"YAHOO_TICKER","name":"..."} (NSE stocks end .NS)
{"intent":"search","query":"..."} | {"intent":"call","number":"..."} | {"intent":"whatsapp","text":"..."}
{"intent":"maps","query":"..."} | {"intent":"open_url","url":"https://..."}
{"intent":"shop","store":"flipkart|amazon|meesho|blinkit","query":"...","budget":number|null}
{"intent":"compare","query":"product","budget":number|null}  (user wants cheapest across apps)
{"intent":"food","app":"swiggy|zomato","query":"dish"} | {"intent":"cab","dest":"..."} | {"intent":"news"}
{"intent":"hotel","place":"...","budget":number|null}
{"intent":"chat","reply":"short spoken answer, max 2 sentences"}"""


def llm_parse(text):
    res = llm.chat.completions.create(
        model=MODEL, temperature=0, response_format={"type": "json_object"},
        messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}],
        timeout=8,
    )
    return json.loads(res.choices[0].message.content)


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

# Android package for each website -> Vaani opens the real installed app (falls back to the website)
PACKAGES = {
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
    pkg = next((p for k, p in sorted(PACKAGES.items(), key=lambda kv: -len(kv[0])) if host_path.startswith(k)), None)
    if not pkg:
        return None
    return f"intent://{rest}#Intent;scheme=https;package={pkg};S.browser_fallback_url={q(url, safe='')};end"

FILLER = r"\b(hey|hi|please|plz|can you|could you|i want to|i wanna|vaani|jarvis|agent|bhai|yaar|zara|na)\b"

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
    "ओपन": "open", "प्ले": "play", "सॉन्ग": "song", "सोंग": "song", "सॉन्ग्स": "songs", "म्यूजिक": "music",
    "म्यूज़िक": "music", "सर्च": "search", "वेदर": "weather", "वैदर": "weather", "टेंपरेचर": "temperature",
    "टेम्परेचर": "temperature", "टाइम": "time", "डेट": "date", "प्राइस": "price", "स्टॉक": "stock",
    "स्टॉक्स": "stocks", "मार्केट": "market", "डायरेक्शन": "directions", "डायरेक्शंस": "directions",
    "नेविगेट": "navigate", "मैप्स": "maps", "सेंड": "send", "टेक्स्ट": "text", "डायल": "dial", "बुक": "book",
    "बाय": "buy", "शॉपिंग": "shopping", "चीप": "cheap", "चीपेस्ट": "cheapest", "बेस्ट": "best", "रूम": "room",
    "फूड": "food", "न्यूज": "news", "हेडलाइंस": "headlines", "ट्रांसलेट": "translate", "व्हाट्सप्प": "whatsapp",
    "वॉट्सएप": "whatsapp", "वॉट्सऐप": "whatsapp", "व्हाट्सअप": "whatsapp", "स्पॉटिफाई": "spotify",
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
    "के लिए": "liye", "लिए": "liye", "शो": "show", "फाइंड": "find", "प्ले स्टोर": "play store", "कैमरा": "camera", "मूवी": "movie",
    "न्यूज़": "news", "होटल्स": "hotels", "फ्लाइट": "flight", "फ्लाइट्स": "flights", "टिकट": "ticket",
    "यूट्यूब": "youtube", "क्या": "kya", "कितना": "kitna", "चलाइए": "chalao", "बजाइए": "bajao", "खोलिए": "kholo",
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


def find_contact(t):
    for name in sorted(set(CONTACTS) | set(INSTAGRAM), key=len, reverse=True):
        if has(t, r"\b" + re.escape(name) + r"\b"):
            return name
    return None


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
def rule_parse(text):
    t = norm(text)
    if not t:
        return None

    # ---- food delivery ----
    if has(t, r"\b(swiggy|zomato|khana|pizza|biryani|burger|food|dosa|momos|paneer|thali)\b") and \
            has(t, r"\b(order|mangao|swiggy|zomato|khana|food|deliver|delivery|want|chahiye|khana)\b"):
        app_ = "zomato" if "zomato" in t else "swiggy"
        dish = strip_words(t, ["order", "mangao", "swiggy", "zomato", "food", "from", "on", "se", "a", "some",
                               "deliver", "delivery", "i", "want", "chahiye", "karo", "do", "me", "for", "khana", "open", "kholo",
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
        return {"intent": "shop", "store": store, "query": item, "budget": budget}

    # ---- cab ----
    if has(t, r"\b(cab|taxi|uber|ola|rapido|auto)\b"):
        dest = strip_words(t, ["book", "a", "an", "cab", "taxi", "uber", "ola", "rapido", "auto", "to", "for",
                               "me", "karo", "bulao", "jana", "se", "tak", "le", "chalo", "get", "under", "do", "mere", "liye", "ke",
                               "open", "kholo", "khol", "launch", "start", "app"])
        return {"intent": "cab", "dest": dest}

    # ---- trains ----
    if has(t, r"\b(train|trains|irctc)\b"):
        route = strip_words(t, ["show", "find", "book", "train", "trains", "irctc", "ticket", "batao", "dikhao", "ki",
                                "kab", "hai", "jana"])
        return {"intent": "search", "query": "trains " + route.replace(" se ", " to "), "speak": "Here are the trains",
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
        return {"intent": "search", "query": f"{name} share price", "speak": f"Checking {name} share price"}

    # youtube / music
    if has(t, r"\b(youtube|yt)\b") or has(t, r"^(play|laga)\b") or has(t, r"\b(bajao|chalao|lagao)\b") or has(t, r"\b(song|songs|gaana|gana|music|video|bhajan)\b"):
        query = strip_words(t, ["open", "youtube", "yt", "on", "in", "and", "play", "search", "for",
                                "bajao", "chalao", "laga", "lagao", "do", "kholo", "pe", "par", "me", "mein",
                                "start", "launch", "go", "to", "some", "a", "gaana", "gana", "song", "karo", "video", "music"])
        return {"intent": "youtube", "query": query}

    # ---- Instagram DM ----
    if has(t, r"\b(instagram|insta|ig)\b") and has(t, r"\b(message|msg|dm|bhejo|chat|text|send|baat)\b"):
        who = next((n for n in sorted(INSTAGRAM, key=len, reverse=True) if has(t, r"\b" + re.escape(n) + r"\b")), None) \
            or find_contact(t)
        m = re.search(r"\b(saying|that|ki|bolo|likho)\b(.*)$", t)
        return {"intent": "ig_dm", "to": who, "text": m.group(2).strip() if m else ""}

    # instagram DM (before whatsapp: both use "message")
    if has(t, r"\b(instagram|insta)\b") and has(t, r"\b(message|msg|dm|text|bhejo|send|chat|reply)\b"):
        who = find_contact(t)
        m = re.search(r"\b(saying|that|ki|bolo|likho|:)\b(.*)$", t)
        body = m.group(2).strip() if m else ""
        return {"intent": "ig_dm", "to": who, "text": body}

    # whatsapp / message
    if has(t, r"\b(whatsapp|message|msg|text|bhejo)\b"):
        who = find_contact(t)
        m = re.search(r"\b(saying|that|ki|bolo|likho|:)\b(.*)$", t)
        body = m.group(2).strip() if m else strip_words(t, ["send", "a", "message", "msg", "on", "whatsapp",
                                                            "open", "to", "bhejo", "kholo", "text", "karo",
                                                            who or "zzz"])
        return {"intent": "whatsapp", "text": body, "to": who}

    # call
    if has(t, r"\b(call|dial|phone|ring)\b"):
        digits = re.sub(r"\D", "", t)
        who = find_contact(t)
        if len(digits) < 5 and who:
            return {"intent": "call", "number": CONTACTS.get(who, ""), "to": who}
        return {"intent": "call", "number": digits if len(digits) >= 5 else ""}

    # maps
    if has(t, r"\b(direction|directions|navigate|route|map|maps|where is|near me|nearby|rasta|kaise jaye)\b"):
        query = strip_words(t, ["show", "me", "get", "give", "directions", "direction", "navigate", "route",
                                "to", "the", "map", "maps", "open", "on", "where", "is", "rasta", "kaise",
                                "jaye", "take", "for", "search", "find", "show"])
        if not query:
            return {"intent": "open_url", "url": "https://maps.google.com", "speak": "Opening Maps"}
        return {"intent": "maps", "query": query}

    # weather
    if has(t, r"\b(weather|mausam|temperature|rain|baarish)\b"):
        return {"intent": "search", "query": strip_words(t, ["what's", "whats", "what", "is", "the", "tell", "me"]),
                "speak": "Here's the weather", "speak_hi": "मौसम दिखा रही हूं"}

    # explicit search
    if has(t, r"^(search|google|find|look up|search for)\b") or has(t, r"\b(search karo|dhundo|google par|google pe|google on)\b"):
        return {"intent": "search", "query": strip_words(t, ["search", "for", "google", "find", "look", "up",
                                                             "karo", "dhundo", "on", "par", "pe", "kya", "hai"])}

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


def execute(p, raw_text):
    hi = re.search(r"[\u0900-\u097F]", raw_text) is not None   # user spoke Hindi -> answer in Hindi

    def T(en, hin):
        return hin if hi else en

    i = p.get("intent", "chat")

    if i == "youtube":
        query = (p.get("query") or "").strip()
        url = f"https://www.youtube.com/results?search_query={q(query)}" if query else "https://www.youtube.com"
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

    if i == "search":
        query = p.get("query") or raw_text
        return out(i, T(p.get("speak") or f"Searching {query}", p.get("speak_hi") or "ढूंढ रही हूं"), f"https://www.google.com/search?q={q(query)}")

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

    if i == "call" and p.get("to") and not p.get("number"):
        who = p.get("_hi") or p["to"].title()
        return out(i, T(f"{who}'s number isn't saved yet. Opening the dialer", f"{who} का नंबर सेव नहीं है, फोन खोल रही हूं"), "tel:")

    if i == "call" and p.get("to"):
        who = p.get("_hi") or p["to"].title()
        return out(i, T(f"Calling {who}", f"{who} को कॉल लगा रही हूं"), f"tel:+{p['number']}")

    if i == "whatsapp" and p.get("to"):
        who, text = p.get("_hi") or p["to"].title(), p.get("text", "")
        num = CONTACTS.get(p["to"], "")
        if num:
            return out(i, T(f"Your message to {who} is ready. Just tap send", f"{who} के लिए मैसेज तैयार है, बस भेजें दबाइए"),
                       f"https://wa.me/{num}?text={q(text)}")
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
        return out(i, T(f"Finding {query}", "रास्ता दिखा रही हूं"), f"https://www.google.com/maps/search/?api=1&query={q(query)}")

    if i == "open_url" and p.get("url"):
        return out(i, T(p.get("speak") or "Opening it", p.get("speak_hi") or "खोल रही हूं"), p["url"])

    if i == "chat" and p.get("reply"):
        r = p["reply"]
        if hi and r.startswith("It's "):
            r = "अभी " + r[5:] + " बजे हैं"
        elif hi and r.startswith("Today is "):
            r = "आज " + r[9:] + " है"
        elif hi and r.startswith("Hi, I am Vaani"):
            r = "नमस्ते, मैं वाणी हूं। बोलिए, क्या करना है?"
        return out("chat", r)

    # last resort: Google it
    return out("search", T("Here's what I found", "यह मिला"), f"https://www.google.com/search?q={q(raw_text)}")


class Command(BaseModel):
    text: str


@app.get("/health")
def health():
    return {"ok": True, "llm": bool(llm)}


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


def handle(cmd: Command):
    text = (cmd.text or "").strip()
    if not text:
        return out("error", "I didn't hear anything. Try again.")
    p = rule_parse(text)
    source = "rules"
    if p is None and llm:
        try:
            p, source = llm_parse(text), "llm"
        except Exception as e:
            print("LLM failed:", e)
    res = execute(p or {}, text)
    res["source"] = source if p else "fallback"
    res["heard"] = text
    print(f"[{res['source']}] {text!r} -> {res['intent']} | {res['speak']} | {res['url']}")
    return res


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
    if not llm:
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
        res = llm.chat.completions.create(model=MODEL, temperature=0.4, max_tokens=220, messages=msgs, timeout=10)
        reply = res.choices[0].message.content.strip()
    except Exception as e:
        print("ask failed:", e)
        reply = "माफ़ कीजिए, अभी जवाब नहीं दे पाई। फिर से पूछिए।" if hi else "Sorry, I couldn't answer right now. Please ask again."
    print(f"[ask] {text!r} -> {reply[:80]!r}")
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
    if not llm:
        preview = text[:300]
        msg = (f"AI कुंजी नहीं लगी है, इसलिए पूरा नहीं समझा पाई। शुरुआत में लिखा है: {preview}" if hi
               else f"The AI key isn't set up, so I can't explain it fully. It starts with: {preview}")
        return {"intent": "chat", "action": "none", "url": None, "app_url": None, "link": link, "data": None, "speak": msg}
    try:
        msgs = [{"role": "system", "content": DOC_SYSTEM.format(lang="simple Hindi in Devanagari" if hi else "simple English")},
                {"role": "user", "content": (d.question + "\n\n" if d.question else "") + "Document:\n" + text}]
        res = llm.chat.completions.create(model=MODEL, temperature=0.2, max_tokens=350, messages=msgs, timeout=20)
        reply = res.choices[0].message.content.strip()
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
    "shortcuts": [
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
PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=5.0, viewport-fit=cover"/>
<meta name="theme-color" content="#effdf4"/>
<meta name="mobile-web-app-capable" content="yes"/>
<title>Vaani — Bolo. Ho Gaya.</title>
<link rel="manifest" href="/manifest.webmanifest"/>
<link rel="icon" href="/icon-192.png"/>
<link rel="apple-touch-icon" href="/icon-192.png"/>
<link rel="preconnect" href="https://fonts.googleapis.com"/>
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin/>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Plus+Jakarta+Sans:wght@500;600;700&family=Tiro+Devanagari+Hindi&display=swap" rel="stylesheet"/>
<link href="https://fonts.googleapis.com/css2?family=Material+Symbols+Outlined:opsz,wght,FILL,GRAD@24..48,100..700,0..1,-50..200" rel="stylesheet"/>
<script src="https://cdn.tailwindcss.com"></script>
<script id="tailwind-config">
tailwind.config = {
  darkMode: "class",
  theme: {
    extend: {
      colors: {
        "secondary": "#256958",
        "surface-dim": "#cfddd5",
        "secondary-fixed": "#adf0da",
        "outline-variant": "#bdc9c3",
        "on-secondary-fixed": "#002018",
        "on-primary-container": "#f4fff9",
        "tertiary": "#48642d",
        "secondary-container": "#aaedd7",
        "tertiary-container": "#607d43",
        "inverse-primary": "#74d8bd",
        "primary-fixed-dim": "#74d8bd",
        "inverse-surface": "#27332e",
        "surface": "#effdf4",
        "on-primary": "#ffffff",
        "on-primary-fixed-variant": "#005141",
        "on-tertiary-container": "#f9ffeb",
        "on-primary-fixed": "#002019",
        "surface-bright": "#effdf4",
        "on-secondary": "#ffffff",
        "on-surface": "#121e19",
        "error": "#ba1a1a",
        "primary-fixed": "#91f5d8",
        "on-error": "#ffffff",
        "on-tertiary-fixed": "#0d2000",
        "surface-container-high": "#deebe3",
        "surface-tint": "#006b57",
        "on-secondary-fixed-variant": "#005140",
        "surface-container": "#e3f1e9",
        "on-tertiary": "#ffffff",
        "tertiary-fixed": "#cbeda8",
        "surface-container-low": "#e9f7ef",
        "on-surface-variant": "#3e4945",
        "primary-container": "#05846c",
        "on-tertiary-fixed-variant": "#334e1a",
        "error-container": "#ffdad6",
        "inverse-on-surface": "#e6f4ec",
        "on-error-container": "#93000a",
        "tertiary-fixed-dim": "#b0d18e",
        "on-secondary-container": "#2b6e5c",
        "outline": "#6e7a75",
        "background": "#effdf4",
        "secondary-fixed-dim": "#91d4be",
        "on-background": "#121e19",
        "primary": "#006855",
        "surface-variant": "#d8e6de",
        "surface-container-highest": "#d8e6de",
        "surface-container-lowest": "#ffffff"
      },
      borderRadius: { "DEFAULT": "0.25rem", "lg": "0.5rem", "xl": "0.75rem", "full": "9999px" },
      spacing: {
        "gutter": "1.5rem", "margin-mobile": "1.25rem", "space-2xl": "4.5rem",
        "space-xl": "3rem", "space-sm": "0.75rem", "space-md": "1.25rem",
        "margin": "3rem", "space-lg": "2rem", "space-xs": "0.5rem", "gutter-mobile": "1rem"
      },
      fontFamily: {
        "label-lg": ["Inter", "sans-serif"],
        "body-md": ["Inter", "sans-serif"],
        "headline-md-mobile": ["Plus Jakarta Sans", "sans-serif"],
        "label-md": ["Inter", "sans-serif"],
        "display-lg-mobile": ["Plus Jakarta Sans", "sans-serif"],
        "display-lg": ["Plus Jakarta Sans", "sans-serif"],
        "headline-lg": ["Plus Jakarta Sans", "sans-serif"],
        "headline-md": ["Plus Jakarta Sans", "sans-serif"],
        "body-xl": ["Inter", "sans-serif"],
        "voice-prompt": ["Plus Jakarta Sans", "sans-serif"],
        "body-lg": ["Inter", "sans-serif"],
        "headline-lg-mobile": ["Plus Jakarta Sans", "sans-serif"]
      },
      fontSize: {
        "label-lg": ["18px", { lineHeight: "24px", letterSpacing: "0.01em", fontWeight: "600" }],
        "body-md": ["17px", { lineHeight: "26px", fontWeight: "400" }],
        "headline-md-mobile": ["22px", { lineHeight: "30px", fontWeight: "600" }],
        "label-md": ["15px", { lineHeight: "22px", fontWeight: "500" }],
        "display-lg-mobile": ["34px", { lineHeight: "42px", letterSpacing: "-0.01em", fontWeight: "700" }],
        "display-lg": ["48px", { lineHeight: "58px", letterSpacing: "-0.02em", fontWeight: "700" }],
        "headline-lg": ["36px", { lineHeight: "46px", letterSpacing: "-0.01em", fontWeight: "600" }],
        "headline-md": ["28px", { lineHeight: "38px", fontWeight: "600" }],
        "body-xl": ["22px", { lineHeight: "34px", fontWeight: "400" }],
        "voice-prompt": ["24px", { lineHeight: "34px", letterSpacing: "-0.01em", fontWeight: "500" }],
        "body-lg": ["19px", { lineHeight: "30px", fontWeight: "400" }],
        "headline-lg-mobile": ["26px", { lineHeight: "34px", fontWeight: "600" }]
      }
    }
  }
};
</script>
<style>
@layer base {
  html, body { margin: 0; padding: 0; width: 100%; overflow-x: hidden; }
  body { overscroll-behavior-y: none; background: #effdf4; color: #121e19; }
}
.pb-safe { padding-bottom: env(safe-area-inset-bottom, 0px); }
.pt-safe { padding-top: env(safe-area-inset-top, 0px); }
::-webkit-scrollbar { display: none; }
.material-symbols-outlined { font-variation-settings: 'OPSZ' 24, 'wght' 400, 'FILL' 0, 'GRAD' 0; }
body.high-contrast { --hc-border: 2px solid #103F35; }
body.high-contrast .bg-surface-container-lowest,
body.high-contrast .bg-surface-container-low,
body.high-contrast .bg-surface-container { border: 2px solid #145C4B !important; }
body.high-contrast .text-on-surface-variant { color: #121e19 !important; font-weight: 500; }
body.extra-large-text { font-size: 120%; }
body.extra-large-text #hero-title { font-size: clamp(36px, 5vw, 56px); line-height: 1.2; }
body.extra-large-text #micMainLabel { font-size: 32px; }
body.extra-large-text #activeStateFeedback p { font-size: 26px; line-height: 1.45; }
@keyframes wavePulse { 0%, 100% { transform: scaleY(0.45); } 50% { transform: scaleY(1.15); } }
.wave-anim span { animation: wavePulse 0.85s ease-in-out infinite; transform-origin: center; }
.wave-anim span:nth-child(2) { animation-delay: 0.12s; }
.wave-anim span:nth-child(3) { animation-delay: 0.24s; }
.wave-anim span:nth-child(4) { animation-delay: 0.36s; }
.wave-anim span:nth-child(5) { animation-delay: 0.48s; }
</style>
</head>
<body class="bg-surface text-on-surface antialiased min-h-screen flex flex-col font-body-md selection:bg-secondary-fixed">

<!-- Hidden PDF file input & PWA Install Banner -->
<input type="file" id="pdfFileInput" accept="application/pdf,.pdf" hidden/>
<button id="installBtn" class="hidden fixed left-1/2 -translate-x-1/2 top-24 z-50 min-h-[44px] px-5 py-2 rounded-full bg-primary text-on-primary font-label-md font-semibold shadow-lg items-center gap-2 hover:bg-primary-container transition-colors" type="button">
  <span class="material-symbols-outlined text-[20px]">install_mobile</span>
  <span id="installLabel">Add to Home screen</span>
</button>

<!-- TOP HEADER (Desktop + Mobile responsive) -->
<header class="fixed top-0 left-0 right-0 z-50 pt-safe bg-surface/95 backdrop-blur-xl shadow-[0_1px_8px_rgba(0,0,0,0.04)]">
  <div class="h-20 max-w-7xl mx-auto px-5 md:px-6 lg:px-12 flex items-center justify-between gap-3">
    <!-- Brand -->
    <a href="#home" onclick="navigateTo('home');return false;" class="flex flex-col md:flex-row md:items-baseline md:gap-3 select-none hover:opacity-95 transition-opacity">
      <span class="font-headline-lg-mobile md:font-headline-md text-[26px] md:text-[28px] leading-tight tracking-tight text-primary font-bold">Vaani</span>
      <span class="font-label-md text-[14px] md:text-[15px] text-on-surface-variant font-medium tracking-wide">Bolo. Ho Gaya.</span>
    </a>

    <!-- Desktop Navigation -->
    <nav class="hidden md:flex items-center gap-2 lg:gap-4" aria-label="Primary Navigation">
      <a href="#home" id="nav-desk-home" onclick="navigateTo('home');return false;" class="nav-desk-link min-h-[48px] px-5 py-2.5 rounded-full font-label-lg text-[18px] transition-colors flex items-center justify-center bg-surface-container-high text-on-surface font-semibold">Home</a>
      <a href="#settings" id="nav-desk-settings" onclick="navigateTo('settings');return false;" class="nav-desk-link min-h-[48px] px-5 py-2.5 rounded-full font-label-lg text-[18px] text-on-surface-variant hover:bg-surface-container hover:text-on-surface transition-colors flex items-center justify-center">Settings</a>
      <a href="#help" id="nav-desk-help" onclick="navigateTo('help');return false;" class="nav-desk-link min-h-[48px] px-5 py-2.5 rounded-full font-label-lg text-[18px] text-on-surface-variant hover:bg-surface-container hover:text-on-surface transition-colors flex items-center justify-center">Help &amp; Support</a>
    </nav>

    <!-- Language Selector -->
    <div class="flex items-center">
      <div class="relative inline-flex items-center min-h-[48px] px-3.5 md:px-4 py-1.5 bg-surface-container md:bg-surface-container-low rounded-full hover:bg-surface-container transition-colors">
        <span aria-hidden="true" class="material-symbols-outlined text-primary mr-1.5 md:mr-2 select-none text-[22px]">language</span>
        <select id="headerLangSelect" aria-label="Select display and voice language" class="bg-transparent font-label-md text-[15px] text-on-surface font-semibold cursor-pointer focus:outline-none appearance-none pr-6">
          <option value="en">English</option>
          <option value="hi">हिन्दी (Hindi)</option>
          <option value="hng">Hinglish</option>
        </select>
        <span aria-hidden="true" class="material-symbols-outlined absolute right-2.5 pointer-events-none text-on-surface-variant text-[18px]">expand_more</span>
      </div>
    </div>
  </div>
</header>

<!-- MAIN CONTENT -->
<main class="w-full flex-1 pt-20 pb-24 md:pb-8 bg-surface">
  <div class="max-w-7xl mx-auto px-5 md:px-6 lg:px-12 py-5 md:py-8 min-h-[calc(100vh-5rem-4.5rem)]">

    <!-- ==================== VIEW 1: HOME ==================== -->
    <div id="view-home" class="app-view flex flex-col w-full relative">

      <!-- Desktop Interactive Flow & Mode Bar -->
      <div class="hidden md:flex w-full max-w-4xl mx-auto mb-6 px-4 py-3 bg-surface-container rounded-2xl flex-wrap items-center justify-between gap-3 shadow-sm">
        <div class="flex items-center gap-2">
          <span aria-hidden="true" class="material-symbols-outlined text-primary text-[20px]">tune</span>
          <span class="font-label-md text-[15px] text-on-surface font-semibold tracking-wide">Interactive Voice &amp; Context Flow:</span>
        </div>
        <div class="flex items-center gap-2 flex-wrap">
          <div class="relative inline-flex items-center bg-surface rounded-full px-3 py-1.5 shadow-sm">
            <span class="text-on-surface-variant text-[13px] font-medium mr-2 font-label-md">State:</span>
            <select id="stateSelectorDesk" aria-label="Voice state" class="bg-transparent font-label-md text-[14px] text-primary font-semibold focus:outline-none cursor-pointer pr-5">
              <option value="idle">1. IDLE (Tap to Speak)</option>
              <option value="listening">2. LISTENING (Audio Waveform)</option>
              <option value="processing">3. PROCESSING (Interpreting)</option>
              <option value="speaking">4. SPEAKING (Voicing response)</option>
              <option value="success">5. SUCCESS (Task Completed)</option>
              <option value="error">6. ERROR (Gentle Guidance)</option>
            </select>
            <span class="material-symbols-outlined absolute right-2 pointer-events-none text-primary text-[18px]">expand_more</span>
          </div>
          <button id="aiModeBtnDesk" onclick="toggleAiMode()" type="button" class="inline-flex items-center gap-1.5 bg-surface hover:bg-surface-container-low text-on-surface rounded-full px-3.5 py-1.5 shadow-sm font-label-md text-[14px] font-semibold transition-colors cursor-pointer">
            <span class="material-symbols-outlined text-[18px] text-primary">auto_awesome</span>
            <span class="ai-mode-label">AI Mode: Off</span>
          </button>
          <button onclick="triggerPdfPicker()" type="button" class="inline-flex items-center gap-1.5 bg-surface hover:bg-surface-container-low text-on-surface rounded-full px-3.5 py-1.5 shadow-sm font-label-md text-[14px] font-semibold transition-colors cursor-pointer">
            <span class="material-symbols-outlined text-[18px] text-secondary">description</span>
            <span>Read PDF</span>
          </button>
        </div>
      </div>

      <!-- Mobile Compact Status & Mode Pill Bar -->
      <div class="flex md:hidden w-full items-center justify-between bg-surface-container rounded-full px-3 py-1.5 mb-5 shadow-sm">
        <div class="flex items-center gap-2 pl-1">
          <span id="state-dot-mob" class="inline-block w-2.5 h-2.5 rounded-full bg-primary"></span>
          <span id="current-state-label-mob" class="font-label-md text-[14px] text-on-surface font-semibold">Mode: Idle</span>
        </div>
        <div class="flex items-center gap-1.5">
          <button id="aiModeBtnMob" onclick="toggleAiMode()" type="button" class="flex items-center gap-1 bg-surface-container-lowest px-3 py-1 rounded-full shadow-sm text-primary font-label-md text-[13px] font-semibold">
            <span class="material-symbols-outlined text-[16px]">auto_awesome</span>
            <span class="ai-mode-label-short">AI</span>
          </button>
          <button onclick="triggerPdfPicker()" type="button" class="flex items-center gap-1 bg-surface-container-lowest px-2.5 py-1 rounded-full shadow-sm text-secondary font-label-md text-[13px] font-semibold">
            <span class="material-symbols-outlined text-[16px]">description</span>
            <span>PDF</span>
          </button>
        </div>
      </div>

      <!-- Main Focal Stage (780px max width) -->
      <div class="w-full max-w-[780px] mx-auto flex flex-col items-center">

        <!-- 1. Welcome Headline -->
        <section class="text-center pt-1 md:pt-2 pb-4 md:pb-6 px-2">
          <h1 id="hero-title" class="font-headline-lg-mobile md:font-display-lg text-[26px] md:text-[48px] leading-[34px] md:leading-[58px] text-on-surface md:text-primary tracking-tight font-bold mb-2">
            Hello! How can I help you?
          </h1>
          <p id="hero-subtitle" class="font-body-lg md:font-body-xl text-[19px] md:text-[22px] text-on-surface-variant max-w-[300px] md:max-w-none mx-auto">
            Just speak naturally. I've got it.
          </p>
        </section>

        <!-- 2. Central Microphone & Concentric Rings -->
        <section aria-label="Voice Activation Interface" class="relative w-full py-4 md:py-8 flex flex-col items-center justify-center">
          <div class="relative flex items-center justify-center w-52 h-52 md:w-[300px] md:h-[300px]">
            <!-- Outer Concentric Ring -->
            <div id="ring-outer" class="absolute w-48 h-48 md:w-[280px] md:h-[280px] rounded-full bg-secondary-fixed/40 transition-all duration-700 pointer-events-none"></div>
            <!-- Mid Ring (Desktop) -->
            <div id="ring-mid" class="hidden md:block absolute w-[220px] h-[220px] rounded-full bg-surface-container-high opacity-70 transition-all duration-500 pointer-events-none"></div>
            <!-- Inner Ring -->
            <div id="ring-inner" class="absolute w-36 h-36 md:w-[160px] md:h-[160px] rounded-full bg-secondary-fixed-dim/50 md:bg-secondary-container opacity-90 transition-all duration-300 pointer-events-none"></div>

            <!-- Desktop Overlay Visualizer Bars -->
            <div id="wave-bars-desk" class="hidden absolute z-20 items-center justify-center gap-1.5 h-14 pointer-events-none wave-anim">
              <span class="w-1.5 h-6 bg-primary-fixed-dim rounded-full"></span>
              <span class="w-1.5 h-11 bg-primary rounded-full"></span>
              <span class="w-1.5 h-14 bg-tertiary-fixed rounded-full"></span>
              <span class="w-1.5 h-9 bg-primary rounded-full"></span>
              <span class="w-1.5 h-5 bg-primary-fixed-dim rounded-full"></span>
            </div>

            <!-- Tactile Core Mic Button (112px mobile / 120px desktop) -->
            <button id="micBtn" onclick="toggleMic()" aria-label="Tap to speak" type="button" class="relative z-30 w-28 h-28 md:w-[120px] md:h-[120px] rounded-full bg-gradient-to-b from-[#145C4B] to-[#168A72] md:bg-gradient-to-br md:from-primary md:to-primary-container text-on-primary flex items-center justify-center shadow-xl hover:scale-105 active:scale-95 transition-all duration-200 cursor-pointer focus:outline-none focus:ring-4 focus:ring-secondary-fixed">
              <span id="micIcon" aria-hidden="true" class="material-symbols-outlined text-[52px] md:text-[48px] select-none" style="font-variation-settings: 'FILL' 1;">mic</span>
            </button>
          </div>

          <!-- Mobile Waveform Visualizer (below mic ring) -->
          <div id="wave-bars-mob" class="h-6 flex md:hidden items-center justify-center gap-1.5 mt-2 mb-1 opacity-0 transition-opacity duration-300 wave-anim">
            <span class="w-1.5 h-3 bg-primary rounded-full"></span>
            <span class="w-1.5 h-6 bg-primary-container rounded-full"></span>
            <span class="w-1.5 h-4 bg-tertiary-fixed-dim rounded-full"></span>
            <span class="w-1.5 h-7 bg-primary rounded-full"></span>
            <span class="w-1.5 h-3 bg-primary-container rounded-full"></span>
          </div>

          <!-- Mic Labels -->
          <div class="text-center mt-2 md:mt-3 flex flex-col items-center">
            <span id="micMainLabel" class="font-headline-md-mobile md:font-headline-md text-[22px] md:text-[28px] text-on-surface md:text-primary font-bold tracking-tight">
              Tap to Speak
            </span>
            <span id="micSubLabel" class="font-body-md text-[17px] text-on-surface-variant mt-1">
              Speak in your own words
            </span>
          </div>

          <!-- Universal Stop / Cancel Pill (Active states) -->
          <div id="cancel-pill-container" class="mt-4 hidden">
            <button onclick="cancelVoiceFlow()" type="button" class="min-h-[48px] px-6 py-2 rounded-full bg-surface-container-high hover:bg-surface-container-highest text-on-primary-fixed-variant font-label-lg text-[17px] font-semibold flex items-center gap-2 transition-colors cursor-pointer">
              <span class="material-symbols-outlined text-[20px]">close</span>
              <span id="cancelBtnLabel">Ruko / Cancel</span>
            </button>
          </div>

          <!-- Live Voice State Feedback Card -->
          <div id="activeStateFeedback" class="hidden mt-6 w-full max-w-lg bg-surface-container-lowest p-5 md:p-6 rounded-2xl shadow-md border border-[#E3E9E1] transition-all"></div>
        </section>

        <!-- 3. Suggested Speech Chips ("Try saying") -->
        <section aria-label="Suggested Requests" class="w-full py-4 flex flex-col items-center">
          <div class="flex items-center gap-2 mb-3 md:mb-4 self-start md:self-center px-1">
            <span aria-hidden="true" class="material-symbols-outlined text-primary text-[20px]">lightbulb</span>
            <span id="trySayingTitle" class="font-label-md text-[15px] text-on-surface-variant font-semibold uppercase tracking-wider">Try saying</span>
          </div>
          <div class="flex flex-col md:flex-row md:flex-wrap justify-center gap-2.5 md:gap-3 w-full md:px-2">
            <button onclick="runPromptChip('Play Hanuman Chalisa')" type="button" class="group w-full md:w-auto min-h-[56px] px-4 md:px-6 py-3 rounded-full bg-surface-container-lowest hover:bg-surface-container text-on-surface shadow-sm hover:shadow-md border border-[#E3E9E1]/60 transition-all flex items-center justify-between md:justify-start gap-3 cursor-pointer">
              <span class="flex items-center gap-3">
                <span class="w-9 h-9 md:w-8 md:h-8 rounded-full bg-secondary-fixed/50 md:bg-surface-container-high flex items-center justify-center text-primary group-hover:scale-110 transition-transform">
                  <span class="material-symbols-outlined text-[20px]">music_note</span>
                </span>
                <span id="chip1Label" class="font-label-lg text-[18px] font-semibold text-left">“Play Hanuman Chalisa”</span>
              </span>
              <span class="material-symbols-outlined text-on-surface-variant text-[20px] md:hidden">mic</span>
            </button>

            <button onclick="runPromptChip('Call my son')" type="button" class="group w-full md:w-auto min-h-[56px] px-4 md:px-6 py-3 rounded-full bg-surface-container-lowest hover:bg-surface-container text-on-surface shadow-sm hover:shadow-md border border-[#E3E9E1]/60 transition-all flex items-center justify-between md:justify-start gap-3 cursor-pointer">
              <span class="flex items-center gap-3">
                <span class="w-9 h-9 md:w-8 md:h-8 rounded-full bg-secondary-fixed/50 md:bg-surface-container-high flex items-center justify-center text-primary group-hover:scale-110 transition-transform">
                  <span class="material-symbols-outlined text-[20px]">call</span>
                </span>
                <span id="chip2Label" class="font-label-lg text-[18px] font-semibold text-left">“Call my son”</span>
              </span>
              <span class="material-symbols-outlined text-on-surface-variant text-[20px] md:hidden">mic</span>
            </button>

            <button onclick="runPromptChip('Show directions to nearest hospital')" type="button" class="group w-full md:w-auto min-h-[56px] px-4 md:px-6 py-3 rounded-full bg-surface-container-lowest hover:bg-surface-container text-on-surface shadow-sm hover:shadow-md border border-[#E3E9E1]/60 transition-all flex items-center justify-between md:justify-start gap-3 cursor-pointer">
              <span class="flex items-center gap-3">
                <span class="w-9 h-9 md:w-8 md:h-8 rounded-full bg-secondary-fixed/50 md:bg-surface-container-high flex items-center justify-center text-primary group-hover:scale-110 transition-transform">
                  <span class="material-symbols-outlined text-[20px]">location_on</span>
                </span>
                <span id="chip3Label" class="font-label-lg text-[18px] font-semibold text-left">“Show directions”</span>
              </span>
              <span class="material-symbols-outlined text-on-surface-variant text-[20px] md:hidden">mic</span>
            </button>
          </div>
        </section>

        <!-- 4. Active Context Result Stage -->
        <section id="actionResultContainer" aria-label="Action Result Display" class="w-full mt-6 mb-6 md:mb-12">
          <div class="hidden md:flex items-center justify-between px-2 mb-3">
            <div class="flex items-center gap-2">
              <span class="material-symbols-outlined text-secondary text-[22px]">task_alt</span>
              <h2 class="font-headline-md text-[28px] text-on-surface font-bold tracking-tight">Active Result</h2>
            </div>
            <span class="font-label-md text-[15px] bg-secondary-fixed text-on-secondary-fixed px-3 py-1 rounded-full font-semibold">Live Context Card</span>
          </div>

          <!-- Dynamic Action Card Panel -->
          <div id="dynamicResultCard" class="w-full bg-surface-container-lowest rounded-2xl md:rounded-3xl p-5 md:p-8 shadow-md border border-[#E3E9E1]">
            <!-- Default YouTube Preview Card (replaced dynamically on real commands) -->
            <div class="flex flex-col gap-5 md:gap-6">
              <div class="flex flex-wrap items-center justify-between gap-3">
                <div class="flex items-center gap-3">
                  <span class="w-11 h-11 md:w-12 md:h-12 rounded-2xl bg-error-container text-error flex items-center justify-center">
                    <span class="material-symbols-outlined text-[26px] md:text-[28px]">play_circle</span>
                  </span>
                  <div>
                    <span class="font-label-md text-[14px] md:text-[15px] text-on-surface-variant font-medium">Example Action • YouTube</span>
                    <div class="flex items-center gap-2 mt-0.5">
                      <h3 class="font-headline-md-mobile md:font-headline-md text-[22px] md:text-[28px] text-primary font-bold">Shri Hanuman Chalisa</h3>
                      <span class="material-symbols-outlined text-primary text-[20px]" title="Verified">verified</span>
                    </div>
                  </div>
                </div>
                <span class="font-label-md text-[14px] bg-surface-container px-3 py-1.5 rounded-full text-secondary font-semibold">Tap mic or chip above</span>
              </div>
              <div class="relative w-full h-44 md:h-48 bg-gradient-to-br from-[#145C4B] via-[#05846c] to-[#48642d] rounded-2xl overflow-hidden flex items-center justify-center">
                <div class="absolute inset-0 bg-gradient-to-t from-inverse-surface/75 via-transparent to-transparent"></div>
                <button onclick="runPromptChip('Play Hanuman Chalisa')" aria-label="Try Hanuman Chalisa command" type="button" class="relative z-10 w-16 h-16 rounded-full bg-on-primary text-primary flex items-center justify-center shadow-lg hover:scale-110 transition-transform cursor-pointer">
                  <span class="material-symbols-outlined text-[36px]" style="font-variation-settings: 'FILL' 1;">play_arrow</span>
                </button>
                <div class="absolute bottom-4 left-4 right-4 text-on-primary flex justify-between items-end">
                  <div>
                    <p class="font-headline-md-mobile md:font-headline-md font-bold">Shri Hanuman Chalisa</p>
                    <p class="font-label-md text-[14px] opacity-90">Voice shortcut ready</p>
                  </div>
                  <span class="font-label-md text-[14px] bg-inverse-surface/60 px-2.5 py-1 rounded">YouTube</span>
                </div>
              </div>
              <div class="flex flex-col sm:flex-row gap-3 pt-1">
                <a href="https://www.youtube.com/results?search_query=Hanuman+Chalisa" target="_blank" rel="noopener noreferrer" class="min-h-[56px] flex-1 bg-primary hover:bg-primary-container text-on-primary rounded-full md:rounded-2xl font-label-lg text-[18px] font-bold flex items-center justify-center gap-2 shadow-sm transition-colors">
                  <span class="material-symbols-outlined text-[24px]">open_in_new</span>
                  <span>Open YouTube</span>
                </a>
                <button onclick="resetVoiceFlow()" type="button" class="min-h-[52px] md:min-h-[56px] px-6 bg-surface-container hover:bg-surface-container-high text-on-surface rounded-full md:rounded-2xl font-label-lg text-[18px] font-semibold transition-colors cursor-pointer">
                  Done
                </button>
              </div>
            </div>
          </div>
        </section>

        <!-- Mobile Reassurance Footer Pill -->
        <div class="flex md:hidden items-center justify-center gap-2 text-on-surface-variant py-2">
          <span class="material-symbols-outlined text-[18px] text-primary">security</span>
          <span class="font-label-md text-[15px]">Always private, simple &amp; hands-free</span>
        </div>
      </div>
    </div>

    <!-- ==================== VIEW 2: SETTINGS ==================== -->
    <div id="view-settings" class="app-view hidden flex-col w-full">
      <div class="w-full max-w-3xl mx-auto flex flex-col gap-8 md:gap-10 pb-8">
        <!-- Page Header -->
        <div class="flex flex-col gap-2 pt-1 md:pt-2">
          <div class="flex items-center gap-2.5">
            <span class="inline-flex items-center justify-center w-9 h-9 md:w-10 md:h-10 rounded-full bg-secondary-container text-secondary">
              <span aria-hidden="true" class="material-symbols-outlined text-[22px] md:text-[24px]">tune</span>
            </span>
            <span class="font-label-md md:font-label-lg tracking-wider uppercase text-secondary font-semibold">Preferences</span>
          </div>
          <h1 class="font-headline-lg-mobile md:font-headline-lg text-[26px] md:text-[36px] text-on-surface font-semibold tracking-tight">Settings</h1>
          <p class="font-body-md md:font-body-xl text-[17px] md:text-[22px] text-on-surface-variant leading-relaxed">
            Customize how Vaani sounds and responds to you. Changes save automatically.
          </p>
        </div>

        <!-- SECTION 1: VOICE SETTINGS -->
        <section class="bg-surface-container-lowest rounded-2xl shadow-sm border border-[#E3E9E1] p-5 sm:p-8 flex flex-col gap-6 md:gap-8">
          <div class="flex items-start gap-4">
            <div class="w-11 h-11 md:w-12 md:h-12 rounded-full bg-surface-container flex items-center justify-center shrink-0 text-primary">
              <span aria-hidden="true" class="material-symbols-outlined text-[26px] md:text-[28px]">record_voice_over</span>
            </div>
            <div class="flex flex-col">
              <h2 class="font-headline-md-mobile md:font-headline-md text-[22px] md:text-[28px] text-primary font-semibold">1. Voice Settings</h2>
              <p class="font-body-md text-[17px] text-on-surface-variant">Pick the companion voice that feels clearest and easiest to hear.</p>
            </div>
          </div>

          <!-- Voice Persona Cards -->
          <div role="radiogroup" aria-label="Select voice assistant" class="flex flex-col gap-3.5">
            <label class="voice-opt-card relative flex flex-col sm:flex-row sm:items-center justify-between p-4 md:p-5 rounded-xl cursor-pointer bg-surface-container-low transition-all" data-voice="aditi">
              <input type="radio" name="voice_choice" value="aditi" checked class="sr-only"/>
              <div class="flex items-center gap-4 min-w-0">
                <span class="voice-check w-7 h-7 rounded-full bg-primary flex items-center justify-center text-on-primary shrink-0">
                  <span class="material-symbols-outlined text-[18px]" style="font-variation-settings: 'FILL' 1;">check</span>
                </span>
                <div class="flex flex-col min-w-0">
                  <span class="font-label-lg text-[18px] text-on-surface font-semibold">Aditi <span class="ml-1.5 px-2 py-0.5 rounded bg-secondary-container text-on-secondary-container text-[12px] font-bold uppercase">Default</span></span>
                  <span class="font-body-md text-[16px] text-on-surface-variant">Warm, reassuring &amp; natural cadence</span>
                </div>
              </div>
              <button type="button" onclick="playVoicePreview(event, 'aditi', this)" class="mt-3 sm:mt-0 inline-flex items-center justify-center gap-2 min-h-[48px] px-5 py-2 rounded-full bg-surface text-primary font-label-md text-[15px] font-semibold hover:bg-surface-container transition-colors shadow-sm self-start sm:self-auto cursor-pointer">
                <span class="material-symbols-outlined text-[20px] play-icon">volume_up</span>
                <span class="btn-text">Listen Sample</span>
              </button>
            </label>

            <label class="voice-opt-card relative flex flex-col sm:flex-row sm:items-center justify-between p-4 md:p-5 rounded-xl cursor-pointer bg-surface hover:bg-surface-container-low transition-all" data-voice="aarav">
              <input type="radio" name="voice_choice" value="aarav" class="sr-only"/>
              <div class="flex items-center gap-4 min-w-0">
                <span class="voice-check w-7 h-7 rounded-full bg-surface-container-high flex items-center justify-center text-on-surface-variant shrink-0">
                  <span class="material-symbols-outlined text-[18px] opacity-0" style="font-variation-settings: 'FILL' 1;">check</span>
                </span>
                <div class="flex flex-col min-w-0">
                  <span class="font-label-lg text-[18px] text-on-surface font-semibold">Aarav</span>
                  <span class="font-body-md text-[16px] text-on-surface-variant">Clear, grounded &amp; deep tone</span>
                </div>
              </div>
              <button type="button" onclick="playVoicePreview(event, 'aarav', this)" class="mt-3 sm:mt-0 inline-flex items-center justify-center gap-2 min-h-[48px] px-5 py-2 rounded-full bg-surface-container-low text-primary font-label-md text-[15px] font-semibold hover:bg-surface-container transition-colors shadow-sm self-start sm:self-auto cursor-pointer">
                <span class="material-symbols-outlined text-[20px] play-icon">volume_up</span>
                <span class="btn-text">Listen Sample</span>
              </button>
            </label>

            <label class="voice-opt-card relative flex flex-col sm:flex-row sm:items-center justify-between p-4 md:p-5 rounded-xl cursor-pointer bg-surface hover:bg-surface-container-low transition-all" data-voice="kavita">
              <input type="radio" name="voice_choice" value="kavita" class="sr-only"/>
              <div class="flex items-center gap-4 min-w-0">
                <span class="voice-check w-7 h-7 rounded-full bg-surface-container-high flex items-center justify-center text-on-surface-variant shrink-0">
                  <span class="material-symbols-outlined text-[18px] opacity-0" style="font-variation-settings: 'FILL' 1;">check</span>
                </span>
                <div class="flex flex-col min-w-0">
                  <span class="font-label-lg text-[18px] text-on-surface font-semibold">Kavita <span class="ml-1.5 px-2 py-0.5 rounded bg-tertiary-fixed text-on-tertiary-fixed-variant text-[12px] font-semibold">Relaxed</span></span>
                  <span class="font-body-md text-[16px] text-on-surface-variant">Gentle, deliberate &amp; slower speech</span>
                </div>
              </div>
              <button type="button" onclick="playVoicePreview(event, 'kavita', this)" class="mt-3 sm:mt-0 inline-flex items-center justify-center gap-2 min-h-[48px] px-5 py-2 rounded-full bg-surface-container-low text-primary font-label-md text-[15px] font-semibold hover:bg-surface-container transition-colors shadow-sm self-start sm:self-auto cursor-pointer">
                <span class="material-symbols-outlined text-[20px] play-icon">volume_up</span>
                <span class="btn-text">Listen Sample</span>
              </button>
            </label>
          </div>

          <!-- Speech Pace (Slider on Desktop + 3 Large Buttons on Mobile) -->
          <div class="flex flex-col gap-3 pt-2">
            <div class="flex items-center justify-between">
              <span class="font-label-lg text-[18px] text-on-surface font-semibold flex items-center gap-2">
                <span aria-hidden="true" class="material-symbols-outlined text-primary text-[22px]">speed</span>
                Speech Pace
              </span>
              <span id="speed-indicator" class="font-label-md text-[15px] text-primary font-semibold bg-surface-container px-3.5 py-1 rounded-full">1.0x Normal</span>
            </div>
            <!-- Desktop Slider -->
            <div class="hidden md:block relative w-full px-3 py-3 bg-surface-container-low rounded-xl">
              <input id="speed-slider" type="range" min="0" max="2" step="1" value="1" aria-label="Speech pace slider" class="w-full h-4 bg-surface-container-highest rounded-lg appearance-none cursor-pointer accent-primary focus:outline-none"/>
              <div class="flex justify-between items-center mt-3 px-1 text-on-surface-variant font-label-md text-[15px] select-none">
                <span class="cursor-pointer hover:text-primary" onclick="setSpeedIndex(0)">0.75x Gentle</span>
                <span class="cursor-pointer hover:text-primary font-semibold" onclick="setSpeedIndex(1)">1.0x Normal</span>
                <span class="cursor-pointer hover:text-primary" onclick="setSpeedIndex(2)">1.25x Brisk</span>
              </div>
            </div>
            <!-- Mobile 3-Segment Large Buttons -->
            <div class="grid md:hidden grid-cols-3 gap-2 pt-1">
              <button type="button" id="speed-btn-0" onclick="setSpeedIndex(0)" class="speed-mob-btn min-h-[56px] rounded-lg bg-surface-container text-on-surface flex flex-col items-center justify-center transition-colors">
                <span class="font-bold text-[18px]">0.75x</span>
                <span class="text-[12px]">Gentle</span>
              </button>
              <button type="button" id="speed-btn-1" onclick="setSpeedIndex(1)" class="speed-mob-btn min-h-[56px] rounded-lg bg-primary text-on-primary flex flex-col items-center justify-center transition-colors font-bold shadow-sm">
                <span class="font-bold text-[18px]">1.0x</span>
                <span class="text-[12px]">Normal</span>
              </button>
              <button type="button" id="speed-btn-2" onclick="setSpeedIndex(2)" class="speed-mob-btn min-h-[56px] rounded-lg bg-surface-container text-on-surface flex flex-col items-center justify-center transition-colors">
                <span class="font-bold text-[18px]">1.25x</span>
                <span class="text-[12px]">Brisk</span>
              </button>
            </div>
          </div>

          <!-- Chime Audio Cues Toggle -->
          <div class="flex items-center justify-between p-4 md:p-5 bg-surface-container-low rounded-xl gap-4">
            <div class="flex flex-col min-w-0">
              <span class="font-label-lg text-[18px] text-on-surface font-semibold">Chime Audio Cues</span>
              <span class="font-body-md text-[16px] text-on-surface-variant">Play a soft chime when listening begins and completes</span>
            </div>
            <button id="toggle-chime" type="button" role="switch" aria-checked="true" aria-label="Toggle chime audio cues" onclick="togglePrefSwitch('chime', this)" class="relative inline-flex h-9 w-16 shrink-0 cursor-pointer rounded-full bg-primary transition-colors duration-200 focus:outline-none shadow-sm">
              <span class="translate-x-7 pointer-events-none inline-block h-7 w-7 transform rounded-full bg-white shadow-md transition duration-200 mt-1 ml-1"></span>
            </button>
          </div>
        </section>

        <!-- SECTION 2: SPOKEN LANGUAGE -->
        <section class="bg-surface-container-lowest rounded-2xl shadow-sm border border-[#E3E9E1] p-5 sm:p-8 flex flex-col gap-6 md:gap-8">
          <div class="flex items-start gap-4">
            <div class="w-11 h-11 md:w-12 md:h-12 rounded-full bg-surface-container flex items-center justify-center shrink-0 text-primary">
              <span aria-hidden="true" class="material-symbols-outlined text-[26px] md:text-[28px]">translate</span>
            </div>
            <div class="flex flex-col">
              <h2 class="font-headline-md-mobile md:font-headline-md text-[22px] md:text-[28px] text-primary font-semibold">2. Spoken Language</h2>
              <p class="font-body-md text-[17px] text-on-surface-variant">Choose the language in which you feel most comfortable speaking.</p>
            </div>
          </div>

          <div role="radiogroup" aria-label="Primary spoken language" class="grid grid-cols-1 sm:grid-cols-3 gap-3.5">
            <label class="lang-opt-card relative flex flex-col justify-between p-5 min-h-[104px] rounded-xl cursor-pointer bg-surface-container-low transition-all" data-lang="en">
              <input type="radio" name="primary_lang" value="en" checked class="sr-only"/>
              <div class="flex items-center justify-between w-full">
                <span class="font-headline-md-mobile md:font-headline-md text-[22px] text-on-surface font-semibold">English</span>
                <span class="lang-check w-7 h-7 rounded-full bg-primary flex items-center justify-center text-on-primary">
                  <span class="material-symbols-outlined text-[18px]" style="font-variation-settings: 'FILL' 1;">check</span>
                </span>
              </div>
              <span class="font-body-md text-[16px] text-on-surface-variant mt-2">Everyday clear phrasing</span>
            </label>

            <label class="lang-opt-card relative flex flex-col justify-between p-5 min-h-[104px] rounded-xl cursor-pointer bg-surface hover:bg-surface-container-low transition-all" data-lang="hi">
              <input type="radio" name="primary_lang" value="hi" class="sr-only"/>
              <div class="flex items-center justify-between w-full">
                <span class="font-headline-md-mobile md:font-headline-md text-[22px] text-on-surface font-semibold">हिन्दी</span>
                <span class="lang-check w-7 h-7 rounded-full bg-surface-container-high flex items-center justify-center text-on-surface-variant">
                  <span class="material-symbols-outlined text-[18px] opacity-0" style="font-variation-settings: 'FILL' 1;">check</span>
                </span>
              </div>
              <span class="font-body-md text-[16px] text-on-surface-variant mt-2">सरल और स्पष्ट हिंदी</span>
            </label>

            <label class="lang-opt-card relative flex flex-col justify-between p-5 min-h-[104px] rounded-xl cursor-pointer bg-surface hover:bg-surface-container-low transition-all" data-lang="hng">
              <input type="radio" name="primary_lang" value="hng" class="sr-only"/>
              <div class="flex items-center justify-between w-full">
                <span class="font-headline-md-mobile md:font-headline-md text-[22px] text-on-surface font-semibold">Hinglish</span>
                <span class="lang-check w-7 h-7 rounded-full bg-surface-container-high flex items-center justify-center text-on-surface-variant">
                  <span class="material-symbols-outlined text-[18px] opacity-0" style="font-variation-settings: 'FILL' 1;">check</span>
                </span>
              </div>
              <span class="font-body-md text-[16px] text-on-surface-variant mt-2">Natural mixture of both</span>
            </label>
          </div>

          <div class="flex items-center justify-between p-4 md:p-5 bg-surface-container-low rounded-xl gap-4">
            <div class="flex flex-col min-w-0">
              <span class="font-label-lg text-[18px] text-on-surface font-semibold">Understand Language Switching</span>
              <span class="font-body-md text-[16px] text-on-surface-variant">Seamlessly transition when you mix Hindi and English in the same sentence</span>
            </div>
            <button id="toggle-lang-mix" type="button" role="switch" aria-checked="true" aria-label="Toggle auto language detection" onclick="togglePrefSwitch('langMix', this)" class="relative inline-flex h-9 w-16 shrink-0 cursor-pointer rounded-full bg-primary transition-colors duration-200 focus:outline-none shadow-sm">
              <span class="translate-x-7 pointer-events-none inline-block h-7 w-7 transform rounded-full bg-white shadow-md transition duration-200 mt-1 ml-1"></span>
            </button>
          </div>
        </section>

        <!-- SECTION 3: MICROPHONE & PRIVACY -->
        <section class="bg-surface-container-lowest rounded-2xl shadow-sm border border-[#E3E9E1] p-5 sm:p-8 flex flex-col gap-6">
          <div class="flex items-start gap-4">
            <div class="w-11 h-11 md:w-12 md:h-12 rounded-full bg-surface-container flex items-center justify-center shrink-0 text-primary">
              <span aria-hidden="true" class="material-symbols-outlined text-[26px] md:text-[28px]">security</span>
            </div>
            <div class="flex flex-col">
              <h2 class="font-headline-md-mobile md:font-headline-md text-[22px] md:text-[28px] text-primary font-semibold">3. Microphone &amp; Privacy</h2>
              <p class="font-body-md text-[17px] text-on-surface-variant">Your voice stays entirely under your control at all times.</p>
            </div>
          </div>

          <div class="p-5 md:p-6 bg-surface-container-low rounded-xl flex items-start gap-4">
            <div class="w-10 h-10 rounded-full bg-secondary-container text-secondary flex items-center justify-center shrink-0">
              <span aria-hidden="true" class="material-symbols-outlined text-[24px]" style="font-variation-settings: 'FILL' 1;">verified_user</span>
            </div>
            <div class="flex flex-col">
              <div class="flex flex-wrap items-center gap-2">
                <span class="font-label-lg text-[18px] text-on-surface font-semibold">Microphone Access</span>
                <span id="mic-perm-badge" class="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-secondary text-on-primary font-label-md text-[14px] font-semibold">
                  <span class="w-2 h-2 rounded-full bg-primary-fixed"></span>
                  Ready on Tap
                </span>
              </div>
              <p class="font-body-md text-[16px] text-on-surface-variant mt-1.5">
                Vaani only listens when you tap the green microphone button. Never in the background.
              </p>
            </div>
          </div>

          <!-- Test Microphone Tool (Real Web Audio Analyser) -->
          <div class="p-5 md:p-6 bg-surface rounded-xl flex flex-col gap-4">
            <div class="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
              <div>
                <h3 class="font-label-lg text-[18px] text-on-surface font-semibold">Test Your Voice Clarity</h3>
                <p class="font-body-md text-[16px] text-on-surface-variant">Speak normally to check if your microphone registers clearly.</p>
              </div>
              <button id="mic-test-btn" onclick="toggleMicTest()" type="button" class="inline-flex items-center justify-center gap-2 min-h-[56px] px-6 py-3 rounded-full bg-primary text-on-primary font-label-lg text-[17px] font-semibold hover:bg-primary-container transition-colors shadow-sm shrink-0 cursor-pointer">
                <span id="mic-test-icon" aria-hidden="true" class="material-symbols-outlined text-[24px]">mic</span>
                <span id="mic-test-label">Test Microphone</span>
              </button>
            </div>
            <div class="bg-surface-container-lowest p-4 rounded-xl flex flex-col gap-2 border border-[#E3E9E1]">
              <div class="flex items-center justify-between text-on-surface-variant font-label-md text-[14px]">
                <span class="flex items-center gap-2">
                  <span id="mic-status-dot" class="w-2.5 h-2.5 rounded-full bg-outline-variant"></span>
                  <span id="mic-status-text">Sensor idle — Tap ‘Test Microphone’ to check</span>
                </span>
                <span id="mic-level-pct" class="font-medium text-primary">0%</span>
              </div>
              <div id="visualizer-bars" class="flex items-center gap-2 h-8 w-full pt-1">
                <div class="flex-1 h-3 rounded-full bg-surface-container transition-all duration-100 bar"></div>
                <div class="flex-1 h-3 rounded-full bg-surface-container transition-all duration-100 bar"></div>
                <div class="flex-1 h-3 rounded-full bg-surface-container transition-all duration-100 bar"></div>
                <div class="flex-1 h-3 rounded-full bg-surface-container transition-all duration-100 bar"></div>
                <div class="flex-1 h-3 rounded-full bg-surface-container transition-all duration-100 bar"></div>
                <div class="flex-1 h-3 rounded-full bg-surface-container transition-all duration-100 bar"></div>
                <div class="flex-1 h-3 rounded-full bg-surface-container transition-all duration-100 bar"></div>
                <div class="flex-1 h-3 rounded-full bg-surface-container transition-all duration-100 bar"></div>
              </div>
            </div>
          </div>
        </section>

        <!-- SECTION 4: COMFORT & DISPLAY -->
        <section class="bg-surface-container-lowest rounded-2xl shadow-sm border border-[#E3E9E1] p-5 sm:p-8 flex flex-col gap-6">
          <div class="flex items-start gap-4">
            <div class="w-11 h-11 md:w-12 md:h-12 rounded-full bg-surface-container flex items-center justify-center shrink-0 text-primary">
              <span aria-hidden="true" class="material-symbols-outlined text-[26px] md:text-[28px]">accessibility_new</span>
            </div>
            <div class="flex flex-col">
              <h2 class="font-headline-md-mobile md:font-headline-md text-[22px] md:text-[28px] text-primary font-semibold">4. Comfort &amp; Display</h2>
              <p class="font-body-md text-[17px] text-on-surface-variant">Adjust visual weight and text readability to suit your eyes.</p>
            </div>
          </div>

          <div class="flex flex-col gap-3.5">
            <div class="flex items-center justify-between p-4 md:p-5 bg-surface-container-low rounded-xl gap-4">
              <div class="flex flex-col min-w-0">
                <span class="font-label-lg text-[18px] text-on-surface font-semibold flex flex-wrap items-center gap-2">
                  High Contrast Vision
                  <span class="inline-flex px-2 py-0.5 rounded text-[12px] bg-secondary-container text-secondary font-medium">WCAG AAA</span>
                </span>
                <span class="font-body-md text-[16px] text-on-surface-variant">Sharpens borders and intensifies text boldness for maximum legibility</span>
              </div>
              <button id="toggle-contrast" type="button" role="switch" aria-checked="false" aria-label="Toggle high contrast vision" onclick="togglePrefSwitch('highContrast', this)" class="relative inline-flex h-9 w-16 shrink-0 cursor-pointer rounded-full bg-surface-dim transition-colors duration-200 focus:outline-none">
                <span class="translate-x-1 pointer-events-none inline-block h-7 w-7 transform rounded-full bg-white shadow-md transition duration-200 mt-1"></span>
              </button>
            </div>

            <div class="flex items-center justify-between p-4 md:p-5 bg-surface-container-low rounded-xl gap-4">
              <div class="flex flex-col min-w-0">
                <span class="font-label-lg text-[18px] text-on-surface font-semibold">Extra Large Text</span>
                <span class="font-body-md text-[16px] text-on-surface-variant">Scales up dialogue questions and responses by an additional 20%</span>
              </div>
              <button id="toggle-large-text" type="button" role="switch" aria-checked="false" aria-label="Toggle extra large text size" onclick="togglePrefSwitch('largeText', this)" class="relative inline-flex h-9 w-16 shrink-0 cursor-pointer rounded-full bg-surface-dim transition-colors duration-200 focus:outline-none">
                <span class="translate-x-1 pointer-events-none inline-block h-7 w-7 transform rounded-full bg-white shadow-md transition duration-200 mt-1"></span>
              </button>
            </div>
          </div>

          <div class="p-5 md:p-6 bg-surface rounded-xl flex flex-col gap-2">
            <div class="flex flex-wrap items-center justify-between gap-2">
              <div class="flex items-center gap-3">
                <span class="font-label-lg text-[18px] text-primary font-bold">Vaani</span>
                <span class="font-label-md text-[14px] px-2.5 py-0.5 rounded-full bg-surface-container text-on-surface-variant font-medium">Version 2.4.0 (Voice-First Engine)</span>
              </div>
              <span class="font-label-md text-[15px] text-secondary font-semibold">Bolo. Ho Gaya.</span>
            </div>
            <p class="font-body-md text-[16px] text-on-surface-variant leading-relaxed">
              Designed to bring barrier-free, warm, and natural voice assistance to every home. No passwords to remember. No complicated menus.
            </p>
          </div>

          <div class="flex flex-wrap items-center justify-between gap-3 pt-2">
            <button type="button" onclick="resetAllSettings()" class="inline-flex items-center gap-2 px-4 py-3 rounded-full text-outline hover:text-error hover:bg-error-container/20 font-label-lg text-[17px] transition-colors focus:outline-none cursor-pointer">
              <span aria-hidden="true" class="material-symbols-outlined text-[20px]">restart_alt</span>
              <span>Reset all settings to default</span>
            </button>
            <div id="save-toast" class="hidden font-label-md text-[14px] text-secondary font-medium items-center gap-2 bg-secondary-container px-4 py-2 rounded-full">
              <span class="material-symbols-outlined text-[18px]">check_circle</span>
              <span>Changes saved instantly</span>
            </div>
          </div>
        </section>
      </div>
    </div>

    <!-- ==================== VIEW 3: HELP & SUPPORT ==================== -->
    <div id="view-help" class="app-view hidden flex-col w-full">
      <div class="relative w-full max-w-4xl mx-auto flex flex-col items-center pb-8">
        <div class="hidden md:block absolute -top-12 left-1/2 -translate-x-1/2 w-96 h-64 bg-primary-fixed-dim/20 rounded-full blur-3xl pointer-events-none -z-10"></div>

        <!-- Header -->
        <div class="text-left md:text-center w-full max-w-2xl mb-8 md:mb-14">
          <div class="inline-flex items-center gap-2 px-3.5 py-1.5 rounded-full bg-secondary-container md:bg-surface-container text-on-secondary-container md:text-primary mb-4 md:mb-6 shadow-sm">
            <span aria-hidden="true" class="material-symbols-outlined text-[18px] md:text-[20px]" style="font-variation-settings: 'FILL' 1;">volunteer_activism</span>
            <span class="font-label-md text-[14px] md:text-[15px] font-semibold tracking-wide uppercase">Dedicated Elder Assistance</span>
          </div>
          <h1 class="font-headline-lg-mobile md:font-display-lg text-[26px] md:text-[48px] text-on-surface tracking-tight font-bold mb-3 md:mb-4">How can we help?</h1>
          <p class="font-body-lg md:font-body-xl text-[19px] md:text-[22px] text-on-surface-variant font-normal leading-relaxed">
            Using Vaani is simple. You speak naturally, and we handle everything else with zero complications.
          </p>
        </div>

        <!-- Mobile Reassurance Card -->
        <div class="w-full md:hidden rounded-2xl overflow-hidden shadow-sm bg-gradient-to-br from-[#DCEFE7] via-[#e9f7ef] to-[#cbeda8]/60 mb-8 p-5 border border-[#E3E9E1]">
          <div class="flex items-center gap-3">
            <span class="inline-flex items-center justify-center w-10 h-10 rounded-full bg-primary text-on-primary shrink-0">
              <span class="material-symbols-outlined text-[22px]">hearing</span>
            </span>
            <span class="font-label-lg text-[18px] text-on-surface font-semibold">Always listening, patient &amp; respectful</span>
          </div>
        </div>

        <!-- 3 Simple Steps (3-col Desktop, Stacked Mobile) -->
        <section aria-labelledby="simple-steps-heading" class="w-full mb-10 md:mb-16">
          <div class="flex md:hidden items-center justify-between mb-4">
            <h2 class="font-headline-md-mobile text-[22px] text-on-surface font-semibold">3 Easy Steps</h2>
            <span class="font-label-md text-[14px] text-primary font-semibold">Simple as 1-2-3</span>
          </div>
          <h2 id="simple-steps-heading" class="sr-only">Three Simple Steps to Use Vaani</h2>
          <div class="grid grid-cols-1 md:grid-cols-3 gap-4 md:gap-6">
            <div class="bg-surface-container-lowest rounded-2xl md:rounded-xl p-6 md:p-8 shadow-sm border border-[#E3E9E1] flex flex-col justify-between">
              <div>
                <div class="flex items-center justify-between mb-5 md:mb-8">
                  <span class="inline-flex items-center justify-center w-10 h-10 rounded-full bg-primary md:bg-surface-container-high font-label-lg text-[18px] text-on-primary md:text-primary font-bold">01</span>
                  <div class="w-14 h-14 md:w-16 md:h-16 rounded-full bg-secondary-container flex items-center justify-center text-primary">
                    <span class="material-symbols-outlined text-[30px] md:text-[34px]" style="font-variation-settings: 'FILL' 1;">mic</span>
                  </div>
                </div>
                <h3 class="font-headline-md-mobile md:font-headline-md text-[22px] md:text-[26px] text-on-surface font-semibold mb-2 md:mb-3">Tap the microphone</h3>
                <p class="font-body-md text-[17px] text-on-surface-variant leading-relaxed">Click the big round green button in the center of your screen. No need to hold it down.</p>
              </div>
              <div class="mt-6 pt-3 flex items-center gap-2 text-primary font-label-md text-[15px] font-medium">
                <span class="material-symbols-outlined text-[18px]">touch_app</span>
                <span>Single gentle tap</span>
              </div>
            </div>

            <div class="bg-surface-container-lowest rounded-2xl md:rounded-xl p-6 md:p-8 shadow-sm border border-[#E3E9E1] flex flex-col justify-between">
              <div>
                <div class="flex items-center justify-between mb-5 md:mb-8">
                  <span class="inline-flex items-center justify-center w-10 h-10 rounded-full bg-primary-container md:bg-surface-container-high font-label-lg text-[18px] text-on-primary md:text-primary font-bold">02</span>
                  <div class="w-14 h-14 md:w-16 md:h-16 rounded-full bg-secondary-container flex items-center justify-center text-primary">
                    <span class="material-symbols-outlined text-[30px] md:text-[34px]">graphic_eq</span>
                  </div>
                </div>
                <h3 class="font-headline-md-mobile md:font-headline-md text-[22px] md:text-[26px] text-on-surface font-semibold mb-2 md:mb-3">Say what you need</h3>
                <p class="font-body-md text-[17px] text-on-surface-variant leading-relaxed">Speak comfortably in your natural everyday words without rush. Hindi, English, or Hinglish.</p>
              </div>
              <div class="mt-6 pt-3 flex items-center gap-2 text-primary font-label-md text-[15px] font-medium">
                <span class="material-symbols-outlined text-[18px]">record_voice_over</span>
                <span>Take your time</span>
              </div>
            </div>

            <div class="bg-surface-container-lowest rounded-2xl md:rounded-xl p-6 md:p-8 shadow-sm border border-[#E3E9E1] flex flex-col justify-between">
              <div>
                <div class="flex items-center justify-between mb-5 md:mb-8">
                  <span class="inline-flex items-center justify-center w-10 h-10 rounded-full bg-tertiary md:bg-surface-container-high font-label-lg text-[18px] text-on-tertiary md:text-primary font-bold">03</span>
                  <div class="w-14 h-14 md:w-16 md:h-16 rounded-full bg-secondary-container flex items-center justify-center text-primary">
                    <span class="material-symbols-outlined text-[30px] md:text-[34px]" style="font-variation-settings: 'FILL' 1;">task_alt</span>
                  </div>
                </div>
                <h3 class="font-headline-md-mobile md:font-headline-md text-[22px] md:text-[26px] text-on-surface font-semibold mb-2 md:mb-3">Vaani gets it done</h3>
                <p class="font-body-md text-[17px] text-on-surface-variant leading-relaxed">Sit back while Vaani immediately carries out your requested task with clear spoken confirmation.</p>
              </div>
              <div class="mt-6 pt-3 flex items-center gap-2 text-primary font-label-md text-[15px] font-medium">
                <span class="material-symbols-outlined text-[18px]">verified</span>
                <span>Instant calm response</span>
              </div>
            </div>
          </div>
        </section>

        <!-- Practice Examples Banner -->
        <div class="w-full flex flex-col gap-3 p-5 md:p-6 rounded-2xl bg-secondary-fixed text-on-secondary-fixed mb-10 md:mb-14 shadow-sm">
          <div class="flex items-center gap-2">
            <span class="material-symbols-outlined text-secondary text-[24px]">lightbulb</span>
            <h3 class="font-label-lg text-[18px] font-bold">Try saying these examples:</h3>
          </div>
          <div class="flex flex-wrap gap-2.5 pt-1">
            <button type="button" onclick="navigateTo('home');runPromptChip('Check Reliance share price')" class="inline-flex items-center gap-1.5 px-4 py-2 rounded-full bg-surface-container-lowest text-on-surface text-[15px] font-label-md font-medium shadow-sm hover:bg-surface-container cursor-pointer">
              <span class="material-symbols-outlined text-primary text-[18px]">record_voice_over</span>
              <span>“Reliance ka bhav batao”</span>
            </button>
            <button type="button" onclick="navigateTo('home');runPromptChip('Call my son')" class="inline-flex items-center gap-1.5 px-4 py-2 rounded-full bg-surface-container-lowest text-on-surface text-[15px] font-label-md font-medium shadow-sm hover:bg-surface-container cursor-pointer">
              <span class="material-symbols-outlined text-primary text-[18px]">record_voice_over</span>
              <span>“Call my son”</span>
            </button>
            <button type="button" onclick="navigateTo('home');runPromptChip('What is the weather today')" class="inline-flex items-center gap-1.5 px-4 py-2 rounded-full bg-surface-container-lowest text-on-surface text-[15px] font-label-md font-medium shadow-sm hover:bg-surface-container cursor-pointer">
              <span class="material-symbols-outlined text-primary text-[18px]">record_voice_over</span>
              <span>“Mausam kaisa hai?”</span>
            </button>
          </div>
        </div>

        <!-- FAQ Accordion -->
        <section aria-labelledby="faq-heading" class="w-full mb-12">
          <div class="text-left md:text-center mb-6 md:mb-8">
            <h2 id="faq-heading" class="font-headline-md-mobile md:font-headline-lg text-[22px] md:text-[36px] text-on-surface font-semibold mb-2">Common Questions Answered</h2>
            <p class="font-body-md md:font-body-lg text-[17px] md:text-[19px] text-on-surface-variant">Tap any question below to read clear instructions.</p>
          </div>
          <div id="faq-accordion-group" class="flex flex-col gap-3.5 w-full">
            <div class="faq-item bg-surface-container-lowest rounded-2xl md:rounded-xl shadow-sm border border-[#E3E9E1] overflow-hidden">
              <button type="button" aria-expanded="true" class="faq-toggle w-full min-h-[64px] px-5 md:px-8 py-4 md:py-5 flex items-center justify-between text-left focus:outline-none cursor-pointer">
                <span class="font-label-lg md:font-headline-md text-[18px] md:text-[24px] text-on-surface font-medium pr-4">How do I use Vaani?</span>
                <span class="material-symbols-outlined faq-arrow text-primary text-[28px] transition-transform duration-300 rotate-180 select-none">keyboard_arrow_down</span>
              </button>
              <div class="faq-content px-5 md:px-8 pb-5 md:pb-7 pt-1">
                <p class="font-body-md md:font-body-lg text-[17px] md:text-[19px] text-on-surface-variant leading-relaxed bg-surface-container-low md:bg-transparent p-3.5 md:p-0 rounded-xl">
                  Simply open the Home page and tap the central microphone button once. Speak your request naturally — like ‘Call my son’ or ‘Play Hanuman Chalisa’ — and Vaani takes care of the rest.
                </p>
              </div>
            </div>

            <div class="faq-item bg-surface-container-lowest rounded-2xl md:rounded-xl shadow-sm border border-[#E3E9E1] overflow-hidden">
              <button type="button" aria-expanded="false" class="faq-toggle w-full min-h-[64px] px-5 md:px-8 py-4 md:py-5 flex items-center justify-between text-left focus:outline-none cursor-pointer">
                <span class="font-label-lg md:font-headline-md text-[18px] md:text-[24px] text-on-surface font-medium pr-4">Which languages can I speak?</span>
                <span class="material-symbols-outlined faq-arrow text-primary text-[28px] transition-transform duration-300 select-none">keyboard_arrow_down</span>
              </button>
              <div class="faq-content hidden px-5 md:px-8 pb-5 md:pb-7 pt-1">
                <p class="font-body-md md:font-body-lg text-[17px] md:text-[19px] text-on-surface-variant leading-relaxed bg-surface-container-low md:bg-transparent p-3.5 md:p-0 rounded-xl">
                  You can speak in English, Hindi, or conversational Hinglish. Vaani understands natural mixed phrases without needing you to switch settings between sentences.
                </p>
              </div>
            </div>

            <div class="faq-item bg-surface-container-lowest rounded-2xl md:rounded-xl shadow-sm border border-[#E3E9E1] overflow-hidden">
              <button type="button" aria-expanded="false" class="faq-toggle w-full min-h-[64px] px-5 md:px-8 py-4 md:py-5 flex items-center justify-between text-left focus:outline-none cursor-pointer">
                <span class="font-label-lg md:font-headline-md text-[18px] md:text-[24px] text-on-surface font-medium pr-4">Why is my microphone not working?</span>
                <span class="material-symbols-outlined faq-arrow text-primary text-[28px] transition-transform duration-300 select-none">keyboard_arrow_down</span>
              </button>
              <div class="faq-content hidden px-5 md:px-8 pb-5 md:pb-7 pt-1">
                <p class="font-body-md md:font-body-lg text-[17px] md:text-[19px] text-on-surface-variant leading-relaxed bg-surface-container-low md:bg-transparent p-3.5 md:p-0 rounded-xl">
                  Make sure you open Vaani in Google Chrome over HTTPS and allow microphone access when prompted. You can also test your microphone anytime in Settings.
                </p>
              </div>
            </div>

            <div class="faq-item bg-surface-container-lowest rounded-2xl md:rounded-xl shadow-sm border border-[#E3E9E1] overflow-hidden">
              <button type="button" aria-expanded="false" class="faq-toggle w-full min-h-[64px] px-5 md:px-8 py-4 md:py-5 flex items-center justify-between text-left focus:outline-none cursor-pointer">
                <span class="font-label-lg md:font-headline-md text-[18px] md:text-[24px] text-on-surface font-medium pr-4">What happens if Vaani does not understand me?</span>
                <span class="material-symbols-outlined faq-arrow text-primary text-[28px] transition-transform duration-300 select-none">keyboard_arrow_down</span>
              </button>
              <div class="faq-content hidden px-5 md:px-8 pb-5 md:pb-7 pt-1">
                <p class="font-body-md md:font-body-lg text-[17px] md:text-[19px] text-on-surface-variant leading-relaxed bg-surface-container-low md:bg-transparent p-3.5 md:p-0 rounded-xl">
                  If there is background noise or an unclear phrase, Vaani gently asks you to repeat. You can tap ‘Try Again’ or use the one-click Google search fallback.
                </p>
              </div>
            </div>

            <div class="faq-item bg-surface-container-lowest rounded-2xl md:rounded-xl shadow-sm border border-[#E3E9E1] overflow-hidden">
              <button type="button" aria-expanded="false" class="faq-toggle w-full min-h-[64px] px-5 md:px-8 py-4 md:py-5 flex items-center justify-between text-left focus:outline-none cursor-pointer">
                <span class="font-label-lg md:font-headline-md text-[18px] md:text-[24px] text-on-surface font-medium pr-4">Which tasks can Vaani perform?</span>
                <span class="material-symbols-outlined faq-arrow text-primary text-[28px] transition-transform duration-300 select-none">keyboard_arrow_down</span>
              </button>
              <div class="faq-content hidden px-5 md:px-8 pb-5 md:pb-7 pt-1">
                <p class="font-body-md md:font-body-lg text-[17px] md:text-[19px] text-on-surface-variant leading-relaxed bg-surface-container-low md:bg-transparent p-3.5 md:p-0 rounded-xl">
                  Vaani can play YouTube videos, send WhatsApp or Instagram messages, make phone calls, show Google Maps directions, check stock prices, compare shopping prices, order food or cabs, explain PDF documents, and answer questions in AI mode.
                </p>
              </div>
            </div>
          </div>
        </section>

        <!-- Reassurance & Contact Strip -->
        <section aria-label="Personalized Assistance Support" class="w-full bg-surface-container-low rounded-2xl md:rounded-xl p-6 md:p-10 shadow-sm border border-[#E3E9E1] mb-4">
          <div class="flex flex-col md:flex-row items-start md:items-center justify-between gap-6 md:gap-8">
            <div class="flex items-start gap-4 md:gap-5 max-w-lg">
              <div class="w-12 h-12 md:w-14 md:h-14 rounded-full bg-primary flex-shrink-0 flex items-center justify-center text-on-primary shadow-sm">
                <span aria-hidden="true" class="material-symbols-outlined text-[24px] md:text-[28px]">support_agent</span>
              </div>
              <div>
                <h2 class="font-headline-md-mobile md:font-headline-md text-[22px] md:text-[26px] text-on-surface font-bold mb-1">Need personalized help? Talk to our care guides.</h2>
                <p class="font-body-md text-[16px] text-on-surface-variant">Available every day from 8 AM to 8 PM to assist you and your family patiently.</p>
              </div>
            </div>
            <div class="flex flex-col sm:flex-row items-stretch sm:items-center gap-3 w-full md:w-auto">
              <a href="tel:180020082264" class="min-h-[60px] px-6 rounded-full bg-primary hover:bg-primary-container text-on-primary font-label-lg text-[17px] flex items-center justify-center gap-3 shadow-md transition-all">
                <span aria-hidden="true" class="material-symbols-outlined text-[24px]">call</span>
                <span class="flex flex-col items-start leading-tight">
                  <span class="text-[13px] opacity-90 font-normal">Toll-Free Call</span>
                  <span class="font-bold">1800-200-VAANI</span>
                </span>
              </a>
              <a href="https://wa.me/" target="_blank" rel="noopener noreferrer" class="min-h-[60px] px-6 rounded-full bg-surface-container-highest hover:bg-surface-dim text-on-surface font-label-lg text-[17px] flex items-center justify-center gap-2.5 transition-colors">
                <span aria-hidden="true" class="material-symbols-outlined text-secondary text-[24px]">chat</span>
                <span>WhatsApp Care Team</span>
              </a>
            </div>
          </div>
        </section>
      </div>
    </div>

  </div>
</main>

<!-- DESKTOP FOOTER -->
<footer class="hidden md:block w-full bg-surface-container-low shadow-[0_-1px_6px_rgba(0,0,0,0.02)]">
  <div class="max-w-7xl mx-auto px-6 lg:px-12 py-5 flex items-center justify-between gap-4">
    <div class="font-label-md text-[15px] text-on-surface-variant font-medium">Vaani — Voice-First AI for Everyone</div>
    <div class="flex items-center gap-2 font-label-md text-[15px] text-on-surface-variant">
      <span aria-hidden="true" class="material-symbols-outlined text-primary text-[20px]">hearing</span>
      <span>Peaceful Voice Mode Ready</span>
    </div>
  </div>
</footer>

<!-- MOBILE BOTTOM NAVIGATION -->
<nav class="flex md:hidden fixed bottom-0 left-0 right-0 z-50 pb-safe bg-surface/95 backdrop-blur-xl shadow-[0_-2px_16px_rgba(18,30,25,0.06)] border-t border-[#E3E9E1]" aria-label="Mobile Navigation">
  <div class="w-full h-20 px-2 flex items-center justify-around">
    <a href="#home" id="nav-mob-home" onclick="navigateTo('home');return false;" class="nav-mob-link flex-1 flex flex-col items-center justify-center min-h-[64px] min-w-[64px] gap-1 transition-colors text-primary font-semibold">
      <span class="material-symbols-outlined text-[30px]">mic</span>
      <span class="font-label-md text-[14px]">Home</span>
    </a>
    <a href="#settings" id="nav-mob-settings" onclick="navigateTo('settings');return false;" class="nav-mob-link flex-1 flex flex-col items-center justify-center min-h-[64px] min-w-[64px] gap-1 transition-colors text-on-surface-variant">
      <span class="material-symbols-outlined text-[30px]">tune</span>
      <span class="font-label-md text-[14px]">Settings</span>
    </a>
    <a href="#help" id="nav-mob-help" onclick="navigateTo('help');return false;" class="nav-mob-link flex-1 flex flex-col items-center justify-center min-h-[64px] min-w-[64px] gap-1 transition-colors text-on-surface-variant">
      <span class="material-symbols-outlined text-[30px]">support_agent</span>
      <span class="font-label-md text-[14px]">Help &amp; Support</span>
    </a>
  </div>
</nav>

<script>
(function() {
  const $ = id => document.getElementById(id);
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;

  // Persistent user preferences
  const defaultPrefs = {
    lang: "en",
    voice: "aditi",
    speedIdx: 1,
    chime: true,
    langMix: true,
    highContrast: false,
    largeText: false
  };
  let prefs = Object.assign({}, defaultPrefs);
  try {
    const saved = JSON.parse(localStorage.getItem("vaani_prefs") || "{}");
    prefs = Object.assign({}, defaultPrefs, saved);
  } catch (e) {}

  let currentView = "home";
  let voiceState = "idle";
  let mode = new URLSearchParams(location.search).get("mode") === "ask" ? "ask" : "do";
  let hist = [];
  let busy = false;
  let rec = null;
  let lastTranscript = "";
  let activeFetchController = null;
  let deferredPrompt = null;

  const SPEED_STEPS = [
    { rate: 0.75, label: "0.75x Gentle" },
    { rate: 0.92, label: "1.0x Normal" },
    { rate: 1.2, label: "1.25x Brisk" }
  ];

  const COPY = {
    en: {
      srLang: "en-IN",
      heroTitle: "Hello! How can I help you?",
      heroSub: "Just speak naturally. I've got it.",
      aiTitle: "Ask me anything",
      aiSub: "I'll explain in simple words",
      tapToSpeak: "Tap to Speak",
      speakOwn: "Speak in your own words",
      listening: "I'm listening...",
      listeningSub: 'Say anything, like "Play Hanuman Chalisa"',
      processing: "Understanding your request...",
      processingSub: "Just a moment",
      speaking: "Vaani is speaking...",
      speakingSub: "Listen to the response",
      done: "Done!",
      doneSub: "Task finished smoothly",
      errTitle: "Sorry, I didn't understand.",
      errSub: "Please tap below to speak again",
      trySaying: "Try saying",
      chip1: "“Play Hanuman Chalisa”",
      chip2: "“Call my son”",
      chip3: "“Show directions”",
      chromeErr: "Please open Vaani in Google Chrome for voice recognition.",
      netErr: "Connection problem. Please try again."
    },
    hi: {
      srLang: "hi-IN",
      heroTitle: "नमस्ते! बोलिए, क्या करना है?",
      heroSub: "आराम से बोलिए, मैं संभाल लूंगी।",
      aiTitle: "कुछ भी पूछिए",
      aiSub: "मैं आसान शब्दों में समझाऊंगी",
      tapToSpeak: "बोलने के लिए दबाएं",
      speakOwn: "अपने शब्दों में बोलिए",
      listening: "सुन रही हूं…",
      listeningSub: 'कुछ भी बोलिए, जैसे "हनुमान चालीसा बजाओ"',
      processing: "समझ रही हूं…",
      processingSub: "एक पल रुकिए",
      speaking: "वाणी बोल रही है…",
      speakingSub: "जवाब सुनिए",
      done: "हो गया!",
      doneSub: "काम पूरा हुआ",
      errTitle: "आवाज़ समझ नहीं आई।",
      errSub: "कृपया फिर से दबाकर बोलिए",
      trySaying: "बोलकर देखें",
      chip1: "“हनुमान चालीसा बजाओ”",
      chip2: "“बेटे को कॉल करो”",
      chip3: "“रास्ता दिखाओ”",
      chromeErr: "आवाज़ के लिए कृपया Google Chrome में खोलिए।",
      netErr: "इंटरनेट में दिक्कत है। फिर कोशिश कीजिए।"
    },
    hng: {
      srLang: "hi-IN",
      heroTitle: "Hello! Kya madad karun?",
      heroSub: "Aaram se boliye, main samajh jaungi.",
      aiTitle: "Kuch bhi puchiye",
      aiSub: "Main aasaan shabdon mein samjhaungi",
      tapToSpeak: "Tap to Speak",
      speakOwn: "Hindi ya English mein boliye",
      listening: "Sun rahi hoon...",
      listeningSub: 'Jaise "Play Hanuman Chalisa" ya "Beta ko call karo"',
      processing: "Samajh rahi hoon...",
      processingSub: "Bas ek pal",
      speaking: "Vaani bol rahi hai...",
      speakingSub: "Jawab suniye",
      done: "Ho Gaya!",
      doneSub: "Task completed smoothly",
      errTitle: "Awaaz samajh nahi aayi.",
      errSub: "Phir se tap karke boliye",
      trySaying: "Try saying",
      chip1: "“Play Hanuman Chalisa”",
      chip2: "“Call my son”",
      chip3: "“Show directions”",
      chromeErr: "Please open Vaani in Google Chrome for voice.",
      netErr: "Connection problem. Please try again."
    }
  };

  function savePrefs() {
    try { localStorage.setItem("vaani_prefs", JSON.stringify(prefs)); } catch (e) {}
    flashSaveToast();
  }

  let toastTimer = null;
  function flashSaveToast() {
    const t = $("save-toast");
    if (!t) return;
    t.classList.remove("hidden");
    t.classList.add("flex");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { t.classList.add("hidden"); t.classList.remove("flex"); }, 2200);
  }

  // Gentle chime via Web Audio API
  function playChime(freq) {
    if (!prefs.chime) return;
    try {
      const ctx = new (window.AudioContext || window.webkitAudioContext)();
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = "sine";
      osc.frequency.setValueAtTime(freq || 528, ctx.currentTime);
      gain.gain.setValueAtTime(0.08, ctx.currentTime);
      gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.25);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start();
      osc.stop(ctx.currentTime + 0.25);
    } catch (e) {}
  }

  // Navigation between Home / Settings / Help
  window.navigateTo = function(view) {
    currentView = view;
    ["home", "settings", "help"].forEach(v => {
      const el = $("view-" + v);
      if (el) {
        el.classList.toggle("hidden", v !== view);
        el.classList.toggle("flex", v === view);
      }
      const dNav = $("nav-desk-" + v);
      if (dNav) {
        if (v === view) {
          dNav.className = "nav-desk-link min-h-[48px] px-5 py-2.5 rounded-full font-label-lg text-[18px] transition-colors flex items-center justify-center bg-surface-container-high text-on-surface font-semibold";
        } else {
          dNav.className = "nav-desk-link min-h-[48px] px-5 py-2.5 rounded-full font-label-lg text-[18px] text-on-surface-variant hover:bg-surface-container hover:text-on-surface transition-colors flex items-center justify-center";
        }
      }
      const mNav = $("nav-mob-" + v);
      if (mNav) {
        if (v === view) {
          mNav.className = "nav-mob-link flex-1 flex flex-col items-center justify-center min-h-[64px] min-w-[64px] gap-1 transition-colors text-primary font-semibold";
        } else {
          mNav.className = "nav-mob-link flex-1 flex flex-col items-center justify-center min-h-[64px] min-w-[64px] gap-1 transition-colors text-on-surface-variant";
        }
      }
    });
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  function applyLanguageUI() {
    const c = COPY[prefs.lang] || COPY.en;
    if ($("headerLangSelect")) $("headerLangSelect").value = prefs.lang;
    $("hero-title").textContent = mode === "ask" ? c.aiTitle : c.heroTitle;
    $("hero-subtitle").textContent = mode === "ask" ? c.aiSub : c.heroSub;
    $("trySayingTitle").textContent = c.trySaying;
    $("chip1Label").textContent = c.chip1;
    $("chip2Label").textContent = c.chip2;
    $("chip3Label").textContent = c.chip3;
    document.querySelectorAll(".ai-mode-label").forEach(el => {
      el.textContent = mode === "ask" ? "AI Mode: On" : "AI Mode: Off";
    });
    document.querySelectorAll(".ai-mode-label-short").forEach(el => {
      el.textContent = mode === "ask" ? "AI On" : "AI";
    });
    const aiDesk = $("aiModeBtnDesk");
    if (aiDesk) {
      aiDesk.classList.toggle("bg-primary", mode === "ask");
      aiDesk.classList.toggle("text-on-primary", mode === "ask");
      aiDesk.classList.toggle("bg-surface", mode !== "ask");
    }
    const aiMob = $("aiModeBtnMob");
    if (aiMob) {
      aiMob.classList.toggle("bg-primary", mode === "ask");
      aiMob.classList.toggle("text-on-primary", mode === "ask");
      aiMob.classList.toggle("bg-surface-container-lowest", mode !== "ask");
    }
    syncLangCards();
    if (voiceState === "idle") setVoiceState("idle");
  }

  function syncLangCards() {
    document.querySelectorAll(".lang-opt-card").forEach(card => {
      const val = card.getAttribute("data-lang");
      const radio = card.querySelector("input[type=radio]");
      const bubble = card.querySelector(".lang-check");
      const icon = bubble.querySelector(".material-symbols-outlined");
      const active = val === prefs.lang;
      if (radio) radio.checked = active;
      card.classList.toggle("bg-surface-container-low", active);
      card.classList.toggle("bg-surface", !active);
      bubble.classList.toggle("bg-primary", active);
      bubble.classList.toggle("text-on-primary", active);
      bubble.classList.toggle("bg-surface-container-high", !active);
      bubble.classList.toggle("text-on-surface-variant", !active);
      icon.classList.toggle("opacity-0", !active);
    });
  }

  function syncVoiceCards() {
    document.querySelectorAll(".voice-opt-card").forEach(card => {
      const val = card.getAttribute("data-voice");
      const radio = card.querySelector("input[type=radio]");
      const bubble = card.querySelector(".voice-check");
      const icon = bubble.querySelector(".material-symbols-outlined");
      const active = val === prefs.voice;
      if (radio) radio.checked = active;
      card.classList.toggle("bg-surface-container-low", active);
      card.classList.toggle("bg-surface", !active);
      bubble.classList.toggle("bg-primary", active);
      bubble.classList.toggle("text-on-primary", active);
      bubble.classList.toggle("bg-surface-container-high", !active);
      bubble.classList.toggle("text-on-surface-variant", !active);
      icon.classList.toggle("opacity-0", !active);
    });
  }

  function syncSpeedUI() {
    const idx = Number(prefs.speedIdx);
    const step = SPEED_STEPS[idx] || SPEED_STEPS[1];
    if ($("speed-indicator")) $("speed-indicator").textContent = step.label;
    if ($("speed-slider")) $("speed-slider").value = String(idx);
    [0, 1, 2].forEach(i => {
      const btn = $("speed-btn-" + i);
      if (!btn) return;
      const active = i === idx;
      btn.classList.toggle("bg-primary", active);
      btn.classList.toggle("text-on-primary", active);
      btn.classList.toggle("shadow-sm", active);
      btn.classList.toggle("bg-surface-container", !active);
      btn.classList.toggle("text-on-surface", !active);
    });
  }

  function syncToggleUI(btn, checked) {
    if (!btn) return;
    btn.setAttribute("aria-checked", String(checked));
    const knob = btn.querySelector("span");
    btn.classList.toggle("bg-primary", checked);
    btn.classList.toggle("bg-surface-dim", !checked);
    knob.classList.toggle("translate-x-7", checked);
    knob.classList.toggle("ml-1", checked);
    knob.classList.toggle("translate-x-1", !checked);
  }

  function applyAccessibilityUI() {
    document.body.classList.toggle("high-contrast", !!prefs.highContrast);
    document.body.classList.toggle("extra-large-text", !!prefs.largeText);
    syncToggleUI($("toggle-chime"), !!prefs.chime);
    syncToggleUI($("toggle-lang-mix"), !!prefs.langMix);
    syncToggleUI($("toggle-contrast"), !!prefs.highContrast);
    syncToggleUI($("toggle-large-text"), !!prefs.largeText);
  }

  window.setSpeedIndex = function(idx) {
    prefs.speedIdx = Math.max(0, Math.min(2, Number(idx)));
    syncSpeedUI();
    savePrefs();
  };

  window.togglePrefSwitch = function(key, btn) {
    prefs[key] = !prefs[key];
    applyAccessibilityUI();
    savePrefs();
  };

  window.toggleAiMode = function() {
    if (busy) return;
    mode = mode === "ask" ? "do" : "ask";
    hist = [];
    try { speechSynthesis.cancel(); } catch (e) {}
    applyLanguageUI();
  };

  // Voice State Machine (6 States matching Stitch)
  window.setVoiceState = function(state, detail) {
    voiceState = state;
    detail = detail || {};
    const c = COPY[prefs.lang] || COPY.en;
    const ringOuter = $("ring-outer");
    const ringMid = $("ring-mid");
    const ringInner = $("ring-inner");
    const micBtn = $("micBtn");
    const micIcon = $("micIcon");
    const mainLabel = $("micMainLabel");
    const subLabel = $("micSubLabel");
    const waveDesk = $("wave-bars-desk");
    const waveMob = $("wave-bars-mob");
    const cancelPill = $("cancel-pill-container");
    const feedbackCard = $("activeStateFeedback");
    const stateDotMob = $("state-dot-mob");
    const stateLabelMob = $("current-state-label-mob");
    const stateSelDesk = $("stateSelectorDesk");

    if (stateSelDesk) stateSelDesk.value = state;

    ringOuter.className = "absolute w-48 h-48 md:w-[280px] md:h-[280px] rounded-full bg-secondary-fixed/40 transition-all duration-700 pointer-events-none";
    if (ringMid) ringMid.className = "hidden md:block absolute w-[220px] h-[220px] rounded-full bg-surface-container-high opacity-70 transition-all duration-500 pointer-events-none";
    ringInner.className = "absolute w-36 h-36 md:w-[160px] md:h-[160px] rounded-full bg-secondary-fixed-dim/50 md:bg-secondary-container opacity-90 transition-all duration-300 pointer-events-none";
    micBtn.className = "relative z-30 w-28 h-28 md:w-[120px] md:h-[120px] rounded-full bg-gradient-to-b from-[#145C4B] to-[#168A72] md:bg-gradient-to-br md:from-primary md:to-primary-container text-on-primary flex items-center justify-center shadow-xl hover:scale-105 active:scale-95 transition-all duration-200 cursor-pointer focus:outline-none focus:ring-4 focus:ring-secondary-fixed";
    micIcon.classList.remove("animate-spin");
    waveDesk.classList.add("hidden");
    waveDesk.classList.remove("flex");
    waveMob.classList.add("opacity-0");
    cancelPill.classList.add("hidden");
    feedbackCard.classList.add("hidden");
    if (stateDotMob) stateDotMob.className = "inline-block w-2.5 h-2.5 rounded-full bg-primary";

    if (state === "idle") {
      micIcon.textContent = "mic";
      mainLabel.textContent = c.tapToSpeak;
      subLabel.textContent = c.speakOwn;
      if (stateLabelMob) stateLabelMob.textContent = "Mode: Idle";
    } else if (state === "listening") {
      micIcon.textContent = "mic";
      mainLabel.textContent = c.listening;
      subLabel.textContent = c.listeningSub;
      ringOuter.classList.add("animate-pulse", "scale-125", "opacity-80");
      if (ringMid) ringMid.classList.add("animate-ping", "opacity-30");
      ringInner.classList.add("scale-110");
      waveDesk.classList.remove("hidden");
      waveDesk.classList.add("flex");
      waveMob.classList.remove("opacity-0");
      cancelPill.classList.remove("hidden");
      if (stateDotMob) stateDotMob.classList.add("animate-pulse");
      if (stateLabelMob) stateLabelMob.textContent = "Listening...";
      feedbackCard.classList.remove("hidden");
      feedbackCard.innerHTML = `
        <div class="flex items-center justify-between gap-4">
          <div class="flex items-center gap-3">
            <span class="w-3 h-3 rounded-full bg-error animate-ping"></span>
            <span class="font-label-lg text-[17px] text-primary font-bold">Transcribing Live:</span>
          </div>
          <button onclick="cancelVoiceFlow()" type="button" class="min-h-[44px] px-4 py-1.5 bg-surface-container hover:bg-surface-container-high rounded-full font-label-md text-[14px] text-on-surface font-semibold cursor-pointer">Stop</button>
        </div>
        <p id="liveTranscriptText" class="font-voice-prompt text-[22px] text-on-surface font-medium mt-3 italic">“…”</p>
      `;
    } else if (state === "processing") {
      micIcon.textContent = "sync";
      micIcon.classList.add("animate-spin");
      mainLabel.textContent = c.processing;
      subLabel.textContent = c.processingSub;
      ringOuter.classList.add("animate-pulse", "opacity-60");
      cancelPill.classList.remove("hidden");
      if (stateLabelMob) stateLabelMob.textContent = "Thinking...";
      feedbackCard.classList.remove("hidden");
      feedbackCard.innerHTML = `
        <div class="flex items-center gap-4">
          <span class="material-symbols-outlined text-primary text-[28px] animate-spin">progress_activity</span>
          <div>
            <p class="font-label-lg text-[17px] text-on-surface font-bold">Interpreting Speech</p>
            <p class="font-body-md text-[15px] text-on-surface-variant">${escapeHtml(detail.text || "Processing your request…")}</p>
          </div>
        </div>
      `;
    } else if (state === "speaking") {
      micIcon.textContent = "volume_up";
      mainLabel.textContent = c.speaking;
      subLabel.textContent = c.speakingSub;
      ringOuter.classList.add("animate-pulse", "opacity-80");
      waveDesk.classList.remove("hidden");
      waveDesk.classList.add("flex");
      waveMob.classList.remove("opacity-0");
      cancelPill.classList.remove("hidden");
      if (stateLabelMob) stateLabelMob.textContent = "Speaking...";
      feedbackCard.classList.remove("hidden");
      feedbackCard.innerHTML = `
        <div class="flex items-center justify-between gap-4">
          <div class="flex items-center gap-3">
            <span class="material-symbols-outlined text-primary text-[24px]">graphic_eq</span>
            <span class="font-label-lg text-[17px] text-primary font-bold">Playing Audio Response:</span>
          </div>
          <button onclick="cancelVoiceFlow()" type="button" class="min-h-[44px] px-4 py-1.5 bg-surface-container rounded-full font-label-md text-[14px] text-on-surface font-semibold cursor-pointer">Ruko / Stop</button>
        </div>
        <p class="font-voice-prompt text-[22px] text-on-surface font-medium mt-3">“${escapeHtml(detail.speak || "")}”</p>
      `;
    } else if (state === "success") {
      micIcon.textContent = "check_circle";
      micBtn.className = "relative z-30 w-28 h-28 md:w-[120px] md:h-[120px] rounded-full bg-tertiary text-on-primary flex items-center justify-center shadow-xl transition-all duration-200 cursor-pointer";
      mainLabel.textContent = c.done;
      subLabel.textContent = c.doneSub;
      if (stateLabelMob) stateLabelMob.textContent = "Completed!";
      feedbackCard.classList.remove("hidden");
      feedbackCard.innerHTML = `
        <div class="flex flex-wrap items-center justify-between gap-3">
          <div class="flex items-center gap-3">
            <span class="material-symbols-outlined text-tertiary text-[28px]" style="font-variation-settings: 'FILL' 1;">task_alt</span>
            <span class="font-label-lg text-[17px] text-on-surface font-bold">${escapeHtml(detail.speak || "Action Completed Successfully")}</span>
          </div>
          <button onclick="setVoiceState('idle')" type="button" class="min-h-[44px] px-5 py-1.5 bg-primary text-on-primary rounded-full font-label-md text-[15px] font-semibold cursor-pointer">Speak Again</button>
        </div>
      `;
    } else if (state === "error") {
      micIcon.textContent = "error_outline";
      micBtn.className = "relative z-30 w-28 h-28 md:w-[120px] md:h-[120px] rounded-full bg-error text-on-error flex items-center justify-center shadow-xl transition-all duration-200 cursor-pointer";
      ringOuter.classList.add("bg-error-container", "opacity-60");
      if (stateDotMob) stateDotMob.className = "inline-block w-2.5 h-2.5 rounded-full bg-error";
      if (stateLabelMob) stateLabelMob.textContent = "Try again";
      mainLabel.textContent = c.errTitle;
      subLabel.textContent = c.errSub;
      feedbackCard.classList.remove("hidden");
      const qSearch = "https://www.google.com/search?q=" + encodeURIComponent(lastTranscript || "Vaani help");
      feedbackCard.innerHTML = `
        <div class="flex flex-col gap-3">
          <div class="flex items-center gap-3">
            <span class="material-symbols-outlined text-error text-[28px]">info</span>
            <p class="font-label-lg text-[17px] text-on-surface font-bold">${escapeHtml(detail.message || "I couldn't hear you clearly.")}</p>
          </div>
          <p class="font-body-md text-[15px] text-on-surface-variant">Try speaking a little louder, or use one of the quick suggestions below.</p>
          <div class="flex flex-wrap gap-3 mt-1">
            <button onclick="startListening()" type="button" class="min-h-[48px] px-5 bg-primary text-on-primary rounded-xl font-label-md text-[15px] font-semibold cursor-pointer">Try Again</button>
            <a href="${qSearch}" target="_blank" rel="noopener noreferrer" class="min-h-[48px] px-5 bg-surface-container text-on-surface rounded-xl font-label-md text-[15px] font-semibold inline-flex items-center">Search Google</a>
          </div>
        </div>
      `;
    }
  };

  function escapeHtml(str) {
    return String(str || "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }

  // Speech Synthesis using saved Voice & Speed preferences
  function say(text, done) {
    let finished = false;
    const fin = () => { if (!finished) { finished = true; if (done) done(); } };
    try {
      speechSynthesis.cancel();
      const u = new SpeechSynthesisUtterance(text);
      const isHi = /[\u0900-\u097F]/.test(text);
      u.lang = isHi ? "hi-IN" : "en-IN";
      u.rate = (SPEED_STEPS[prefs.speedIdx] || SPEED_STEPS[1]).rate;
      const voices = speechSynthesis.getVoices ? speechSynthesis.getVoices() : [];
      if (voices.length) {
        const targetLang = isHi ? "hi" : "en";
        const matching = voices.filter(v => v.lang.toLowerCase().startsWith(targetLang));
        if (matching.length) {
          if (prefs.voice === "aarav") u.pitch = 0.88;
          else if (prefs.voice === "kavita") { u.pitch = 1.05; u.rate = Math.max(0.7, u.rate - 0.1); }
          u.voice = matching[0];
        }
      }
      u.onend = fin;
      u.onerror = fin;
      speechSynthesis.speak(u);
    } catch (e) {}
    setTimeout(fin, Math.min(25000, 1500 + (text || "").length * 80));
  }

  // Render Contextual Result Card matching Stitch Cards
  function renderResultCard(d, rawText) {
    const container = $("dynamicResultCard");
    if (!container) return;
    const isAndroid = /Android/i.test(navigator.userAgent);
    const targetUrl = (isAndroid && d.app_url) ? d.app_url : d.url;
    const intent = d.intent || "chat";
    const speak = d.speak || "";
    let html = "";

    if (intent === "stock" && d.data && d.data.price) {
      const cur = d.data.currency === "INR" ? "₹" : (d.data.currency || "");
      const priceStr = Number(d.data.price).toLocaleString("en-IN", { maximumFractionDigits: 2 });
      html = `
        <div class="flex flex-col gap-6">
          <div class="flex items-center justify-between gap-3">
            <div class="flex items-center gap-4">
              <span class="w-12 h-12 rounded-2xl bg-surface-container text-primary flex items-center justify-center"><span class="material-symbols-outlined text-[28px]">trending_up</span></span>
              <div>
                <span class="font-label-md text-[15px] text-on-surface-variant font-medium">Stock Price</span>
                <h3 class="font-headline-md-mobile md:font-headline-md text-[22px] md:text-[28px] text-primary font-bold">${escapeHtml(d.data.ticker || rawText)}</h3>
              </div>
            </div>
            <span class="font-label-md text-[14px] bg-surface-container px-3 py-1 rounded-full text-secondary font-semibold">Live Quote</span>
          </div>
          <div class="p-6 bg-surface rounded-2xl flex flex-col sm:flex-row sm:items-baseline justify-between gap-4">
            <div class="font-display-lg text-[42px] md:text-[48px] font-bold text-on-surface">${escapeHtml(cur)}${escapeHtml(priceStr)}</div>
            <div class="font-body-md text-[16px] text-on-surface-variant">${escapeHtml(speak)}</div>
          </div>
          <button onclick="resetVoiceFlow()" type="button" class="min-h-[56px] w-full bg-surface-container hover:bg-surface-container-high text-on-surface rounded-full md:rounded-2xl font-label-lg text-[18px] font-semibold cursor-pointer">Back to Home</button>
        </div>
      `;
    } else if (intent === "call") {
      html = `
        <div class="flex flex-col gap-6">
          <div class="flex items-center gap-4">
            <span class="w-12 h-12 rounded-2xl bg-secondary-fixed text-on-secondary-fixed flex items-center justify-center"><span class="material-symbols-outlined text-[28px]">phone_in_talk</span></span>
            <div>
              <span class="font-label-md text-[15px] text-on-surface-variant font-medium">Ready to make a call</span>
              <h3 class="font-headline-md-mobile md:font-headline-md text-[22px] md:text-[28px] text-primary font-bold">${escapeHtml(speak)}</h3>
            </div>
          </div>
          <div class="flex flex-col sm:flex-row gap-3">
            ${targetUrl ? `<a href="${escapeHtml(targetUrl)}" class="min-h-[56px] flex-1 bg-primary hover:bg-primary-container text-on-primary rounded-full md:rounded-2xl font-label-lg text-[18px] font-bold flex items-center justify-center gap-2 shadow-sm"><span class="material-symbols-outlined text-[24px]">call</span><span>Open Dialer / Call</span></a>` : ""}
            <button onclick="resetVoiceFlow()" type="button" class="min-h-[56px] px-6 bg-surface-container hover:bg-surface-container-high text-on-surface rounded-full md:rounded-2xl font-label-lg text-[18px] font-semibold cursor-pointer">Done</button>
          </div>
        </div>
      `;
    } else if (intent === "whatsapp" || intent === "ig_dm") {
      const label = intent === "whatsapp" ? "Continue to WhatsApp" : "Open Instagram";
      html = `
        <div class="flex flex-col gap-6">
          <div class="flex items-center gap-4">
            <span class="w-12 h-12 rounded-2xl bg-secondary-container text-secondary flex items-center justify-center"><span class="material-symbols-outlined text-[28px]">chat</span></span>
            <div>
              <span class="font-label-md text-[15px] text-on-surface-variant font-medium">Messaging</span>
              <h3 class="font-headline-md-mobile md:font-headline-md text-[22px] md:text-[28px] text-primary font-bold">${escapeHtml(speak)}</h3>
            </div>
          </div>
          <div class="p-5 bg-surface rounded-2xl">
            <span class="font-label-md text-[14px] text-secondary font-semibold uppercase tracking-wider block mb-1">Spoken Request:</span>
            <p class="font-voice-prompt text-[20px] md:text-[22px] text-on-surface font-medium italic">“${escapeHtml(rawText)}”</p>
          </div>
          <div class="flex flex-col sm:flex-row gap-3">
            ${targetUrl ? `<a href="${escapeHtml(targetUrl)}" target="_blank" rel="noopener noreferrer" class="min-h-[56px] flex-1 bg-primary hover:bg-primary-container text-on-primary rounded-full md:rounded-2xl font-label-lg text-[18px] font-bold flex items-center justify-center gap-2 shadow-sm"><span class="material-symbols-outlined text-[24px]">send</span><span>${label}</span></a>` : ""}
            <button onclick="resetVoiceFlow()" type="button" class="min-h-[56px] px-6 bg-surface-container hover:bg-surface-container-high text-on-surface rounded-full md:rounded-2xl font-label-lg text-[18px] font-semibold cursor-pointer">Cancel</button>
          </div>
        </div>
      `;
    } else if (d.action === "pick_file") {
      html = `
        <div class="flex flex-col gap-6">
          <div class="flex items-center gap-4">
            <span class="w-12 h-12 rounded-2xl bg-secondary-container text-secondary flex items-center justify-center"><span class="material-symbols-outlined text-[28px]">description</span></span>
            <div>
              <span class="font-label-md text-[15px] text-on-surface-variant font-medium">Document Helper</span>
              <h3 class="font-headline-md-mobile md:font-headline-md text-[22px] md:text-[28px] text-primary font-bold">${escapeHtml(speak)}</h3>
            </div>
          </div>
          <div class="flex flex-col sm:flex-row gap-3">
            <button onclick="triggerPdfPicker()" type="button" class="min-h-[56px] flex-1 bg-primary hover:bg-primary-container text-on-primary rounded-full md:rounded-2xl font-label-lg text-[18px] font-bold flex items-center justify-center gap-2 shadow-sm cursor-pointer">
              <span class="material-symbols-outlined text-[24px]">upload_file</span>
              <span>Choose PDF</span>
            </button>
            <button onclick="resetVoiceFlow()" type="button" class="min-h-[56px] px-6 bg-surface-container hover:bg-surface-container-high text-on-surface rounded-full md:rounded-2xl font-label-lg text-[18px] font-semibold cursor-pointer">Cancel</button>
          </div>
        </div>
      `;
    } else {
      const iconMap = { youtube: "play_circle", maps: "directions", shop: "shopping_bag", compare: "compare_arrows", food: "restaurant", cab: "local_taxi", hotel: "hotel", news: "newspaper", search: "search", chat: "auto_awesome", open_url: "apps" };
      const icon = iconMap[intent] || "task_alt";
      const openLink = targetUrl || d.link || null;
      const openLabel = d.link ? "Open in ChatGPT" : "Open";
      html = `
        <div class="flex flex-col gap-6">
          <div class="flex items-center gap-4">
            <span class="w-12 h-12 rounded-2xl bg-secondary-container text-secondary flex items-center justify-center"><span class="material-symbols-outlined text-[28px]">${icon}</span></span>
            <div>
              <span class="font-label-md text-[15px] text-on-surface-variant font-medium">${escapeHtml(rawText)}</span>
              <h3 class="font-headline-md-mobile md:font-headline-md text-[22px] md:text-[26px] text-primary font-bold">${escapeHtml(speak)}</h3>
            </div>
          </div>
          <div class="flex flex-col sm:flex-row gap-3">
            ${openLink ? `<a href="${escapeHtml(openLink)}" target="_blank" rel="noopener noreferrer" class="min-h-[56px] flex-1 bg-primary hover:bg-primary-container text-on-primary rounded-full md:rounded-2xl font-label-lg text-[18px] font-bold flex items-center justify-center gap-2 shadow-sm"><span class="material-symbols-outlined text-[24px]">open_in_new</span><span>${openLabel}</span></a>` : ""}
            <button onclick="resetVoiceFlow()" type="button" class="min-h-[56px] px-6 bg-surface-container hover:bg-surface-container-high text-on-surface rounded-full md:rounded-2xl font-label-lg text-[18px] font-semibold cursor-pointer">Done</button>
          </div>
        </div>
      `;
    }
    container.innerHTML = html;
  }

  // Send command or AI question to existing backend
  async function sendToBackend(text) {
    if (busy) return;
    busy = true;
    lastTranscript = text;
    setVoiceState("processing", { text });

    try {
      activeFetchController = new AbortController();
      const timeoutMs = mode === "ask" ? 20000 : 12000;
      const timer = setTimeout(() => activeFetchController.abort(), timeoutMs);
      const endpoint = mode === "ask" ? "/ask" : "/command";
      const payload = mode === "ask" ? { text, history: hist } : { text };

      const res = await fetch(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: activeFetchController.signal
      });
      clearTimeout(timer);
      if (!res.ok) throw new Error("Server " + res.status);

      const d = await res.json();
      if (d.data && d.data.copy) {
        try { navigator.clipboard.writeText(d.data.copy); } catch (e) {}
      }
      if (mode === "ask") {
        hist.push({ role: "user", content: text }, { role: "assistant", content: d.speak });
        hist = hist.slice(-6);
      }

      renderResultCard(d, text);
      setVoiceState("speaking", { speak: d.speak });
      playChime(660);

      const isAndroid = /Android/i.test(navigator.userAgent);
      const target = (isAndroid && d.app_url) ? d.app_url : d.url;
      const shouldOpen = d.action === "open_url" && target;

      say(d.speak, () => {
        if (voiceState === "idle") return;
        setVoiceState("success", { speak: d.speak });
        if (shouldOpen) {
          setTimeout(() => { location.href = target; }, 350);
        }
      });
    } catch (e) {
      if (e.name !== "AbortError") {
        const c = COPY[prefs.lang] || COPY.en;
        setVoiceState("error", { message: c.netErr });
        say(c.netErr);
      }
    } finally {
      busy = false;
      activeFetchController = null;
    }
  }

  // Real Speech Recognition
  window.startListening = function() {
    if (busy) return;
    if (!SR) {
      const c = COPY[prefs.lang] || COPY.en;
      setVoiceState("error", { message: c.chromeErr });
      return;
    }
    try { speechSynthesis.cancel(); } catch (e) {}
    rec = new SR();
    rec.lang = (COPY[prefs.lang] || COPY.en).srLang;
    rec.interimResults = true;
    let finalText = "";

    rec.onstart = () => {
      playChime(528);
      setVoiceState("listening");
    };
    rec.onresult = (e) => {
      let t = "";
      for (const x of e.results) {
        t += x[0].transcript;
        if (x.isFinal) finalText = t;
      }
      const el = $("liveTranscriptText");
      if (el) el.textContent = "“" + (t || "…") + "”";
    };
    rec.onerror = (ev) => {
      if (ev.error === "not-allowed" || ev.error === "service-not-allowed") {
        setVoiceState("error", { message: "Microphone permission was blocked. Please allow microphone access in your browser." });
      }
    };
    rec.onend = () => {
      rec = null;
      if (finalText.trim()) {
        sendToBackend(finalText.trim());
      } else if (voiceState === "listening") {
        setVoiceState("error", { message: "I couldn't hear you clearly." });
      }
    };
    rec.start();
  };

  window.toggleMic = function() {
    if (rec) { rec.stop(); return; }
    if (busy) { cancelVoiceFlow(); return; }
    startListening();
  };

  window.cancelVoiceFlow = function() {
    if (rec) { try { rec.abort(); } catch (e) {} rec = null; }
    if (activeFetchController) { try { activeFetchController.abort(); } catch (e) {} activeFetchController = null; }
    try { speechSynthesis.cancel(); } catch (e) {}
    busy = false;
    setVoiceState("idle");
  };

  window.resetVoiceFlow = function() {
    cancelVoiceFlow();
  };

  window.runPromptChip = function(promptText) {
    if (busy) cancelVoiceFlow();
    sendToBackend(promptText);
  };

  // PDF Upload -> /summarize
  window.triggerPdfPicker = function() {
    if ($("pdfFileInput")) $("pdfFileInput").click();
  };

  if ($("pdfFileInput")) {
    $("pdfFileInput").onchange = () => {
      const f = $("pdfFileInput").files[0];
      $("pdfFileInput").value = "";
      if (!f) return;
      if (f.size > 15 * 1024 * 1024) {
        setVoiceState("error", { message: "File is too large (max 15 MB)." });
        return;
      }
      const rd = new FileReader();
      rd.onload = async () => {
        busy = true;
        setVoiceState("processing", { text: "Reading " + f.name + "…" });
        try {
          const ctl = new AbortController();
          const to = setTimeout(() => ctl.abort(), 40000);
          const r = await fetch("/summarize", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ name: f.name, b64: rd.result, lang: prefs.lang === "hi" ? "hi" : "en" }),
            signal: ctl.signal
          });
          clearTimeout(to);
          if (!r.ok) throw new Error("Server " + r.status);
          const d = await r.json();
          renderResultCard(d, "📄 " + f.name);
          setVoiceState("speaking", { speak: d.speak });
          say(d.speak, () => setVoiceState("success", { speak: d.speak }));
        } catch (e) {
          setVoiceState("error", { message: "Could not read PDF right now." });
        } finally {
          busy = false;
        }
      };
      rd.readAsDataURL(f);
    };
  }

  // Settings: Voice Sample Preview
  window.playVoicePreview = function(ev, voiceId, btn) {
    ev.preventDefault();
    ev.stopPropagation();
    prefs.voice = voiceId;
    syncVoiceCards();
    savePrefs();
    const samples = {
      aditi: "Namaste Ji, main aapki sahayak hoon.",
      aarav: "Namaste, main aapki kya madad karoon?",
      kavita: "Shant mann se boliye, main sun rahi hoon."
    };
    const icon = btn.querySelector(".play-icon");
    const label = btn.querySelector(".btn-text");
    if (icon) icon.textContent = "graphic_eq";
    if (label) label.textContent = "Speaking...";
    say(samples[voiceId] || samples.aditi, () => {
      if (icon) icon.textContent = "volume_up";
      if (label) label.textContent = "Listen Sample";
    });
  };

  // Settings: Real Microphone Tester (Web Audio API)
  let micTestStream = null;
  let micTestRaf = null;
  window.toggleMicTest = async function() {
    const btn = $("mic-test-btn");
    const icon = $("mic-test-icon");
    const label = $("mic-test-label");
    const dot = $("mic-status-dot");
    const statusText = $("mic-status-text");
    const levelPct = $("mic-level-pct");
    const bars = document.querySelectorAll("#visualizer-bars .bar");

    if (micTestStream) {
      cancelAnimationFrame(micTestRaf);
      micTestStream.getTracks().forEach(t => t.stop());
      micTestStream = null;
      btn.classList.remove("bg-error");
      btn.classList.add("bg-primary");
      icon.textContent = "mic";
      label.textContent = "Test Microphone";
      dot.className = "w-2.5 h-2.5 rounded-full bg-outline-variant";
      statusText.textContent = "Sensor idle — Tap ‘Test Microphone’ to check";
      levelPct.textContent = "0%";
      bars.forEach(b => { b.style.height = "12px"; b.classList.remove("bg-primary"); b.classList.add("bg-surface-container"); });
      return;
    }

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      statusText.textContent = "Microphone API unavailable (requires HTTPS).";
      return;
    }
    try {
      micTestStream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const ctx = new (window.AudioContext || window.webkitAudioContext)();
      const src = ctx.createMediaStreamSource(micTestStream);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 32;
      src.connect(analyser);
      const data = new Uint8Array(analyser.frequencyBinCount);

      btn.classList.remove("bg-primary");
      btn.classList.add("bg-error");
      icon.textContent = "stop";
      label.textContent = "Stop Test";
      dot.className = "w-2.5 h-2.5 rounded-full bg-primary animate-pulse";
      statusText.textContent = "Listening… Speak normally to see levels.";

      const tick = () => {
        if (!micTestStream) return;
        analyser.getByteFrequencyData(data);
        const avg = data.reduce((a, b) => a + b, 0) / data.length;
        const pct = Math.min(100, Math.round((avg / 140) * 100));
        levelPct.textContent = pct + "%";
        bars.forEach((bar, i) => {
          const val = data[i % data.length] || 0;
          const h = Math.max(8, Math.min(30, Math.round((val / 255) * 30) + 6));
          bar.style.height = h + "px";
          bar.classList.toggle("bg-primary", val > 18);
          bar.classList.toggle("bg-surface-container", val <= 18);
        });
        micTestRaf = requestAnimationFrame(tick);
      };
      tick();
    } catch (err) {
      statusText.textContent = "Permission denied or no microphone found.";
      const badge = $("mic-perm-badge");
      if (badge) { badge.textContent = "Permission Needed"; badge.classList.add("bg-error"); }
    }
  };

  window.resetAllSettings = function() {
    prefs = Object.assign({}, defaultPrefs);
    applyLanguageUI();
    syncVoiceCards();
    syncSpeedUI();
    applyAccessibilityUI();
    savePrefs();
  };

  // Wire up event listeners
  if ($("headerLangSelect")) {
    $("headerLangSelect").onchange = (e) => {
      prefs.lang = e.target.value;
      applyLanguageUI();
      savePrefs();
    };
  }
  if ($("stateSelectorDesk")) {
    $("stateSelectorDesk").onchange = (e) => {
      setVoiceState(e.target.value, { text: "Preview mode", speak: "Playing Hanuman Chalisa on YouTube now." });
    };
  }
  if ($("speed-slider")) {
    $("speed-slider").oninput = (e) => setSpeedIndex(e.target.value);
  }
  document.querySelectorAll('input[name="voice_choice"]').forEach(r => {
    r.onchange = () => { prefs.voice = r.value; syncVoiceCards(); savePrefs(); };
  });
  document.querySelectorAll('input[name="primary_lang"]').forEach(r => {
    r.onchange = () => { prefs.lang = r.value; applyLanguageUI(); savePrefs(); };
  });

  // FAQ Accordion
  document.querySelectorAll(".faq-item").forEach(item => {
    const btn = item.querySelector(".faq-toggle");
    const content = item.querySelector(".faq-content");
    const arrow = item.querySelector(".faq-arrow");
    if (!btn) return;
    btn.addEventListener("click", () => {
      const expanded = btn.getAttribute("aria-expanded") === "true";
      document.querySelectorAll(".faq-item").forEach(other => {
        other.querySelector(".faq-toggle").setAttribute("aria-expanded", "false");
        other.querySelector(".faq-content").classList.add("hidden");
        other.querySelector(".faq-arrow").classList.remove("rotate-180");
      });
      if (!expanded) {
        btn.setAttribute("aria-expanded", "true");
        content.classList.remove("hidden");
        arrow.classList.add("rotate-180");
      }
    });
  });

  // PWA Install & Service Worker
  window.addEventListener("beforeinstallprompt", e => {
    e.preventDefault();
    deferredPrompt = e;
    const b = $("installBtn");
    if (b) { b.classList.remove("hidden"); b.classList.add("inline-flex"); }
  });
  if ($("installBtn")) {
    $("installBtn").onclick = async () => {
      if (!deferredPrompt) return;
      deferredPrompt.prompt();
      await deferredPrompt.userChoice;
      deferredPrompt = null;
      $("installBtn").classList.add("hidden");
    };
  }
  if ("serviceWorker" in navigator) {
    navigator.serviceWorker.register("/sw.js").catch(() => {});
  }

  // Initial render
  applyLanguageUI();
  syncVoiceCards();
  syncSpeedUI();
  applyAccessibilityUI();
})();
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def home():
    return PAGE


# ---------------- App icons (generated) ----------------
ICON_192 = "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"
ICON_512 = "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7NNvAsBaBNx1n+9wdgLwOLp4/0uvl4Z7jel/FR/IcpClH1RL+U3cYB0Ksw9/2TtBy41Avfigj+yzefcz9/ndLicAj6OOW156Q7HbL8H3IfqPWQ7q6we0EAArs1QQgFgQlHX/BhWIY9/WmgDgznu/z381nAA8TiXe95IbM1wblO9H73ZEfDnln5IATJaArRFoGB9Uq0BCTbD73j597/f7r4MTgMcpxs0veXtN92cEoMP1H4MfwC6FbgLZ/gSg6f6Wk7zDZJ9aFYgpAj7l0O8E4P8KHu998Tvs9u8Q/WegA1wj+rN9n50JwKAI6Wm+zgcDVSBN9vnkPT/gL3sPJwCPKN7z4ncycn9v/ccgBzUYwpaW0CYCkFs/6wuCLjZAWQWK/wq7J3zinh/0F7mHE4CHFu9+0bs0+7eRDxK07Yz4dgJQmv1NN3itBKA1ApX4gPkOa1QghhI+/sUf8he2hxOAhzVuetFNpnYgs+DDv6tCah3ClpbW9SGAxoJAo6shQ79FK/iOL/6wv5g9nAA8GuNdL3y3oR2IUXg45C1YvqoDrBnCNgLQixLbWIDc+WMxfi0+cBfd/2Nf+BF/6Xo4AXh0i3e+8D1sgr9XP6BR9B+TANp1/4IoZCgRPvqFH/MXqocTgMdY8Y4XvFfWf4yCTwfEPygCGIEPKnT/1SMf+fyP+4vTwwnAY6K48QU3Q6EftJEPmhHfNhRWRQBjFQTZu02iEMCHP/cT/lL0cALw2Fvc8PxbbIJPyQAwGcI6AVgahKwEYO/9F96tMH5rbYDbP/eT/sLzcALwOKy4/nnvNxsAdXzAQnwF1I5CAPXfZNklFkWhD372p/wF5uEE4DGDuPZ5txYFH9UBzlqAZkoAFRDP2wAfuPth/nLycALwmGtc89zbBhvC7YjfiwAa+KDZ+L317p/2l42HE4DHscXVz7ldBVZjR9BQxB+xIKg1fjfv3nLXWf7y8HAC8DiVuPLZHzJavqV390AAyQRWA+IDwM2febi/DDycADw84IpnfaSVAJIGoWrEryMAwyiA1Bf0njsf4T9oDycAD49yXPbMOyx8wLSEFnerVRNAC+Lf9OlH+g/RwwnAw6NbXPqMT5SnwCYngHd86tH+o/FwAvDw2HNc8vTP9OCDCOKv//jj/B/WwwnAw8PDw+MYYuH/BB4eHh5OAB4eHh4eTgAeHh4eHk4AHh4eHh5OAB4eHh4eTgAeHh4eHk4AHh4eHh5OAB4eHh4eTgAeHh4eHk4AHh4eHh5OAB4eHh4eTgAeHh4eHk4AHh4eHh5OAB4eHh4eTgAeHh4eHk4AHh4eHh5OAB4eHh4eTgAeHh4eHk4AHh4eHh5OAB4eHh4eTgAeHh4eHk4AHh4eHh5OAB4eHh4eTgAeHh4eTgAeHh4eHk4AHh4eHh5OAB4eHh4eTgAeHh4eHk4AHh4eHh5OAB4eHh4eTgAeHh4eHk4AHh4eHh5OAB4eHh4eTgAeHh4eHk4AHh4eHh5OAB4eHh4eTgAeHh4eHk4AHh4eHh5OAB4eHh4eTgAeHh4eHk4AHh4eHh5OAB4eHh4eTgAeHh4eHk4AHh4eHh5OAB4eHh4eTgAeHh4eHk4AHh4eHk4AHh4eHh5OAB4eHh4eTgAeHh4eHkce/z/4102wz65VHwAAAABJRU5ErkJggg=="
