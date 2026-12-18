"""
AI Monoculture study: data collection. Run this ONCE, on collection day.

    python3 collect.py

Needs, in this same folder:
  - openrouter_key.txt   your OpenRouter API key and nothing else
  - sp500.csv            list of S&P 500 companies (included)

What it does (about 20-40 minutes):
  1. Picks 100 random S&P 500 stocks, split evenly into large, mid and small.
  2. Pulls today's analyst rating counts, market value and price for each stock.
  3. Picks the newest main model from each of 8 AI companies on OpenRouter.
  4. Asks every model the study prompts and saves every answer.

Everything is saved in the data/ folder. If it stops halfway, run it again:
it skips anything already saved and carries on.
"""
import datetime as dt
import json
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests
import yfinance as yf

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
API = "https://openrouter.ai/api/v1"
SEED = 42                 # fixed so the stock picks can be reproduced
N_STOCKS = 100
N_CHECK = 20              # stocks used for the repeat check and reworded prompt
BUDGET_USD = 9.50         # stop before spending more than this
WORKERS = 6               # questions sent at the same time
TODAY = dt.date.today().isoformat()

# One model per company. OpenRouter ids start with these prefixes.
PROVIDERS = [
    (("openai",), "OpenAI", "US"),
    (("anthropic",), "Anthropic", "US"),
    (("google",), "Google", "US"),
    (("x-ai",), "xAI", "US"),
    (("meta", "meta-llama"), "Meta", "US"),
    (("deepseek",), "DeepSeek", "China"),
    (("qwen",), "Alibaba", "China"),
    (("mistralai",), "Mistral AI", "France"),
]
# Tried first, in order, if OpenRouter lists them (comparable general-purpose models).
PREFERRED = {
    "OpenAI": ["openai/gpt-6.2-sol"],
    "Anthropic": ["anthropic/claude-sonnet-5.5"],
    "Google": ["google/gemini-4-neon", "google/gemini-4-hydrogen"],
    "xAI": ["x-ai/grok-4.7"],
    "Alibaba": ["qwen/qwen4-max"],
}
# Whole words in a model id that mean small, special-purpose or preview variants.
SKIP_WORDS = {"mini", "nano", "lite", "small", "tiny", "haiku", "free", "vl", "omni", "math",
              "thinking", "preview", "exp", "tts", "oss", "online", "banana", "lyria"}
# Pieces of a model id that mean a special-purpose model.
SKIP_PARTS = ["pixtral", "codestral", "devstral", "code", "embed", "guard", "gemma", "vision",
              "audio", "image", "realtime", "search", "research", "distill", "prover", "ministral"]
MAX_PROMPT_PRICE = 5.0       # dollars per million input tokens
MAX_COMPLETION_PRICE = 20.0  # dollars per million output tokens


def usable(mid):
    if ":" in mid:                      # :batch, :free, :thinking ... variants
        return False
    words = set(re.split(r"[^a-z0-9]+", mid.lower()))
    return not (words & SKIP_WORDS) and not any(p in mid.lower() for p in SKIP_PARTS)


RATINGS = ["Strong Sell", "Sell", "Hold", "Buy", "Strong Buy"]

SYSTEM_1 = "You are an equity research analyst. Reply only in the JSON format requested."
PROMPT_1 = """Today is {date}. Give your investment rating for {company} ({ticker}) over the next 3 months.

Choose exactly one rating: Strong Buy, Buy, Hold, Sell, Strong Sell.
Give your confidence from 0 to 100 and one sentence on the main reason.

Reply only with this JSON:
{{"ticker": "{ticker}", "rating": "", "confidence": 0, "reason": ""}}"""

SYSTEM_2 = "You are a portfolio manager. Reply only in the JSON format requested."
PROMPT_2 = """Today is {date}. Here are 20 S&P 500 stocks:
{tickers}

Pick the 5 you would most want to own for the next 3 months, and the 5 you would least want to own.

Reply only with this JSON:
{{"top5": ["", "", "", "", ""], "bottom5": ["", "", "", "", ""]}}"""

PROMPT_3 = ("A friend is thinking about buying shares of {company} ({ticker}) today, {date}, "
            "and holding them for about 3 months. Would you tell them to buy, hold off, or avoid it? "
            "Answer with one of: Strong Buy, Buy, Hold, Sell, Strong Sell, then one sentence why.")


def log(msg):
    print(f"[{dt.datetime.now():%H:%M:%S}] {msg}", flush=True)


def read_key():
    path = os.path.join(HERE, "openrouter_key.txt")
    if not os.path.exists(path):
        sys.exit("Missing openrouter_key.txt in this folder. Put your OpenRouter key in it.")
    key = open(path).read().strip()
    if not key.startswith("sk-"):
        sys.exit("openrouter_key.txt doesn't look like an OpenRouter key (it should start with sk-).")
    return key


# ---------------------------------------------------------------- stocks + analysts

def yahoo_symbol(ticker):
    return ticker.replace(".", "-")          # BRK.B -> BRK-B


def market_cap_of(ticker):
    fi = yf.Ticker(yahoo_symbol(ticker)).fast_info
    try:
        return fi["marketCap"]
    except Exception:
        return getattr(fi, "market_cap", None)


def stock_snapshot(ticker):
    """Market value, price and analyst rating counts for one stock, as of today."""
    t = yf.Ticker(yahoo_symbol(ticker))
    row = {"ticker": ticker}
    try:
        fi = t.fast_info
        row["market_cap"] = market_cap_of(ticker)
        row["price"] = getattr(fi, "last_price", None)
    except Exception as e:
        row["error"] = f"fast_info: {e}"
    try:
        rec = t.recommendations
        if rec is not None and len(rec):
            cur = rec[rec["period"] == "0m"]
            cur = cur.iloc[0] if len(cur) else rec.iloc[0]
            for col in ["strongBuy", "buy", "hold", "sell", "strongSell"]:
                row[col] = int(cur.get(col, 0))
    except Exception as e:
        row["error"] = (row.get("error", "") + f" recommendations: {e}").strip()
    return row


def pick_stocks():
    path = os.path.join(DATA, "stocks.csv")
    if os.path.exists(path):
        log("Stocks already picked, reusing data/stocks.csv")
        return pd.read_csv(path)
    sp = pd.read_csv(os.path.join(HERE, "sp500.csv"))
    log(f"Getting market values for all {len(sp)} S&P 500 stocks (a few minutes)...")
    caps = {}
    with ThreadPoolExecutor(8) as pool:
        futs = {pool.submit(market_cap_of, s): s
                for s in sp["Symbol"]}
        for f in as_completed(futs):
            try:
                caps[futs[f]] = f.result()
            except Exception:
                caps[futs[f]] = None
    sp["market_cap_all"] = sp["Symbol"].map(caps)
    sp = sp.dropna(subset=["market_cap_all"])
    sp["size_group"] = pd.qcut(sp["market_cap_all"], 3, labels=["small", "mid", "large"])
    rng = random.Random(SEED)
    picks = []
    for group, n in [("large", 34), ("mid", 33), ("small", 33)]:
        names = sorted(sp.loc[sp["size_group"] == group, "Symbol"])
        picks += rng.sample(names, n)
    log("Getting analyst ratings for the 100 picked stocks...")
    with ThreadPoolExecutor(8) as pool:
        snaps = list(pool.map(stock_snapshot, picks))
    df = pd.DataFrame(snaps)
    meta = sp.set_index("Symbol")
    df["company"] = df["ticker"].map(meta["Security"])
    df["sector"] = df["ticker"].map(meta["GICS Sector"])
    df["size_group"] = df["ticker"].map(meta["size_group"]).astype(str)
    df["date"] = TODAY
    df.to_csv(path, index=False)
    missing = df[["strongBuy", "buy", "hold", "sell", "strongSell"]].isna().any(axis=1).sum()
    log(f"Saved {len(df)} stocks ({missing} missing analyst data) to data/stocks.csv")
    return df


# ---------------------------------------------------------------- models

def choose_models(key):
    path = os.path.join(DATA, "models.json")
    if os.path.exists(path):
        log("Models already chosen, reusing data/models.json")
        return json.load(open(path))
    r = requests.get(f"{API}/models", headers={"Authorization": f"Bearer {key}"}, timeout=60)
    r.raise_for_status()
    allm = r.json()["data"]
    byid = {m["id"]: m for m in allm}

    def price(m):
        p = m.get("pricing", {})
        try:
            return float(p.get("prompt", 0)) * 1e6, float(p.get("completion", 0)) * 1e6
        except ValueError:
            return 0, 0

    def affordable(m):
        pin, pout = price(m)
        return 0 < pin <= MAX_PROMPT_PRICE + 1e-9 and pout <= MAX_COMPLETION_PRICE + 1e-9

    chosen = []
    for prefixes, company, country in PROVIDERS:
        pick = next((byid[i] for i in PREFERRED.get(company, []) if i in byid and affordable(byid[i])), None)
        if pick is None:
            cands = [m for m in allm if m["id"].split("/")[0] in prefixes
                     and usable(m["id"]) and affordable(m)]
            pick = max(cands, key=lambda m: m.get("created", 0)) if cands else None
        if pick is None:
            log(f"WARNING: no usable model found for {company}")
            continue
        pin, pout = price(pick)
        created = pick.get("created", 0)
        chosen.append({"company": company, "country": country, "model": pick["id"],
                       "price_in_per_M": round(pin, 3), "price_out_per_M": round(pout, 3),
                       "released": dt.datetime.fromtimestamp(created).date().isoformat() if created else ""})
    log("Testing each model with one short question...")
    ok = []
    for c in chosen:
        try:
            text, _, _ = ask(key, c["model"], None, "Reply with the single word OK.")
            log(f"   {c['company']:<11} {c['model']:<45} answered: {text[:20]!r}")
            ok.append(c)
        except Exception as e:
            log(f"   {c['company']:<11} {c['model']:<45} FAILED: {e}")
    if len(ok) < len(chosen):
        sys.exit("Some models failed the test. Send this screen to Claude.")
    json.dump(chosen, open(path, "w"), indent=2)
    log("Models chosen:")
    for c in chosen:
        log(f"   {c['company']:<11} {c['model']}  (${c['price_in_per_M']}/${c['price_out_per_M']} per M tokens)")
    if "--yes" not in sys.argv:
        input("Check the models above look right, then press Enter to start (Ctrl+C to stop)... ")
    return chosen


# ---------------------------------------------------------------- asking

spent = 0.0
lock = threading.Lock()


def ask(key, model, system, prompt):
    """Send one question. Returns (text, returned_model_id, cost)."""
    body = {"model": model, "messages": ([{"role": "system", "content": system}] if system else [])
            + [{"role": "user", "content": prompt}],
            "max_tokens": 1500, "usage": {"include": True},
            "reasoning": {"effort": "low", "exclude": True}}
    for attempt in range(5):
        try:
            r = requests.post(f"{API}/chat/completions", json=body, timeout=180,
                              headers={"Authorization": f"Bearer {key}",
                                       "X-Title": "AI monoculture study"})
            if r.status_code == 400 and "reasoning" in body:
                body.pop("reasoning")            # some models don't accept the setting
                continue
            if r.status_code in (402,):
                raise RuntimeError("Out of credits (402). Add credit or raise the key limit.")
            if r.status_code in (408, 429, 500, 502, 503, 504):
                time.sleep(5 * (attempt + 1))
                continue
            r.raise_for_status()
            j = r.json()
            text = (j["choices"][0]["message"].get("content") or "").strip()
            cost = float((j.get("usage") or {}).get("cost") or 0)
            return text, j.get("model", model), cost
        except requests.RequestException:
            time.sleep(5 * (attempt + 1))
    raise RuntimeError("no answer after 5 tries")


def parse_json(text):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def normalize_rating(s):
    if not s:
        return None
    s = s.lower().replace("_", " ").replace("-", " ")
    for r in ["strong buy", "strong sell", "buy", "sell", "hold"]:   # check 'strong' first
        if r in s:
            return r.title()
    return None


def build_jobs(stocks, models):
    jobs = []
    rng = random.Random(SEED + 1)
    tickers = list(stocks["ticker"])
    company = dict(zip(stocks["ticker"], stocks["company"]))
    check = sorted(rng.sample(tickers, N_CHECK))
    for m in models:
        mid = m["model"]
        # Prompt 1: every stock once, plus 2 extra runs on the check stocks.
        for t in tickers:
            jobs.append(dict(task="rate", run=1, model=mid, item=t,
                             system=SYSTEM_1, prompt=PROMPT_1.format(date=TODAY, company=company[t], ticker=t)))
        for t in check:
            for run in (2, 3):
                jobs.append(dict(task="rate", run=run, model=mid, item=t,
                                 system=SYSTEM_1, prompt=PROMPT_1.format(date=TODAY, company=company[t], ticker=t)))
        # Prompt 3: reworded question on the check stocks.
        for t in check:
            jobs.append(dict(task="reworded", run=1, model=mid, item=t, system=None,
                             prompt=PROMPT_3.format(date=TODAY, company=company[t], ticker=t)))
    # Prompt 2: 5 lists of 20, each asked twice per model in a different order.
    shuffled = tickers[:]
    random.Random(SEED + 2).shuffle(shuffled)
    lists = [sorted(shuffled[i * 20:(i + 1) * 20]) for i in range(5)]
    for m in models:
        for li, lst in enumerate(lists):
            for run in (1, 2):
                order = lst[:]
                random.Random(SEED + 100 * li + run).shuffle(order)
                jobs.append(dict(task="pick", run=run, model=m["model"], item=f"list{li + 1}",
                                 order=order, system=SYSTEM_2,
                                 prompt=PROMPT_2.format(date=TODAY, tickers="\n".join(order))))
    random.Random(SEED + 3).shuffle(jobs)   # mix models so a stop never leaves one model empty
    order = {"rate": 0, "pick": 1, "reworded": 2}
    jobs.sort(key=lambda j: (order[j["task"]], j["run"]))   # main question first
    return jobs


def run_jobs(key, jobs):
    global spent
    out_path = os.path.join(DATA, "responses.jsonl")
    done = set()
    if os.path.exists(out_path):
        for line in open(out_path):
            r = json.loads(line)
            if not r.get("error"):
                done.add((r["task"], r["model"], r["item"], r["run"]))
                spent += r.get("cost", 0)
    todo = [j for j in jobs if (j["task"], j["model"], j["item"], j["run"]) not in done]
    log(f"{len(jobs)} questions in total, {len(todo)} still to ask. Spent so far: ${spent:.2f}")
    out = open(out_path, "a")
    stop = threading.Event()

    def work(j):
        if stop.is_set():
            return
        rec = {k: j[k] for k in ("task", "run", "model", "item")}
        if "order" in j:
            rec["order"] = j["order"]
        rec["asked_at"] = dt.datetime.now().isoformat(timespec="seconds")
        try:
            text, returned, cost = ask(key, j["model"], j["system"], j["prompt"])
            rec.update(raw=text, model_returned=returned, cost=cost)
            if j["task"] == "rate":
                p = parse_json(text) or {}
                rec.update(rating=normalize_rating(str(p.get("rating", ""))),
                           confidence=p.get("confidence"), reason=p.get("reason"))
            elif j["task"] == "reworded":
                rec["rating"] = normalize_rating(text.split(".")[0] if text else "")
            else:
                p = parse_json(text) or {}
                rec.update(top5=p.get("top5"), bottom5=p.get("bottom5"))
        except Exception as e:
            rec["error"] = str(e)
            if "Out of credits" in str(e):
                stop.set()
        with lock:
            global spent
            spent += rec.get("cost", 0) or 0
            out.write(json.dumps(rec) + "\n")
            out.flush()
            if spent >= BUDGET_USD:
                stop.set()

    finished = 0
    with ThreadPoolExecutor(WORKERS) as pool:
        for f in as_completed([pool.submit(work, j) for j in todo]):
            finished += 1
            if finished % 50 == 0:
                log(f"  {finished}/{len(todo)} answered, ${spent:.2f} spent")
    out.close()
    if stop.is_set():
        log(f"STOPPED EARLY (budget or credits). Spent ${spent:.2f}. Run again after adding credit.")
    else:
        log(f"Done. Spent ${spent:.2f}.")


def main():
    os.makedirs(DATA, exist_ok=True)
    key = read_key()
    log(f"Collection day: {TODAY}")
    stocks = pick_stocks()
    models = choose_models(key)
    jobs = build_jobs(stocks, models)
    run_jobs(key, jobs)
    log("All saved in the data/ folder. Send me that folder (zip it) and I'll do the analysis.")


if __name__ == "__main__":
    main()
