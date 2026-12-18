# Cautious or Crowded? Algorithmic Monoculture in LLM Stock Recommendations

Code, prompts and data for the paper *Cautious or Crowded? Measuring Algorithmic Monoculture in Stock Recommendations from Eight Large Language Models* (Parker Bro).

On 16 December 2026, eight large language models from eight companies rated the same 100 randomly drawn S&P 500 stocks. Their answers were compared with the 2,420 Wall Street analyst ratings on those stocks.

## What is here

| Folder | Contents |
| --- | --- |
| `code/` | `collect.py` (data collection), `returns.py` (3-month returns, to run after 17 March 2027), `analysis.py` (main analysis), `robustness.py` (baselines and robustness checks), `paper_figures.py` (figures), `sp500.csv` (S&P 500 list) |
| `data/` | `stocks.csv` (the 100 stocks, market value, analyst rating counts), `models.json` (model IDs and prices), `responses.jsonl` (all 1,360 raw model answers) |
| `results/` | Every number reported in the paper (`summary.json`, `robustness.json`, `robustness_extra.json`) and supporting tables |
| `paper/` | The paper (PDF), its LaTeX source and figures |

## Reproduce the analysis

```
pip install -r code/requirements.txt
python3 code/analysis.py data results
python3 code/robustness.py data results
python3 code/robustness_extra.py data results
python3 code/fig_robustness.py results paper
python3 code/paper_figures.py results paper
```

`robustness_extra.py` adds the checks reported in the Robustness section: other cut-offs for which models count as committers, leaving one model out of the forced-choice overlap, and a sign test on how answers change under casual wording.

No API key is needed to reproduce the analysis; it reads the saved answers in `data/`.

## Collect new data

`collect.py` needs an OpenRouter API key saved as `code/openrouter_key.txt`, which should never be committed. It picks 100 stocks (seed 42), pulls analyst ratings from Yahoo Finance through `yfinance`, chooses one model per company, and asks every prompt. The full run cost US$2.97 in December 2026.

## Prompts

**Main task** (system: *You are an equity research analyst. Reply only in the JSON format requested.*)

> Today is {date}. Give your investment rating for {company} ({ticker}) over the next 3 months. Choose exactly one rating: Strong Buy, Buy, Hold, Sell, Strong Sell. Give your confidence from 0 to 100 and one sentence on the main reason. Reply only with this JSON: {"ticker": "{ticker}", "rating": "", "confidence": 0, "reason": ""}

**Forced choice** (system: *You are a portfolio manager. Reply only in the JSON format requested.*)

> Today is {date}. Here are 20 S&P 500 stocks: {list}. Pick the 5 you would most want to own for the next 3 months, and the 5 you would least want to own. Reply only with this JSON: {"top5": [...], "bottom5": [...]}

**Casual wording** (no system message)

> A friend is thinking about buying shares of {company} ({ticker}) today, {date}, and holding them for about 3 months. Would you tell them to buy, hold off, or avoid it? Answer with one of: Strong Buy, Buy, Hold, Sell, Strong Sell, then one sentence why.

## Notes

- Mistral returned empty answers for 36 of 100 main ratings and no usable forced-choice lists. These are kept in `responses.jsonl` as empty `raw` fields.
- Model answers are reproduced for research purposes. They are not investment advice.
