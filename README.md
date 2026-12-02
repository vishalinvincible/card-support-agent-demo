# Card Desk

A local credit card call center agent you can run on a laptop and walk through with a COO, a head of operations, a chief data officer, or a head of data.

With Ollama running, a tool-calling agent holds the conversation: it can ask a follow-up, choose a ledger tool, and hand the call to a person. The fee cap, the freeze rules, and the mandatory handoffs stay in Python. A calibrated classifier watches every turn. If no model is reachable, the same desk answers with the deterministic router. Easy questions are answered on the desk. Account changes go through narrow tools with the limits written in server code. Fraud, disputes, and lost cards go to a person, with a handoff brief.

Two public benchmarks ship with the repo. [Banking77](https://huggingface.co/datasets/PolyAI/banking77) is 13,083 banking intents (10,003 train, 3,080 official holdout). [Bitext Customer Support](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) is 26,872 customer-support instructions across 27 intents (21,497 train, 5,375 stratified holdout). The same TF-IDF, logistic regression, and temperature-scaling pipeline scores both. The workbench, the P&L tab, and the scorecard can switch between them. No API key is required. Uploaded files stay in memory on the machine that is running the demo.

Built by [Vishal Mehta](https://vishalmehta.me). Data strategy, analytics, and ML that move the business, and the teams to run them.

## Run it

You need [uv](https://docs.astral.sh/uv/) and Python 3.12. You do not need Node, and you do not need an API key.

```bash
git clone https://github.com/vishalinvincible/card-support-agent-demo.git
cd card-support-agent-demo
uv sync
uv run card-support serve
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000).

`uv sync` creates `.venv/` for you. The trained model is already in the repo, so the first page load does not train anything.

Other commands:

```bash
uv run pytest
uv run card-support train --dataset all       # Banking77 and Bitext
uv run card-support train --dataset banking77
uv run card-support train --dataset bitext    # 26,872-row customer-support set
uv run card-support eval                      # print both committed scorecards
```

## Run it with a local model

Install [Ollama](https://ollama.com), then pull a tool-calling model and start the desk:

```bash
ollama pull qwen2.5:7b
uv run card-support serve
```

Open the workbench. The status pill should read `Agent: Ollama (qwen2.5:7b)`. The engine menu can switch that profile's chat between Auto, Ollama, and the offline deterministic router, and it lists every model `ollama` has installed.

Optional settings:

```bash
export OLLAMA_BASE_URL=http://127.0.0.1:11434
export OLLAMA_MODEL=qwen2.5:7b
```

If that model is not installed, Auto picks another installed tool-capable model (`llama3.1`, `llama3.2`, `mistral`, or `gemma`) and otherwise uses the deterministic router.

## Optional cloud models

```bash
export OPENAI_API_KEY=...
export OPENAI_BASE_URL=https://api.openai.com/v1   # any compatible server
export OPENAI_MODEL=gpt-4o-mini

export ANTHROPIC_API_KEY=...
export ANTHROPIC_MODEL=claude-3-5-haiku-latest
```

Auto still prefers Ollama. Choose OpenAI or Anthropic in the engine menu when you want that comparison. The cloud model may choose tools and draft the reply. It does not get to waive a fee over $25, skip a freeze, or close a high-risk call without a handoff. If the call fails, that turn uses the deterministic router.

## Walk a client through it

1. **Live workbench.** The pill shows whether Ollama, a cloud model, or the offline router is answering. The active benchmark starts on Banking77 (13,083 total / 3,080 holdout). Switch it to Bitext Customer Support (26,872 total / 5,375 holdout). The sample queries and the local classifier change. The chat, the Ollama-first agent, and the Python guardrails stay. Pick Ava Rahman (synthetic). Send "My card declined." The desk reads decline code 51, insufficient funds, and does not override it. Stay in her chat and ask where the card is, then answer "yes freeze it". The desk freezes that card and hands off. A later PIN or passcode question in the same chat sees the freeze. New conversation puts her sandbox back. Switch to Benito Alvarez and the thread is his, not Ava's. Clear his blocked PIN. Ask about a fee and watch the $40 charge stop at the $25 cap, then hand off. Pick Chloe Nguyen and waive the $15 foreign fee. Ask about the double charge and read the handoff brief. Pick Diego Morales and read the replacement card ETA of 4 Dec 2026. Type "Someone stole my card" and watch the freeze, or the note that his card is already frozen, before the specialist brief. Click an earlier agent reply to inspect that turn under the hood.
2. **Deflection and P&L.** The sliders start at 50,000 calls a month, $12 per human call, $0.35 automated, and a confidence threshold of 0.55. Those numbers are illustrative. They are not a forecast and not a quote. On the Banking77 test mix at that point the desk contains 72.3% of calls, escalates 27.7%, and would still contain 13 of 640 true high-risk queries (2.0%). Illustrative annual savings are about $5.05 million. Switch the dropdown to Bitext Customer Support, 26,872 total records and a 5,375-row holdout. At the same sliders the desk contains 70.2% of that holdout, escalates 29.8%, and would still contain 1 of 1,597 true high-risk queries (0.06%). Illustrative annual savings are about $4.91 million. The chart plots annual savings against the escalation rate as you move the threshold.
3. **Safety and eval.** The dataset dropdown says which scorecard is on screen, including the total record count and the holdout size. Banking77 is below. Switch to Bitext and the accuracy, macro F1, high-risk handoff recall, Brier score, confusion highlights, and the policy table all change. The Bitext table maps all 27 intents. Filter to the card-desk intents.
4. **Upload dataset.** Download a sample CSV, drop it on the panel, and score it. The P&L mix switches to that file. Download the scored CSV. Then try the labeled sample, which retrains a small model in memory and updates the workbench, the P&L mix, and the scorecard. Reset to Banking77 when you are done. Both built-in benchmarks stay in the menus.

The footer link is the ask: [Want to see how this works on your own call center data? Book a free 20-minute call to compare notes.](https://vishalmehta.me)

## What the desk decided on Banking77

Trained on the official 10,003-row train split. Scored only on the official 3,080-row test split.

| Metric | Result |
| --- | --- |
| Accuracy | 90.5% |
| Macro F1 | 0.905 |
| Brier score (lower is better calibrated) | 0.138 |
| High-risk handoff recall at threshold 0.55 | 97.97% (627 of 640) |

High-risk labels are the ones that must reach a person: compromised cards, unrecognized payments and withdrawals, duplicate charges, swallowed cards, lost or stolen cards and phones, failed identity checks, account closure, refund requests, source of funds, refused beneficiaries, and the exchange-rate and cash-amount disputes. A contained call on one of those labels is a miss. Lost or stolen cards are frozen by the tool and still counted as escalated, not as contained.

The largest confusions are neighbors: virtual card trouble versus getting a disposable card, card arrival versus delivery estimate, and "why verify identity" versus "unable to verify identity." The last pair is the one to watch, because one side is a how-to and the other side is a mandatory handoff. Low confidence and a close high-risk runner-up are what catch most of those.

## What the desk decided on Bitext Customer Support

Trained on a stratified 80% of the published 26,872 rows (21,497). Scored only on the other 20% (5,375). The split uses `random_state=42`. Temperature scaling was fit on a slice of the training rows. The holdout was not used to fit the classifier or the temperature.

| Metric | Result |
| --- | --- |
| Total records | 26,872 |
| Train / holdout | 21,497 / 5,375 |
| Accuracy | 99.8% |
| Macro F1 | 0.998 |
| Brier score (lower is better calibrated) | 0.003 |
| High-risk handoff recall at threshold 0.55 | 99.94% (1,596 of 1,597) |

High-risk labels on this set are complaints, payment issues, refund requests, order cancellations, order changes, account deletion, registration problems, and requests for a human agent. A contained call on one of those labels is a miss. The one miss at 0.55 is a registration problem the model read as "create account," which is a how-to rather than a handoff. Invoice lookup versus "get invoice" is the largest confusion, and both of those stay on the desk.

The score is high because these 27 intents use different wording. Bitext built the file by expanding customer-service seeds, so neighbors are less tangled than Banking77. Read 99.8% as a property of this public file, not as a promise about a live call center. The same pipeline, on Banking77, is the 90.5% scorecard above.

## How it is put together

```
message
  -> Ollama, OpenAI, or Anthropic tool calls, when one is configured
  -> sandbox tools, with the fee cap and freeze rules in Python
  -> Banking77 or Bitext classifier and keyword monitor
  -> handoff brief when a guardrail or the agent requires a person

If no model is reachable, the same message goes straight to the deterministic router:

message
  -> word and character TF-IDF
  -> L2 logistic regression
  -> temperature scaling
  -> policy router
  -> allowed tools, or a handoff brief
```

- **Model.** Word n-grams and character n-grams, then logistic regression. A single temperature (0.7) rescales the probabilities. It was fit on a slice of the training rows. That slice was also used to fit the classifier, so treat the temperature as a light sharpening step. The test metrics above were not used to fit it. A single temperature does not change which intent ranks first, so accuracy and macro F1 do not depend on it. Confidence, Brier score, and the threshold do.
- **Agent.** In LLM mode the model sees the chat so far, a short cardholder snapshot, and the narrow tool list. It may call up to four rounds of tools, then write the reply or ask one clarifying question. The P&L tab and the scorecard still use the classifier only. They do not call the language model.
- **Router.** Each Banking77 intent, and each of the 27 Bitext intents, has a tier. Auto-resolve answers from policy and read-only lookups. Guardrailed actions may call one narrow tool. Mandatory intents always escalate. Confidence under the threshold escalates. Explicit "speak to a person" language escalates. If a high-risk intent is close behind the top guess, the call escalates. If the caller says the card or phone is lost or stolen, the desk freezes it even when the top intent disagrees. In LLM mode that router is the safety monitor: low confidence alone does not throw away a clarifying question, but a clear high-risk case, a lost or stolen card, or a refused tool still forces the handoff in Python. Switching the benchmark swaps the classifier, the sample queries, and that intent map. It does not swap the fee cap or the freeze rules.
- **Tools.** Four synthetic profiles. The workbench keeps one in-memory sandbox per profile for that chat, so a freeze, a fee waiver, a PIN unblock, or a cancelled transfer is still there on the next turn. A short follow-up can use the previous turn, so "yes freeze it" after a missing-card answer freezes the card instead of failing as a low-confidence fragment. New conversation restores the starting profile. Nothing is written to a real ledger. Batch scoring and the P&L model do not use these sandboxes.
- **$25 fee cap.** `apply_fee_waiver` refuses any fee over $25, and it refuses fee types outside foreign transaction fees and extra statement charges. The check is in the tool, not in the reply text. A blocked waiver escalates.
- **PIN unblock.** Refused when the card is frozen. On this demo, choosing the profile stands in for IVR verification.
- **Lost or stolen card.** Freeze, then a person. The call is not counted as contained. A compromised-card report does not auto-freeze. The brief tells the specialist to lock it after they confirm the caller.
- **P&L.** Annual savings equal contained calls per year times the gap between the human cost and the automated cost. A contained call costs the automated rate. An escalated call costs the human rate. The simulator uses intent, confidence, and keywords. It does not replay the $25 cap, because that depends on a specific account. The workbench does enforce the cap.

## Upload your own file

Uploaded files are processed locally in memory on this machine and never leave your laptop.

**Batch triage.** CSV or JSONL with a `text` column. Optional `intent` and `customer_id`. You get row counts, the three route shares, a low-confidence count, and accuracy plus high-risk recall when `intent` is present. The P&L sliders switch to this mix. Download the scored CSV from the panel.

**Retrain.** CSV or JSONL with `text` and `intent`. Optional `routing_tier` of `auto_resolve`, `guardrailed_action`, or `escalate`. Each intent needs at least 4 rows, and the file needs at least two intents. The desk holds out a stratified 25% and trains on the rest, then swaps the model in memory. Unknown labels with no tier escalate. Reset to Banking77 from the same panel.

Sample files are on the upload tab, and also here:

- `src/card_support/samples/sample_triage.csv`
- `src/card_support/samples/sample_labeled.csv`

Limits on this demo: 5 MB, 20,000 batch rows, 10,000 training rows.

## Honest limits

- Banking77 is public banking intent data. Bitext Customer Support is a public 26,872-row customer-support file. Neither one is your call center, and neither score is a client result.
- Bitext describes the file as a hybrid set: linguists start from natural customer-service wording and expand it. This repo does not add rows to reach 20,000. The 26,872 count is the published file.
- The four cardholders and their transactions are synthetic.
- The volume and the cost per call on the P&L tab are round numbers for the conversation.
- This process has no login, no audit log, and no real card processor. Uploads vanish when the process stops.
- English only. The classifier is classical machine learning, which is the point: the route is inspectable.
- High-risk recall is not 100%. At the published threshold, 13 of 640 Banking77 high-risk test queries would still be contained, and 1 of 1,597 Bitext high-risk holdout queries would still be contained. The scorecards are there so those numbers stay visible.
- A custom retrain is a fast in-memory model for the meeting. It is not a production training pipeline.

## Layout

```
src/card_support/          policy, tools, model, router, FastAPI, static UI
src/card_support/artifacts committed model, test cache, scorecard
tests/                     guardrails, HTTP, uploads, P&L edges
```

Banking77 is by PolyAI, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The train and test files are fetched from the [PolyAI task-specific-datasets](https://github.com/PolyAI-LDN/task-specific-datasets) repository.

Bitext Customer Support is [bitext/Bitext-customer-support-llm-chatbot-training-dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset), 26,872 instructions, licensed [CDLA-Sharing-1.0](https://cdla.dev/sharing-1-0/). The committed holdout cache is that stratified 5,375-row subset plus the model's scores. It is not a rewritten copy of the file. The raw download is cached under `data/cache/` and is not committed.

## License

MIT. Copyright (c) 2026 Vishal Mehta.
