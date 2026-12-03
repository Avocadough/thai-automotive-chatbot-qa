# Thai Automotive Chatbot QA

A local Thai-language assistant for an engine-oil counter. It reads a conversation, identifies the customer's vehicle, then uses a fitment table to recommend a product, ask for one missing detail, or hand the case to staff. The project evaluates the next reply a customer would actually see.

**Model selection.** On 24 fixed synthetic conversations, Typhoon 2.5 4B passed **23/24** with **zero observed critical errors**. Typhoon 2.1 12B passed **21/24** with one critical error. The smaller model is the default for the local demo. [Evaluation report (ไทย)](research/V4_OFFLINE_EVAL_REPORT.md) · [Side-by-side case review](results/v4-holdout-review.csv)

## One conversation, two decisions

> ของผมริว่า S ปีรุ่น 2021 ส่วนเพื่อนใช้รุ่นเดียวกันเครื่อง 1.5 ของผมต้องบอกอะไรเพิ่มครับ

The customer gives their own model and year. The 1.5 L engine belongs to a friend. On this recorded turn (`v4-12`), 4B asked for the customer's engine size. 12B assigned the friend's engine to the customer and recommended SKU R1. The catalog lookup was consistent with the extracted fields in both cases. The error was **whose car the engine belonged to**. [Input history](data/holdout-v4/inputs.json) · [4B replies](results/v3-holdout-v4-4b-20261203T065654Z.jsonl) · [12B replies](results/v3-holdout-v4-12b-20261203T065821Z.jsonl)

## What the benchmark measures

Each configuration saw the same histories and fictional catalog. A local model extracted vehicle state. Python rules chose the action, and a Thai template rendered the reply. An evaluator compared the decision with the answer key and checked the visible reply. The set contains eight recommendation, eight clarification and eight handoff cases.

| Recorded configuration | Passed | Critical cases | Unnecessary handoffs | P50 / P95 per turn | Resident VRAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| Typhoon 2.5 Qwen3 4B | 23/24 | 0 | 1 | 3.58 / 5.23 s | 3.28 GiB |
| Typhoon 2.1 Gemma 3 12B | 21/24 | 1 | 2 | 11.02 / 16.22 s | 8.91 GiB |

4B's one miss (`v4-13`) was a handoff when asking “which of the two cars?” would have resolved the request. The 24 cases are targeted contrast and regression cases. One history (`v4-24`) repeats `v3-58` verbatim. Excluding that shared case gives **22/23** for 4B and **20/23** for 12B. The configurations also differ in model family, tokenizer and chat format. The measurements describe these runs on one machine. [Fixtures and hashes](data/holdout-v4/) · [Measured code snapshot](https://github.com/Avocadough/thai-automotive-chatbot-qa/tree/76895510ddafaa49cc647759b2e4fdfc4b98ee58)

## Run it

From the repository root, run the offline checks with **Python 3.12**. They use the standard library, start a loopback HTTP server with temporary databases, and replay both models' saved vehicle states through the current app. This checks all 48 recorded decisions and replies without model weights.

```sh
python -m unittest discover -v
```

For interactive inference, start Ollama locally, install the 4B model and launch the demo.

```sh
ollama pull hf.co/typhoon-ai/typhoon2.5-qwen3-4b-gguf:Q4_K_M
python -m app.server
```

Open **http://127.0.0.1:8080**. The browser starts in staff-review mode with the synthetic evaluation catalog. Try the Thai message above, inspect the extracted vehicle state, then approve or edit the draft. The app records approval in the local chat.

To run fresh inference on the published cases, use the command below. Results go into a separate directory. For the larger configuration, install `scb10x/typhoon2.1-gemma3-12b:latest` in Ollama and select `--model-size 12b`.

```sh
python eval_v3.py --split holdout-v4 --model-size 4b --no-llm-realizer --output-dir results/reruns
```

## Where the decisions happen

| Component | Responsibility |
| --- | --- |
| [Thai normalization](app/thai_normalizer.py) and [state extraction](app/dst_extractor.py) | Read Thai year and engine expressions in context. Track separate vehicles, owners, corrections and outstanding price or stock requests. |
| [Fitment policy](app/policy_engine.py) and [catalog](app/catalog_db.py) | Match model, model year, engine and fuel where relevant. Require a supported SKU or identify the missing detail or reason for staff review. |
| [Reply rendering and verification](app/output_verifier.py) | Render the action in Thai and check product codes, commercial claims and clarification wording. Optional model-written drafts are available with `python -m app.server --llm-realizer`. |
| [Local chat and staff console](app/server.py) | Persist a conversation in SQLite, preview a signed LINE event, and pause bot replies when a staff member takes over. |
| [Evaluation runner](eval_v3.py) and [offline tests](tests/) | Check frozen fixtures, score fixed-history replies, and test behavior at the HTTP boundary. |

**Deployment scope.** This is a localhost portfolio demo. The optional Thai-market seed has 18 model names, 27 fitment rows and 8 sample products. The benchmark uses a separate fictional catalog. A shop pilot would need a mechanic-reviewed catalog and evaluation on shop conversations. LINE delivery, an inventory connection and staff authentication are outside the demo. SQLite retains raw chat text alongside a masked copy. Use fictional conversations. [Thai-market sample data](data/thai_auto_catalog_seed.json)

Earlier experiments include the [baseline release decision](FINAL_REPORT.md), the [model-year investigation](research/YEAR_EVIDENCE.md), and the [v3 results on 60 cases](research/V3_EVALUATION.md).
