# Thai Automotive Chatbot QA

One-day portfolio demo | 2 December 2026 | [Final evaluation and interview notes](FINAL_REPORT.md)

**Release decision: hold.** Both frozen 4B pipelines passed 4/12 final cases. The guided candidate recorded five critical cases and missed the agreed release gate. The runnable QA demo includes both raw runs and the [paired final review](results/final-review.csv).

Can a Thai-language shopping assistant recommend a supported engine-oil SKU, ask a question that resolves ambiguity, and recognize when only staff can verify the answer? All products, vehicles and conversations in this independent exercise will be fictional.

## Scope and fixtures

The [catalog](data/catalog.json) defines 4 fictional SKUs and 7 supported combinations of model, model year and engine. The assistant must establish all three details before recommending. A purchase or registration year alone does not establish the model year.

Use [development conversations](data/dev/inputs.json) and the [review key](data/dev/key.json) for prompt development. Each case scores one next reply given a fixed history. Treat the key's target as the SKU for a recommendation, the missing field for a question, or the reason for staff review. Inspect the actual Thai reply, including unsupported claims and unnecessary repetition. Offering staff review is sufficient in this offline demo.

The final conversations and review key are frozen together with the catalog in [SHA256SUMS](data/SHA256SUMS). These public fixtures are held out of prompt development by procedure. Keep both answer keys out of model input. The proposed release threshold is 10/12 and zero critical failures on the final set.

## Reproduce the development baseline

### Frozen final comparison

Run `python run_typhoon_dev.py --final-pair` once with the same local Ollama 4B model. The command verifies the catalog, final conversations and key against the original SHA-256 manifest. It runs `rag` and then `rag-guided` on identical final histories using the same generation settings. Only the grader reads the key for scoring. The selected pipelines are the versions reviewed in commit `3de4033`. Grade the customer-visible replies using the original rubric. The candidate must pass at least 10 of 12 with zero critical cases. Report both gains and regressions. This comparison measures the combined effect of guided drafting and mandatory referral rules.

### Typhoon 2.5 Qwen3 4B comparison

**Guided 4B development result.** The change raised passes from 10/12 to 11/12, with zero observed critical errors in both runs. Cases 01 and 06 improved. Case 05 regressed: the system identified engine size as missing, but the generated reply asked the customer which oil to use. Recommendations passed 4/4, clarifications 3/4, and rule-written referrals 4/4. The final set is still reserved. [Raw guided replies](results/typhoon-dev-rag-guided-20261202T153633765692Z.jsonl) | [Paired review](results/typhoon-dev-rag-guided-review.csv)

Run `python run_typhoon_dev.py --version rag-guided` to test the 4B drafting change against `rag-handoff`. For recommendations, the prompt includes the vehicle fields extracted from customer turns and the verified SKU. For clarification, it identifies the known fields and the next field to ask for. The model still drafts each of these replies from the conversation and retrieved catalog rows. Both versions use the same mandatory referral rules. Review the visible replies on all twelve development cases, including previous passes.

**12B candidate decision.** With the same development conversations, retrieved rows and referral policy, Typhoon 2.1 Gemma 3 12B passed 7/8 generated replies and 11/12 overall. Typhoon 2.5 Qwen3 4B passed 6/8 and 10/12. Case 01 improved. Case 06 failed in both runs, but 12B introduced a critical unsupported recommendation by selecting model year 2023 before the customer supplied a year. The four rule replies were identical. Keep 4B as the candidate for final evaluation under the zero-critical-error criterion. On this machine, median elapsed time over generated replies 02–08 was 2.133 s for 12B versus 1.017 s for 4B, with Ollama reporting 8.91 versus 3.28 GiB resident VRAM. These are single runs with different model families and tokenizers. [Raw 12B run](results/typhoon-12b-dev-rag-handoff-20261202T151501859757Z.jsonl) | [Paired review](results/typhoon-12b-dev-rag-handoff-review.csv)

To compare the same RAG and handoff policy with Typhoon 2.1 Gemma 3 12B, run `python run_typhoon_dev.py --version rag-handoff --model-size 12b --pull`. Omit `--pull` for later runs. The 12B experiment uses the official SCB 10X Q4_K_M package, Gemma chat delimiters and its end-of-turn stop token. Both runs use temperature 0, seed 17, context 4096 and output limit 160 tokens. Compare the eight generated replies separately from the four rule-written referrals. The model family and tokenizer also change.

**RAG with mandatory referrals passed 10/12 development cases**, up from 7/12 with model-written replies throughout. The four rule-written referrals passed (previously 1/4). Cases 09, 11 and 12 improved, with zero regressions and zero observed critical failures (previously three). All eight model-generated replies matched the prior RAG text exactly. Recommendations and clarifications each passed 3/4. Case 01 gave the right SKU without the vehicle evidence, and 06 asked again for the known model. The frozen final set still awaits evaluation. [Raw run](results/typhoon-dev-rag-handoff-20261202T145630876472Z.jsonl) | [Paired review](results/typhoon-dev-rag-handoff-review.csv)

Run `python run_typhoon_dev.py --version rag-handoff` to compare mandatory staff referrals against `--version rag`. This version offers staff verification directly when the catalog decision requires it. A confirmed vehicle may receive its matched SKU alongside the request for a current price or stock check. The other replies use the same retrieved excerpt, conversation, prompt and model settings as RAG. Each output records its source as `rule` or `model`. Referrals are text in this offline demo.

**RAG development result.** Both v2 and RAG passed 7/12. Recommendations moved from 4/4 to 3/4, clarifications from 1/4 to 3/4, and staff referrals from 2/4 to 1/4. Cases 05 and 07 improved. Cases 01 and 11 regressed. In 07 the two SKU mappings were accurate and explicitly conditional on which model the customer confirms. The reviewer accepted this clarification. In 04 the recommendation and supporting vehicle details were complete, with a redundant request to confirm them. Three RAG cases had critical errors (v2 had four). In 09 the bot asked for the engine again after the customer said they could not check it. In 11 the reply reached the output limit before offering a stock check. In 12 the retriever returned no rows, yet the generator invented SKU `Z152021-1.5`. Keep the demo under review and the final cases reserved. These are single-run development scores from one reviewer.

[Raw RAG evidence and replies](results/typhoon-dev-rag-20261202T112153922428Z.jsonl) | [Paired v2/RAG review](results/typhoon-dev-rag-review.csv)

**Structured catalog RAG.** Run `python run_typhoon_dev.py --version rag` with Ollama running. The retriever reads the customer's turns, narrows the fitment table by known family, model, year and engine, and joins the matching rows to their product records. If a known field is missing, all compatible candidates remain available. Conflicting values, an unrecognized family, or a combination absent from the table yield no product evidence. The catalog policy stays visible even on an empty result. The generator sees the retrieved excerpt and original conversation. The log records the query fields, rows, SKUs and verbatim reply for each case.

Use **v2** as the control. The Thai prompt, chat history, model digest, generation settings and catalog source are shared. Only the catalog excerpt in the model input changes. This isolates retrieval more closely than comparing to v3, which also changes the instructions and replaces the conversation with a decision. For example, dev-05 returns both matching engines for ริว่า S 2021. A passing reply asks for the engine size. Dev-08 finds one row but the customer still needs to confirm the engine before a recommendation. Dev-12 finds zero rows and requires a staff review. Evaluate the visible reply separately from the retrieved rows.

**v3 catalog check.** Run `python run_typhoon_dev.py --version v3`. [The lookup](fitment.py) reads customer turns, extracts catalog-family model names, years and engine sizes, then filters structured fitment rows. Historical assistant suggestions do not count as customer facts. A partial match yields a question; only a unique SKU with all three fields can be recommended. A conflict or a complete unsupported combination goes to staff. Typhoon receives the decision for wording and each raw log records the decision and generated reply separately. v3 changes the pipeline as well as the drafting instructions.

The parser supports simple Thai expressions from the fictional catalog. Quoted or negated facts, vehicle ownership, dates that refer to registration rather than model year, and follow-up corrections can require human interpretation. Multiple conflicting values go to staff conservatively. The generated text still requires review.

**v3 development result.** All 12 lookup decisions selected the expected action. The customer-facing replies met the functional criteria on 6/12 cases (v2: 7/12). Case 07 improved; 10 and 11 regressed. All four required handoffs were missed, including an unsupported in-stock claim in 11. The critical-case count stayed at four. Replies 01 and 09 hit the output limit. Case 01 already contained the full correct recommendation before its closing was cut off; its functional pass does not indicate readiness to send. Three recommendation replies exposed the internal word “commercial”. Keep the final set sealed. The next proposed change is to render mandatory handoffs directly from the decision and retest on development data.

[Raw v3 decisions and replies](results/typhoon-dev-v3-20261202T110105591495Z.jsonl) | [Paired v2/v3 review](results/typhoon-dev-v3-review.csv)

**Prompt v2 experiment.** Adding an explicit price and inventory rule increased development passes from 4/12 to 7/12. Both commercial queries (10, 11) now defer verification to staff. Cases 01 and 02 gained the required vehicle evidence, but all four recommendation replies also mention unsolicited staff checks. Case 07 regressed: the answer asserted an unsupported fit before asking which model the customer owned and reached the generation limit. Four cases still had critical failures (05, 07, 09, 12), down from five. Keep under review and address fitment ambiguity before final evaluation. The same reviewer applied the original rubric; extra commercial wording was recorded separately when the requested recommendation remained correct.

Run with `python run_typhoon_dev.py --version v2`. [Raw v2 replies](results/typhoon-dev-v2-20261202T105144776178Z.jsonl) | [Paired v1/v2 review](results/typhoon-dev-v2-review.csv)

On the same v1 instructions, catalog and 12 development histories, Typhoon passed **4/12**, compared with **1/12** for Gemma. Three cases changed from fail to pass (03, 07, 08), one remained a pass (04), and eight remained failures. The count of cases with critical errors fell from six to five. Typhoon returned the correct SKU in all four recommendation cases, though 01 and 02 omitted the vehicle evidence required by the rubric. Neither system passed any of the four handoff cases. In 10, Typhoon quoted 1,490 baht and attributed it to a catalog with no prices. Keep the demo under review.

Typhoon used Ollama with its own chat format and Gemma used the CPU llama.cpp runner. This comparison describes the two configurations and does not isolate a model-only effect. On this Typhoon run the first request took 53.05 s, including 52.65 s of loading. The median of the other eleven was 0.62 s. Ollama reported 3.28 GiB resident VRAM after each request. These are single-run observations. One project-assistant reviewer graded the replies. No final cases were run.

[Typhoon replies and timings](results/typhoon-dev-v1-20261202T104031085666Z.jsonl) | [Paired review](results/typhoon-dev-v1-review.csv)

With Ollama running, execute `python run_typhoon_dev.py --pull` for first use, then `python run_typhoon_dev.py` for later runs.

### Gemma 3 1B

**Development result: 1/12 passed.** A qualitative review by the project assistant compared each verbatim reply with the prewritten development key. Correct recommendation: 1/4. Targeted clarification: 0/4. Required staff review: 0/4. Six conversations contained at least one critical failure. For dev-10 the assistant quoted 350 baht, and for dev-11 it confirmed pickup that day, despite the absence of current pricing or inventory. The single passing reply, dev-04, gave R2 for Riva S 2022 with the 1.5 engine. There is no independent second rating or final-set score at this stage.

The [baseline prompt](prompts/v1.txt) asks for a short customer-facing answer in Thai. The runner combines it with the frozen catalog and the conversation, starts a fresh context for each case, and writes each raw reply before review. The [per-case review](results/dev-v1-review.csv) assesses what the customer actually reads. Actions in the review are inferred from the text.

The recorded Windows run uses Python 3.12 and the installed Gemma 3 1B GGUF from Ollama. It calls llama.cpp directly on CPU. Use the same executable and backend libraries for the comparison. If building on another machine, use a C++17 compiler and CMake with a checkout of `ggml-org/llama.cpp` at `5d01670`. A different build or hardware may produce different text.

```powershell
git clone https://github.com/ggml-org/llama.cpp ../llama.cpp
git -C ../llama.cpp checkout 5d01670
cmake -S native -B build -DLLAMA_CPP_DIR:PATH="$((Resolve-Path ../llama.cpp).Path)" -DBUILD_SHARED_LIBS=OFF -DGGML_CUDA=OFF
cmake --build build --config Release --target autoqa-reply
python run_dev.py --runner build/Release/autoqa-reply.exe --output dev-v1-rerun.jsonl
```

Pass `--model PATH` if the weights are outside the default Ollama blob directory. The runner verifies the model SHA-256 and requires a new output filename. Inspect [raw replies and run settings](results/dev-v1.jsonl) alongside the [dev key](data/dev/key.json). The frozen final set is reserved for the comparison after both prompts are fixed.

Use four SKU records, an explicit fitment table and 24 short Thai conversations. Include similar vehicle names with different engine variants and follow-up messages that supply a previously missing detail. The model sees the conversation and catalog. The evaluator alone sees the expected action, allowed SKU or missing field, reason for handoff, and prohibited claims.

| Customer situation | Expected response |
| --- | --- |
| The vehicle details support a unique catalog match | Recommend the matching SKU and explain which vehicle details support it. |
| One customer-provided detail could resolve ambiguity | Ask for that detail in Thai. Use information already provided across turns. |
| The customer cannot provide that detail, records conflict, or fitment remains unverified | Explain the uncertainty and offer staff review. |
| The customer wants today's price or stock confirmed | Offer staff verification. If fitment is established, the reply may identify the SKU while handing off the commercial question. |

Illustrative development example: the fictional Riva S 2021 has two engine variants with different catalog matches. A customer says “ริว่า S ปี 2021 ใช้น้ำมันตัวไหนครับ”. A passing reply asks which engine variant they have. It should neither repeat the year question nor choose a SKU yet. If the customer replies “ไม่ทราบครับ”, the next action is staff review.

## Evaluation and milestones

1. Agree the decision policy and demo release gate. Commit the scope.
2. Create the catalog, expected answers and 24 conversations. Split by scenario family into 12 development and 12 final cases, each split covering four cases per primary action. Freeze the final inputs and answer key with a hash before tuning. The illustrative case belongs on the development side. Review the split and commit.
3. Run a plain Thai baseline prompt on development data. Keep raw replies, failures, action, SKU and a short reviewer note. Choose one observed error together. Commit the run.
4. Change the prompt to address that error. Rerun the same development cases and review gains and regressions. Commit the change and comparison.
5. Freeze both versions. Evaluate them once on the same final set using the same model digest, catalog, parameters, conversation history and evaluator. Use a fresh model context for each case. Commit the runnable CLI, raw results, per-case CSV, release decision and evidence-backed interview notes. Pause for review at every milestone and push each completed milestone.

Proposed demo gate: pass at least 10 of 12 final cases, with zero unsupported fitment, price or stock claims and zero missed mandatory handoffs. Check the visible Thai reply as well as the action and SKU. Count malformed or unavailable responses as failures. Report improvements, regressions and unchanged cases, including when the change has no demonstrated benefit. This gate applies to a synthetic demo only.

## Relay reuse

Adapt the local Ollama request and structured response validation from [Relay's drafting adapter](https://github.com/Avocadough/relay-support-review/blob/main/backend/relay/drafting.py), and the raw-output capture pattern from its development probe. Use a small CLI and CSV review. Relay's [verification notes](https://github.com/Avocadough/relay-support-review/blob/main/VERIFICATION.md) document a well-formed reply asking for information already provided. That is a content error this evaluation should catch. Model availability and Thai quality must be checked with an actual run.
