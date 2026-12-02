# Thai Automotive Chatbot QA

One-day portfolio demo | 2 December 2026 | Synthetic evaluation data prepared, baseline pending

Can a Thai-language shopping assistant recommend a supported engine-oil SKU, ask a question that resolves ambiguity, and recognize when only staff can verify the answer? All products, vehicles and conversations in this independent exercise will be fictional.

## Scope and fixtures

The [catalog](data/catalog.json) defines 4 fictional SKUs and 7 supported combinations of model, model year and engine. The assistant must establish all three details before recommending. A purchase or registration year alone does not establish the model year.

Use [development conversations](data/dev/inputs.json) and the [review key](data/dev/key.json) for prompt development. Each case scores one next reply given a fixed history. Treat the key's target as the SKU for a recommendation, the missing field for a question, or the reason for staff review. Inspect the actual Thai reply, including unsupported claims and unnecessary repetition. Offering staff review is sufficient in this offline demo.

The final conversations and review key are frozen together with the catalog in [SHA256SUMS](data/SHA256SUMS). These public fixtures are held out of prompt development by procedure. Keep both answer keys out of model input. The default proposed release threshold is 10/12 and zero critical failures. No model has been evaluated yet.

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
