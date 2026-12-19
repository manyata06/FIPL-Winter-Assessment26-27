---
candidate_name: "Manyata Singh"
github_repo: "https://github.com/manyata06/FIPL-Winter-Assessment26-27"
llm_models: ["none"]                # provider, model and purpose, e.g. ["OpenAI gpt-x (solutions)"]. Use ["none"] if no LLM is used.
embedding_model: "none"           # e.g. "bge-small-en". Use "none" if none is used.
retrieval: ["BM25, TF-IDF"]                 # one line, e.g. "BM25 + vector search, top 5"
storage: ["JSON files", "NumPy vectors (when available)"]                 # e.g. ["LanceDB"] or ["JSON files"]
extensions_built: ["smarter_retrieval", "better_testing"]          # optional extras built, from: mcp, graphrag, smarter_retrieval, better_testing, safety, cost_speed
avg_cost_usd_per_ticket: 0.0  # must equal the value in metrics.json
p95_latency_seconds: 1.077     # 95% of tickets complete within this many seconds
---

<!-- WRITE THIS REPORT YOURSELF. Do not use ChatGPT, Claude or any other AI tool to write, rewrite or edit it.
     A spell-checker is fine. Short bullet points and plain English are fine.
     We are assessing your own reasoning, not polished text.

     Rules:
     - Keep the 7 "## N." headings exactly as written, in this order. Do not add ### headings.
     - Stay within each section's word limit (shown in brackets). Code blocks and tables are not counted.
     - About 1,000 words in total is sufficient.
     - Be specific: name real ticket IDs, real numbers and real files from your repository.
     - Delete all comments such as this one before you submit. -->

# Report

## 1. Summary
<!-- [max 80 words] What did you build, and what is the strongest aspect of your solution? -->
- Project: ERP Support Ticket System.
- Developed an AI-based ERP support-ticket assistant.
- Classifies tickets based on solvability, clarity, and module.
- Retrieves relevant historical tickets and solutions.
- Routes complex technical issues to developers.
- Ensures secure access through role-based access control.
## 2. Architecture
<!-- [max 150 words + one diagram]
     The steps and flow of the assistant are your own design. Show them in ONE Mermaid diagram.
     Then, in numbered steps, follow ONE ticket from practice_tickets.json (name its ID) through your system.
     State in one line why you chose this flow over a simpler one. -->
```mermaid
flowchart LR
    A([Start]) --> B[User submits ticket]
    B --> C[Preprocess ticket]
    C --> D[Classify ticket]
    D --> E{Is ticket clear?}
    E -- No --> F[Request missing information]
    E -- Yes --> G[Retrieve historical solutions]
    G --> H[Generate suggested solution]
    H --> I[Check access permissions]
    I --> J([Return response])
```
Example ticket: T-20003
1. Input validation and text preprocessing.
2. Retrieval of similar past tickets, particularly T-10043.
3. Module classification as sales.
4. Solvability assessment.
5. Clarity assessment.
6. Developer routing based on the matching developer-resolved precedent.
7. Technical solution generation and citation selection.
8. Security filtering before output.
## 3. How it decides
<!-- [max 250 words] Bullet points are fine. In a few lines each:
     - R1: can AI handle the ticket? How does your system decide?
     - R2: is the ticket clear? How does your system decide?
     - R4: does it need a developer? How does your system decide?
     - R5: who sees what? How does your CODE prevent anyone except the assigned developer from seeing the fix,
       even if the ticket text asks for it? -->
R1 – Solvability: Uses predefined rules and ticket classification to determine whether AI can handle the issue.
R2 – Clarity: Checks missing information, error codes, and ticket details to identify unclear requests.
R4 – Developer Routing: Uses technical keywords, error codes, and similar past tickets to decide developer escalation.
R5 – Security: Uses role-based access control to ensure only the assigned developer can view technical solutions.

## 4. Finding the right sources
<!-- [max 150 words] How do you find the right past tickets and module notes for a new ticket?
     Why this approach and not a simpler one? -->
- 60 historical tickets in past_tickets.json.
- 5 module notes in data/modules/.
- Historical solutions are converted into searchable chunks.
- BM25 provides keyword-based retrieval.
- Dense retrieval uses Sentence-Transformers with FAISS when available.
- TF-IDF character n-grams are the fallback.
- Exact error-code matches receive an additional score bonus.
- Top retrieved sources are selected for citations.
  
## 5. Techniques and why
<!-- At most 5 rows. One row per important technique or optional extra. Short phrases are fine.
     "Evidence" = a number from testing, or a real ticket ID where the technique made a difference. -->

  
| Technique | Simpler option | Why I chose it | Evidence |
|---|---|---|---|
| Hybrid retrieval | Keyword search only | Combines semantic and keyword matching | T-10001 |
| Rule-based classification | LLM-only classification | More predictable decisions | classification.py |
| Evidence-based developer routing | Keyword-only routing | Uses historical technical precedents | T-10043 |
| Role-based access control | Prompt-based security | Enforces access in application code | test_security.py |
| Optional LLM generation | Mandatory LLM | Provides fallback when API is unavailable | test_pipeline.py |

## 6. Results
<!-- [max 200 words, not counting the table]
     First, the table. The numbers must be EXACTLY the same as in metrics.json. -->
| Metric | Value on practice_tickets |
|---|---|
| solvability_accuracy | 0.95 |
| clarity_f1 |0.8 |
| technical_routing_f1 | 1.0 |
| citation_hit_rate | 0.9333 |
| avg_cost_usd_per_ticket | 0.0 |

<!-- Then: 3 tickets your system got wrong (or nearly wrong). For each one: ticket ID, what happened,
     why, and how you would fix it. If you wrote extra tickets for testing, mention this in one line. -->
- T-20001: Clarity was incorrectly predicted. Improve missing-information detection.
- T-20005: Relevant citation was missing. Improve retrieval accuracy.
- T-20016: Incorrect solvability, clarity, and module predictions. Improve classification rules.

## 7. Limitations and next steps
<!-- [max 150 words] Where does your system fail? What would you do with one more week?
     List any assumptions you made where the instructions were unclear. -->
Limitations:
- Limited historical ticket dataset.
- Rule-based clarity detection.
- Retrieval accuracy depends on available data.

Next Steps:
- Expand the ticket dataset.
- Improve semantic search and classification.
- Add more testing for ambiguous tickets.
