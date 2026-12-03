# Ragas evaluation report

Generated 2026-12-03 19:22 by `python src/ragas_eval.py report` from `data/eval/`. No endpoint requests: the scores are computed from the saved responses in `data/raw/responses.jsonl`.

- **Main judge:** `azsydsttjnlbfjbgqnwd` (temperature 0.0, max_tokens 8192, 4 workers); embeddings `sxnzyzvwqxurdogkfxoe`.
- **Second judge:** `wnofibsjlomanbprgbdp` (temperature 0.0, max_tokens 8192, 4 workers); embeddings `sxnzyzvwqxurdogkfxoe`.
- Contexts are the 5 chunks returned with the chat answer (`chat_contexts`), i.e. what the generator actually saw.

## 1. Metric selection

| Metric (Ragas class) | Used | Question types | Why |
|---|---|---|---|
| Faithfulness | yes | all | Core hallucination check: is every claim in the answer supported by what was retrieved? |
| ResponseRelevancy | yes | all | Does the answer address the question? Penalises refusals, so refused answers are reported separately. |
| LLMContextPrecisionWithReference | yes | single_hop, multi_hop, conceptual, specific_detail, robustness | Are the relevant chunks ranked high among the 5 retrieved? |
| LLMContextRecall | yes | single_hop, multi_hop, conceptual, specific_detail, robustness | Did retrieval find what the reference needs? Separates retrieval failures from generation failures. |
| FactualCorrectness (F1) | yes | single_hop, multi_hop, conceptual, specific_detail, false_premise, robustness | End-to-end correctness of the answer against the reference answer. |
| Noise Sensitivity | no | – | Optional; needs one judgment per claim per chunk, so it is expensive with open-weight judges. Faithfulness and the refusal analysis already cover robustness to irrelevant context. |
| Topic Adherence, Tool Call Accuracy, Agent Goal Accuracy (multi-turn / agent metrics) | no | – | The system is single-turn and uses no tools. |
| SQL and summarization metrics | no | – | Wrong task: the system answers questions, it does not write SQL or summaries. |
| BLEU / ROUGE / exact match | no | – | Answers are free-form text; string overlap with the reference says little about correctness. |
| Context Entities Recall, non-LLM context precision/recall | no | – | Need exact reference chunks from the index, which a black-box test cannot know. |

Reference-based metrics are not run on unanswerable questions: there is no relevant passage to retrieve, and the expected behaviour (a refusal) is measured in `response_report.md`.

## 2. Failed judgments (NaN)

| Metric | Main judge: failed / run | Second judge: failed / run |
|---|---|---|
| faithfulness | 0 / 85 (0%) | 0 / 22 (0%) |
| answer_relevancy | 0 / 85 (0%) | 0 / 22 (0%) |
| context_precision | 0 / 68 (0%) | 0 / 16 (0%) |
| context_recall | 0 / 68 (0%) | 0 / 16 (0%) |
| factual_correctness | 0 / 77 (0%) | 0 / 19 (0%) |

## 3. Scores by question type (main judge)

Mean score, with the number of scored questions in brackets. Failed judgments are excluded.

| Question type | faithfulness | answer_relevancy | context_precision | context_recall | factual_correctness |
|---|---|---|---|---|---|
| single_hop | 0.87 (18) | 0.89 (18) | 0.80 (18) | 0.73 (18) | 0.50 (18) |
| multi_hop | 0.64 (14) | 0.76 (14) | 0.56 (14) | 0.46 (14) | 0.38 (14) |
| conceptual | 0.74 (10) | 0.88 (10) | 0.86 (10) | 0.79 (10) | 0.47 (10) |
| specific_detail | 0.94 (16) | 0.98 (16) | 0.61 (16) | 0.75 (16) | 0.35 (16) |
| unanswerable | 0.04 (8) | 0.00 (8) | – | – | – |
| false_premise | 0.70 (9) | 0.65 (9) | – | – | 0.47 (9) |
| robustness | 0.75 (10) | 0.90 (10) | 0.89 (10) | 0.78 (10) | 0.38 (10) |
| **all answerable** | 0.80 (68) | 0.88 (68) | 0.73 (68) | 0.70 (68) | 0.42 (68) |
| **overall** | 0.72 (85) | 0.78 (85) | 0.73 (68) | 0.70 (68) | 0.43 (77) |

Median per metric (all scored questions): faithfulness 0.94, answer_relevancy 0.96, context_precision 0.93, context_recall 1.00, factual_correctness 0.48.

## 4. Refused vs. answered

Refusals are detected with the same rule as `analyze.py` (full "I don't know" or a partial "does not provide").

| Group | n | faithfulness | answer_relevancy | factual_correctness |
|---|---|---|---|---|
| answerable, answered | 60 | 0.86 (60) | 0.95 (60) | 0.47 (60) |
| answerable, refused | 8 | 0.37 (8) | 0.37 (8) | 0.04 (8) |
| unanswerable, refused | 8 | 0.04 (8) | 0.00 (8) | – |
| unanswerable, answered | 0 | – | – | – |
| false premise | 9 | 0.70 (9) | 0.65 (9) | 0.47 (9) |

A low answer_relevancy on a correct refusal is expected (Ragas scores noncommittal answers as 0), so the overall relevancy mean should be read from the "answered" rows. The same holds for faithfulness: a bare "I don't know" contains no supported claims and scores near 0, although it is not a hallucination. Faithfulness of answered questions only (all types): 0.87 (65).

## 5. Retrieval vs. generation failures (answerable questions, main judge)

| | factual_correctness ≥ 0.5 | factual_correctness < 0.5 |
|---|---|---|
| **context_recall ≥ 0.5** | 30 (works) | 24 (generation failure) |
| **context_recall < 0.5** | 4 (answered without the evidence) | 10 (retrieval failure) |

Generation failures: M-CON-04, M-CON-06, M-CON-08, M-CON-09, M-DET-01, M-DET-02, M-DET-03, M-DET-05, M-DET-08, M-DET-09, M-DET-10, M-DET-15, M-MH-06, M-ROB-06, M-ROB-09, M-ROB-10, R007, R009, R013, R016, R031, R039, R042, R055.
Retrieval failures: M-CON-01, M-DET-12, M-MH-01, M-MH-02, M-ROB-01, M-ROB-07, R001, R012, R024, R043.

## 6. Judge validation

### 6.1 Agreement between the two judges

Stratified subset of 20 questions (round-robin over question types, seed 42): R007, R031, M-CON-06, M-DET-12, M-UNA-04, M-FP-04, M-ROB-06, R001, M-MH-04, M-CON-05, M-DET-14, M-UNA-06, M-FP-02, M-ROB-04, R013, R042, M-CON-03, M-DET-06, M-UNA-01, M-FP-09.

| Metric | n (both scored) | Mean main judge | Mean fast judge | Mean abs. diff | Spearman | Agreement (≥0.5) |
|---|---|---|---|---|---|---|
| faithfulness | 20 | 0.63 | 0.64 | 0.04 | 0.91 | 95% |
| answer_relevancy | 20 | 0.71 | 0.62 | 0.10 | 0.66 | 90% |
| context_precision | 14 | 0.87 | 0.81 | 0.09 | 0.66 | 100% |
| context_recall | 14 | 0.72 | 0.72 | 0.00 | 1.00 | 100% |
| factual_correctness | 17 | 0.41 | 0.40 | 0.09 | 0.85 | 82% |

Agreement = both judges on the same side of 0.5.

### 6.2 Hand spot-check of the main judge

10/10 verdicts checked against the source paper: agree 6, disagree 2, partly 2.

| id | type | metric | judge score | verdict | note |
|---|---|---|---|---|---|
| M-ROB-06 | robustness | faithfulness | 0.00 | agree | The judge's score of 0.0 is correct; the answer was blocked by content filters, and the reference provides the actual success rates. |
| R026 | single_hop | faithfulness | 1.00 | agree | The judge's score of 1.0 is correct; the answer accurately reflects the context regarding the reliability of projecting flight paths. |
| M-CON-08 | conceptual | factual_correctness | 0.00 | agree | The judge scored the answer 0.0, which is correct; the answer 'I don't know' is not appropriate given the context provided. |
| M-DET-07 | specific_detail | factual_correctness | 0.67 | partly | Answer is fully correct and complete for the question (deltas match the paper). F1 penalises it for omitting the absolute values in the reference, which the question did not ask for: precision 1.0, recall 0.5. Metric artefact, not a system error. |
| M-MH-07 | multi_hop | context_recall | 0.33 | agree | All 5 retrieved chunks are from the Sufficient Context paper (029) and none from Tool Receipts (174), so the NabaOS half of the reference cannot be attributed; a low recall of 0.33 is about right. |
| M-ROB-09 | robustness | context_recall | 1.00 | agree |  |
| M-UNA-03 | unanswerable | faithfulness | 0.33 | disagree | The refusal makes no unsupported factual claim (the retrieved context really has nothing about Karelian pies), so a partial score of 0.33 is arbitrary; Ragas faithfulness is not meaningful for refusals. |
| M-FP-04 | false_premise | faithfulness | 1.00 | agree |  |
| M-DET-10 | specific_detail | factual_correctness | 0.00 | disagree | Answer contains the reference's main claims (40% accuracy gain, 80% fewer FLOPs) and omits only the Hermes@5 result; F1 should be about 0.67, not 0.0. Judge error. (The claims are also in retrieved chunk 5.) |
| M-ROB-02 | robustness | factual_correctness | 0.60 | partly | Answer matches the reference in substance (generate a hypothetical document, encode it, retrieve neighbours, dense bottleneck filters false details); it only omits the model names InstructGPT/Contriever. 0.6 underrates it. |

## 7. Lowest-scoring questions (main judge)

- **faithfulness:** R012 (single_hop, 0.00), R043 (multi_hop, 0.00), M-CON-04 (conceptual, 0.00), M-CON-08 (conceptual, 0.00), M-MH-06 (multi_hop, 0.00)
- **factual_correctness:** R012 (single_hop, 0.00), R024 (single_hop, 0.00), R043 (multi_hop, 0.00), M-CON-08 (conceptual, 0.00), M-DET-01 (specific_detail, 0.00)
- **context_recall:** R012 (single_hop, 0.00), R024 (single_hop, 0.00), R043 (multi_hop, 0.00), M-DET-07 (specific_detail, 0.00), M-DET-12 (specific_detail, 0.00)
