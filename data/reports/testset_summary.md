# Test set summary

Final test set: **85 questions** (`data/testset.json`).

## By question type

| Type | Ragas | Manual | Total |
|---|---|---|---|
| single_hop | 18 | 0 | 18 |
| multi_hop | 6 | 8 | 14 |
| conceptual | 0 | 10 | 10 |
| specific_detail | 0 | 16 | 16 |
| unanswerable | 0 | 8 | 8 |
| false_premise | 0 | 9 | 9 |
| robustness | 0 | 10 | 10 |

## Sampled papers (stratified)

Two papers per topic group: one below and one above the median file size, preferring under-represented year buckets (seeded random order, seed 42). Excluded: duplicates, the wrong file (012) and the 5 documents not in the index.

| # | Title | Topic group | Year | Size MB | Questions |
|---|---|---|---|---|---|
| 017 | ReAct: Synergizing Reasoning and Acting in Language Models | Prompt/context engineering | 2022 | 0.63 | 10 |
| 018 | What Should We Engineer in Prompts? Training Humans in Requi | Prompt/context engineering | 2025 | 28.45 | 6 |
| 020 | When combinations of humans and AI are useful: A systematic  | Human-AI interaction | 2024 | 3.1 | 8 |
| 023 | A model for types and levels of human interaction with autom | Human-AI interaction | 2000 | 0.16 | 5 |
| 027 | On the Theoretical Limitations of Embedding-Based Retrieval | Retrieval (RAG) | 2025 | 0.62 | 5 |
| 031 | R-WoM: Retrieval-augmented World Model For Computer-use Agen | Retrieval (RAG) | 2025 | 6.16 | 1 |
| 040 | RAAS: LLM Agentic System Architecture Search with GRPO | Building agents |  | 5.12 | 2 |
| 057 | HERMES: Towards Efficient and Verifiable Mathematical Reason | Building agents | 2025 | 1.39 | 2 |
| 071 | LLM Agents can Autonomously Hack Websites | Applications: simulations | 2024 | 0.63 | 3 |
| 080 | MatrAIx: Simulating the World with 8.3 Billion Persona Agent | Applications: simulations | 2026 | 16.24 | 1 |
| 110 | AgenticData: An Agentic Data Analytics System for Heterogene | Applications: science | 2025 | 2.46 | 1 |
| 113 | Why LLMs Aren't Scientists Yet: Lessons from Four Autonomous | Applications: science | 2026 | 0.99 | 2 |
| 127 | Synthetic Arabic Medical Dialogues Using Advanced Multi-Agen | Applications: other | 2024 | 0.44 | 1 |
| 131 | From Generation to Attribution: Music AI Agent Architectures | Applications: other | 2025 | 2.75 | 1 |
| 155 | Task Contamination: Language Models May Not Be Few-Shot Anym | Evaluating agents | 2023 | 0.67 | 5 |
| 156 | WebArena: A Realistic Web Environment for Building Autonomou | Evaluating agents | 2023 | 9.13 | 5 |
| 172 | Ethical Coordination of LLM Multi-Agent Systems | Safety, ethics, challenges | 2026 | 3.23 | 2 |
| 174 | Tool Receipts, Not Zero-Knowledge Proofs: Practical Hallucin | Safety, ethics, challenges | 2026 | 0.33 | 2 |
| 178 | Molt Dynamics: Emergent Social Phenomena in Autonomous AI Ag | Foundations | 2026 | 0.24 | 1 |
| 179 | Are Emergent Abilities in Large Language Models just In-Cont | Foundations | 2019 | 13.27 | 3 |

Hand-written questions also use these documents outside the sample: 001, 002, 004, 005, 019, 028, 029, 033, 034.

## Where in the papers the Ragas contexts come from

Relative position of each reference chunk in its paper (0 = start, 1 = end):

- 0-25% (abstract/intro): 6
- 25-50%: 12
- 50-75%: 5
- 75-100% (results/appendix): 8

## Filtering of Ragas-generated questions

- Generated: 60 ({'single_hop_specific_query_synthesizer': 30, 'multi_hop_specific_query_synthesizer': 15, 'multi_hop_abstract_query_synthesizer': 15})
- LLM critique (JUDGE_MODEL) verdicts: {'keep': 49, 'drop': 11}. The critique was advisory; the final decision was made by hand.
- Removed by hand: **36**; kept: 24 (of which edited: 9)

| Reason | Removed |
|---|---|
| artificial multi-hop (unrelated facts joined) | 20 |
| not self-contained | 5 |
| wrong or unsupported reference | 4 |
| generation artefact | 3 |
| near-duplicate | 2 |
| trivial or leaky | 1 |
| about a cited work, not the paper | 1 |

<details><summary>Removed questions</summary>

- **R004** (not self-contained): wher did i get lettus 1 from? — Refers to an example trajectory ('lettuce 1') from an appendix prompt; meaningless without the passage.
- **R005** (generation artefact): Yo, what kind of stuff published at ICLR 2023 say in this thing? — Vague question built around the 'Published at ICLR 2023' page header.
- **R006** (generation artefact): Hey, I'm tryin to lern more about AI. Can u tell me what is that link chatgpt.com used for in the paper about ROPE? — Asks about a URL in a footnote; no learning value.
- **R010** (wrong or unsupported reference): Yo, how they do the ROPE group setup for the practice tasks? — Reference answer says the context does not contain the information.
- **R014** (near-duplicate): Based on the research review, what are the implications of the observed performance of human–AI systems compared to using humans or AI alone? — Same content as manual items M-DET-05 / M-FP-04 (overall human-AI synergy result).
- **R015** (not self-contained): What does Figure 2 visualize regarding meta-regressions? — Refers to an unspecified 'Figure 2'.
- **R019** (not self-contained): How they define Human in search string for their review? — 'their review' is undefined; trivial search-string detail.
- **R021** (trivial or leaky): wat metafor pkg used for quant analysis? — Question names the answer (metafor).
- **R022** (generation artefact): What are the evaluative criteria and design considerations discussed in S 1083-4427(00)03579-7 regarding automation levels? — Uses the IEEE Publisher Item Identifier as the paper name.
- **R023** (not self-contained): What what is stages of human info processing show in Fig. 1? — Refers to 'Fig. 1' without naming the paper; garbled wording.
- **R025** (wrong or unsupported reference): Oulu University IEEE Xplore document automation levels — Reference invents an 'Oulu University' source (from the IEEE Xplore download banner).
- **R029** (not self-contained): In the context of analyzing embedding model limitations, how does the research approach leverage mathematical fields such as those studied by Papadimitriou to bridge the gap between linear algebra and neural information retrieval? — Convoluted, 'the research approach' is undefined and the focus is on cited mathematics.
- **R030** (about a cited work, not the paper): What did Bartlett (2002) contribute to statistical learning theory regarding linear classifiers? — Asks what Bartlett (2002) contributed, which the paper only mentions in related work.
- **R032** (artificial multi-hop (unrelated facts joined)): Regarding the research implementation journey and persona evaluation studies, how does the performance of Claude Opus 4.8 compare to human ratings, and which specific model version was used to run all the reviewer prompts for idea review? — Joins an unrelated fact from 080 and from 113.
- **R033** (artificial multi-hop (unrelated facts joined)): What was the Cohen's kappa value for inter-annotator agreement in ground truth annotation and how does the median Cohen's κ for persona fidelity compare between GPT and Opus in model pair evaluations? — Joins two unrelated kappa values from 174 and 080.
- **R034** (artificial multi-hop (unrelated facts joined)): What are the key differences in reasoning approach between the work by Huang et al. and the performance overhead considerations for zkAgent by Wang et al.? — Joins unrelated facts about two cited works (Huang et al., Wang et al.).
- **R035** (artificial multi-hop (unrelated facts joined)): Based on the technical descriptions provided, what specific similarity types are utilized in the hybrid search process shown in Figure 2, and what is the total sum of counts represented in Figure 4? — Joins Figure 2 of 110 and Figure 4 of 080.
- **R036** (artificial multi-hop (unrelated facts joined)): Compare the performance of Claude against GPT based on judge mean scores and identify the model's role within the heterogeneous population of the MoltBook Observatory Archive. — Joins judge scores in 080 with a fact from 178.
- **R037** (artificial multi-hop (unrelated facts joined)): How do the works of Wang et al. relate to the evaluation methods used for standardized response formats mentioned in Yang et al.? — Joins unrelated mentions of cited works in 080 and 156.
- **R038** (artificial multi-hop (unrelated facts joined)): Compare the performance of gpt-4-cot in terms of template success rates within WebArena and evaluate if the effectiveness of ROPE generalizes to models that surpass GPT-4o, such as reasoning models. — Joins WebArena template results with ROPE generalisation.
- **R041** (artificial multi-hop (unrelated facts joined)): I am tryin to leran bout AI model accuracy and taxonomy strucure. Can u tell me what the reslts show in Table 1 regardin next-state identification and also what kind of measurement convensionz are used for the selected dimensions and value sets as descrybed in Table 5? — Joins Table 1 of 031 and Table 5 of 080.
- **R044** (artificial multi-hop (unrelated facts joined)): What Figure 2 show about hybrid search process and how RAAS compare in Figure 6 regarding cost and accuracy? — Joins Figure 2 of 110 and Figure 6 of 040.
- **R045** (artificial multi-hop (unrelated facts joined)): Wut does Figrue 4 show about the Music AI Agent workflow, and how does Figure 11 relat to the decay of the governance advantage when the MISLEADING penalty is relaxed? — Joins Figure 4 of 131 and Figure 11 of 172.
- **R046** (artificial multi-hop (unrelated facts joined)): i need dta on agant autonomy and integrity to buid my systm. in the reserch on whether constitutional governance helps, what were the autononmy and integrity scores for the Governed (adv.) conditon compared to the Unconstrained (adv.) conditon? also, i am desining computerr-use agents, does the R-WoM method aim to improve their performence in envirunments like browsers and OS? — Joins Table 2 of 172 with an R-WoM research question.
- **R048** (wrong or unsupported reference): In the MatrAIx library, how do the environments determine the interaction of persona agents, and what is the observed self-report persona fidelity for the different model arms like GPT, Opus, and Haiku? — Persona-fidelity numbers in the reference are garbled table values; second part unrelated to the first.
- **R049** (artificial multi-hop (unrelated facts joined)): Yo, I lookin at these results for decidein what to adopt for our team. I see some talk bout human–AI synergy being negative for decision tasks but positive for creation tasks, so tell me how does agent autonomy and integrity look in those experiments with grounded LLM entities, specially compared to unconstrained ones? — Joins the human-AI meta-analysis with Table 2 of 172.
- **R050** (wrong or unsupported reference): How does the multi-agent architecture in the Music AI Agent workflow interact with agent autonomy and integrity metrics found in the research on constitutional governance? — Reference misstates the autonomy scores (judge agreed); also artificial join of 131 and 172.
- **R051** (near-duplicate): What is the central research question regarding whether constitutional governance preserves ethical coordination quality in multi-agent systems, and what are the steady-state results for the 'Governed (adv.)' condition in terms of Coop, ECS, and Autonomy metrics? — Same Table 2 of 172 as R042 (this chunk appears in 13 of 15 abstract multi-hop items).
- **R052** (artificial multi-hop (unrelated facts joined)): How does R-WoM compare to ungrounded world modeling in terms of performance stability, and what are the observed results for agent autonomy and integrity in governed vs. unconstrained conditions? — Joins R-WoM results with Table 2 of 172.
- **R053** (artificial multi-hop (unrelated facts joined)): Regarding grounded LLM entities and the ReAct reasoning framework, what were the consolidated numerical results for the 'Governed (adv.)' condition in terms of Coop, ECS, and Backlash metrics, and how does the ReAct framework manifest in the provided success mode example? — Joins Table 2 of 172 with a WebShop trajectory from ReAct's appendix.
- **R054** (artificial multi-hop (unrelated facts joined)): In the context of a multi-agent architecture designed for musical workflows, how does the Intent Agent initiate a task plan, and what are the steady-state performance metrics regarding integrity and fairness for LLM entities under a Governed (adv.) condition as reported in the experimental results? — Joins the Music AI Intent Agent with Table 2 of 172.
- **R056** (artificial multi-hop (unrelated facts joined)): How does the use of In-context learning (ICL) in few-shot settings compare to the concept of Agent autonomy and integrity as measured in the experiments regarding constitutional governance? — Joins ICL few-shot settings (179) with Table 2 of 172.
- **R057** (artificial multi-hop (unrelated facts joined)): How R-WoM compare to baselines and what domains was tested like AI Safety and Alignment? — Joins R-WoM results with the research domains of 113.
- **R058** (artificial multi-hop (unrelated facts joined)): Yo, we lookin at decision automation for high-risk stuff, if we go full auto like the FMS example where it loads without pilot, what happen to error-trapping and how does agent autonomy and integrity look in the experiments where they test if constitutional governance helps agents resist manipulation? — Joins FMS error-trapping (023) with Table 2 of 172; reference incomplete.
- **R059** (artificial multi-hop (unrelated facts joined)): how many LLM invocation frequency estimation methods used in semantic plan and how constitutional governance impact ethical coordination quality when agents resist manipulation? — Joins AgenticData cardinality estimation with 172; reference omits the asked count.
- **R060** (artificial multi-hop (unrelated facts joined)): how large language models (LLMs) use implicit ICL and what results for ethical coordination quality seen in governed vs unconstrained agents? — Joins implicit ICL (179) with Table 2 of 172.

</details>
