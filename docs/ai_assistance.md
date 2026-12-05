# Use of AI Tools

The code in this repository was written largely with AI coding assistants working under the author's direction. This page states where AI was involved, so readers do not assume the work was written entirely by hand.

| Tool | When | Role (from the records) |
|---|---|---|
| OpenAI Codex (Windows) | Nov 13–15 | Phase 1 Qwen3-VL-2B scripts, training runs, single-pass scoring of the 3 test clips |
| OpenAI Codex (VS Code extension, server) | Nov 17–21 | Environment setup, 4B inference, video audit, data-collection tools, AI drafts, evaluations E01–E06, the first semi-automatic web system. **No tennis model training.** |
| Claude Code (server) | Nov 21 05:23 – Dec 5 | Web-tool storage features, all server-side training and evaluation code, commentary generators v1–v3.1, statistics, the one-shot official test run, this release |
| Qwen3-VL-4B (as a tool) | Nov 20 | AI analysis drafts for the 18 points. These are drafts, not labels. |
| Claude (as a data generator) | Nov 27 | Synthesised 86 sentence patterns (296 examples) for the commentary QLoRA v2. They were reviewed and approved by a human before training. That model is not in the final system. |
| AI assistance in human evaluation A | Nov 28 | The single rater (the researcher) used AI evaluation assistance. Its scope is not recorded. |
| ChatGPT | Nov 29 | Merged the Windows and server investigation reports into the timeline used as one input to these docs |

**Human contributions**
- Research direction and decisions (see [research/decisions.md](research/decisions.md)).
- Human review and labelling.
- Choosing the final configuration.

**Unknown share**
- How much of the code a human edited is not recorded.

**December (Dec 1–5).** Claude Code also wrote the December code under the author's direction:
- evaluation protocol and scaling runs;
- selection and test-B scripts;
- M1, the 8B feasibility test and the label-audit tool;
- the TC/TS experiment;
- the inference web service and its fixes.

The author made all approvals: downloads, GPU runs, final selection, unblinding, the lob interpretation, and NO-GO for the technique model. The author also did the human reviews (117 + 21 label items, G2 ratings).
