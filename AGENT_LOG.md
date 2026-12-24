# Agent-assisted engineering log

This checkpoint was developed with AI assistance, as explicitly allowed in the assessment brief. The following records actual implementation and verification performed in the shared workspace; it is not a claim that the candidate personally ran these checks.

- **Instruction:** Implement the checkpoint-specific command-line interface, index both supplied videos once, retrieve each supplied query, test the saved index and document real results without committing videos.
- **Check:** Ran five automated tests on synthetic videos and a deterministic test encoder (5 passed). Then ran the real pretrained CLIP baseline on the two supplied MP4s. Temporarily hid the footage before running the second-process search; it completed using the stored embeddings. Rendered the contact sheet and visually inspected every selected frame.
- **Decision:** Keep exact full-frame cosine retrieval as the Stage 1 baseline. Q05 selects the earlier bus, so retain that result and record a query wording ablation as evidence of the missing temporal/negation reasoning rather than manually substituting a correct timestamp.

## Checkpoint 2

- **Instruction:** Run the unmodified checkpoint-1 code on all four videos and 13 queries before editing; inspect Q11, record a hypothesis, implement a general local-detail improvement, retain results and quantify tradeoffs.
- **Checks:** Verified frozen stage-1 source against its original archive. Ran its real CLIP inference, examined Q11 and wrote the hypothesis before regional changes. Verified the reused global arrays and metadata matched byte-for-byte. Evaluated the initial grid crop fusion, text/facet ablations, and a motion-crop experiment. Ran the selected regional ensemble with footage hidden and model networking disabled. Rendered paired top-1 evidence from the exact returned timestamps. Ran the expanded automated suite (10 passed).
- **Decision:** Initial crop fusion did not correct Q11 and regressed Q04; retain these actual failed results. Select the fixed conservative grid fusion and caption ensemble, restoring Q04 and bringing Q13 nearer the transition. Do not select motion crops because they added cost without fixing Q11 and worsened Q13. Report qualitative review and costs rather than invented official accuracy. Keep source footage, indexes, model weights and secrets out of the archive.
