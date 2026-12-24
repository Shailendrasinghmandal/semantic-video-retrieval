# Agent-assisted engineering log

This checkpoint was developed with AI assistance, as explicitly allowed in the assessment brief. The following records actual implementation and verification performed in the shared workspace; it is not a claim that the candidate personally ran these checks.

- **Instruction:** Implement the checkpoint-specific command-line interface, index both supplied videos once, retrieve each supplied query, test the saved index and document real results without committing videos.
- **Check:** Ran five automated tests on synthetic videos and a deterministic test encoder (5 passed). Then ran the real pretrained CLIP baseline on the two supplied MP4s. Temporarily hid the footage before running the second-process search; it completed using the stored embeddings. Rendered the contact sheet and visually inspected every selected frame.
- **Decision:** Keep exact full-frame cosine retrieval as the Stage 1 baseline. Q05 selects the earlier bus, so retain that result and record a query wording ablation as evidence of the missing temporal/negation reasoning rather than manually substituting a correct timestamp.
