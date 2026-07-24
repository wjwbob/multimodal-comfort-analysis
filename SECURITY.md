# Security and privacy

- Never commit API keys. Configure `OPENAI_API_KEY` in the environment.
- Never add raw participant video, audio, transcripts, identifiers, checkpoints,
  model weights, or consent-restricted outputs.
- Use synthetic or explicitly approved, fully de-identified examples.
- If a credential is committed, revoke it immediately; removing it from the latest
  commit does not remove it from Git history.

Please report security or privacy concerns privately to the repository owner.

