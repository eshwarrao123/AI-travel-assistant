# AI Tool Usage & External References Disclosure

This document discloses the AI coding assistants and external technical references used during the development, review, and verification of the **AI Travel Assistant** project. The code and documentation were developed with substantial AI-assisted engineering; all tool logic, tests, and live scenario outputs were verified by running the actual code against deterministic fixtures and live provider APIs.

## AI Tools Used

- **ChatGPT**: Used for initial architecture planning, requirements analysis (`PRD.md`, `TRD.md`), prompt design (`prompts/system_prompt.md`), and technical review of edge cases.
- **Cline / Nemotron**: Used for implementation and unit-testing assistance across the core Python agent engine, validation, session provenance, and Phase 1 test suite.
- **Antigravity / Gemini**: Used for independent engineering reviews, Phase 2A Gemini Interactions API integration & connection diagnosis, Phase 2B Groq adapter integration (`GroqChatClient` with `openai/gpt-oss-120b`), and Phase 3 live scenario execution and submission verification.

*(Note: Any temporary utility scripts used during local documentation setup are ordinary developer utilities, not AI coding tools.)*

## External Technical References

- **Groq Console Documentation**:
  - Quickstart & API Reference: `https://console.groq.com/docs/quickstart`, `https://console.groq.com/docs/api-reference`
  - Tool Use & Local Tool Calling: `https://console.groq.com/docs/tool-use/overview`, `https://console.groq.com/docs/tool-use/local-tool-calling`
  - Model Reference (`openai/gpt-oss-120b`): `https://console.groq.com/docs/model/openai/gpt-oss-120b`
- **Google Gemini Developer API Documentation** (for the optional `GeminiInteractionsClient` alternative):
  - Interactions API & API Versions: `https://aistudio.google.com/docs/interactions-overview.md`, `https://aistudio.google.com/docs/api-versions.md`
- **Supplied Assignment Pack**:
  - `ASSIGNMENT.txt`, `START_HERE.txt`, `mock_tools.py`, `hotels.json`, and `example_usage.py` (all unmodified).
