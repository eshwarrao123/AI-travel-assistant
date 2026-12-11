# AI Travel Assistant

A deterministic, tool-using hotel search assistant in Python using a custom bounded agent loop with **Groq (`openai/gpt-oss-120b`)** as the active runtime provider and **Google Gemini (`gemini-4-hydrogen`)** as an optional alternative provider.

## Project Structure

- `app.py` — CLI entry point (`python app.py` for live Groq/Gemini mode selected via `AI_PROVIDER`; `python app.py --demo` for offline scripted demo)
- `prompts/system_prompt.md` — Runtime system prompt loaded by the agent
- `travel_assistant/` — Core agent engine (`agent.py`, `llm_client.py`, `groq_client.py`, `gemini_client.py`, `tool_schemas.py`, `tool_executor.py`, `validation.py`, `session.py`, `output.py`, `logging_config.py`)
- `mock_tools.py`, `hotels.json`, `example_usage.py` — Supplied fictional hotel tools and dataset (unmodified)
- `tests/` — Standard-library `unittest` suite (offline, mocked Gemini SDK)
- `artifacts/tool_logs/` — Structured JSON Lines (`.jsonl`) tool execution logs

## Setup (Python 3.12+)

Install the runtime SDK dependencies (`groq`, `google-genai`, and `python-dotenv`):

```bash
pip install -r requirements.txt
```

Tested with Python `3.12.10`, `groq==1.7.0`, `google-genai==3.9.0` (minimum `2.34.0` required for the Interactions API), and `python-dotenv>=1.0.0,<2.0.0`.

## Runtime Configuration

Live interactive mode selects the provider via `AI_PROVIDER` (defaults to `groq`):
- **`AI_PROVIDER=groq`** (active default): authenticates with `GROQ_API_KEY` and uses `GROQ_MODEL` (defaults to `openai/gpt-oss-120b`).
- **`AI_PROVIDER=gemini`** (optional alternative): authenticates with `GEMINI_API_KEY` and uses `GEMINI_MODEL` (defaults to `gemini-4-hydrogen`).

### Option 1: Project-local `.env` file (recommended for local development)

1. Copy the template `.env.example` to `.env` in the project root:
   - **PowerShell**:
     ```powershell
     Copy-Item .env.example .env
     ```
   - **POSIX / bash**:
     ```bash
     cp .env.example .env
     ```
2. Edit `.env` and replace the placeholder with your Groq API key from [Groq Console](https://console.groq.com/keys):
   ```dotenv
   AI_PROVIDER=groq
   GROQ_API_KEY=your_groq_api_key_here
   GROQ_MODEL=openai/gpt-oss-120b
   ```
   To use Gemini instead, set `AI_PROVIDER=gemini` and configure `GEMINI_API_KEY` / `GEMINI_MODEL`.
3. Run the application (`python app.py`). `app.py` calls `load_dotenv(override=False)` once before initializing the selected provider client, so any variables already exported in your shell environment take precedence over `.env`.

### Option 2: Shell environment variables

- **PowerShell**:
  ```powershell
  $env:AI_PROVIDER = "groq"
  $env:GROQ_API_KEY = "your-groq-api-key"
  python app.py
  ```
- **POSIX / bash**:
  ```bash
  export AI_PROVIDER="groq"
  export GROQ_API_KEY="your-groq-api-key"
  python app.py
  ```

### Keeping credentials out of GitHub

- `.gitignore` explicitly ignores `.env` and `.env.*` while allowing `.env.example`.
- Never commit `.env`, paste real keys into `.env.example`, or include API keys in logs, tests, or reports.
- Before committing, verify `.env` is ignored (`git check-ignore -v .env`) and untracked (`git status`).

## Running & Testing

- **Interactive live CLI** (requires `GEMINI_API_KEY`):
  ```bash
  python app.py
  ```
- **Offline scripted demonstration** (uses `FakeLLMClient`, no API key required):
  ```bash
  python app.py --demo
  ```
  Optional flags: `--log-file <path>` and `--overwrite-log` for capturing single-run scenario logs.
- **Original starter tool demonstration**:
  ```bash
  python example_usage.py
  ```
- **Automated unit & integration tests** (offline, no API key required):
  ```bash
  python -m unittest discover -s tests -v
  ```

## Runtime Model & Design Notes

- **Active provider (Groq)**: `openai/gpt-oss-120b` via `groq==1.7.0` Chat Completions (`GroqChatClient`). Chat Completions is stateless per request, so `GroqChatClient` sends the full normalized conversation history (`system`, `user`, `assistant` with `tool_calls`, and `tool` with `tool_call_id` + `name` + JSON `content`) on every call. `openai/gpt-oss-120b` does not support parallel tool calls, so `parallel_tool_calls=False` is configured and `TravelAgent` executes tool calls sequentially.
- **Alternative provider (Gemini)**: `gemini-4-hydrogen` (default; overridable via `GEMINI_MODEL`) via `google-genai` Interactions API (`GeminiInteractionsClient`, `thinking_level="medium"`, `store=True`, `previous_interaction_id` message deltas).
- **Timeouts & error handling**: Both adapters use a 60-second request timeout (`timeout=60.0` in Groq; `types.HttpOptions(timeout=60000)` ms and `interactions.create(timeout=60.0)` s in Gemini) and map SDK/transport exceptions into safe `ProviderError` subclasses without retrying ambiguous timeouts or leaking keys/headers. `GroqChatClient` disables internal SDK retries (`max_retries=0`) and applies bounded retries only for `429` (honoring `Retry-After` up to 20s) and transient `5xx` (excluding `504`).
- **Client-side tool execution**: Automatic SDK tool execution and built-in hosted tools (browser search, code execution, Google Search, Maps) are never exposed; models emit function calls, and `ToolExecutor` validates arguments, enforces session-scoped ID provenance, applies post-search nightly budget filtering, and returns JSON tool results matched by `original_call_id`.
- **Known limitations**: Single room, 1–4 adult guests, INR currency, and fixture dates `2027-01-10` to `2027-01-31` (check-out by `2027-02-01`). Information only (no booking or payments). `openai/gpt-oss-120b` does not support parallel tool calling (requires sequential rounds) and Groq free-tier TPM rate limits can throttle rapid multi-round tool calls without `Retry-After` pacing. Explicit `cachedContents` caching is not supported on `gemini-4-hydrogen`.
