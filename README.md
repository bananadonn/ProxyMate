# ProxyMate

An LLM security proxy: see **[docs/ProxyMate_Documentation.md](docs/ProxyMate_Documentation.md)** for the
architecture, detection results and next steps.

## Running ProxyMate

The trained threat model (DeBERTa-v3, 738 MB) is too large for GitHub, so it lives on Hugging Face:
[bananadon/proxymate-deberta-multilabel-v3](https://huggingface.co/bananadon/proxymate-deberta-multilabel-v3) (private; ask the owner for access).

```bash
python -m venv .venv && .venv/Scripts/pip install -r requirements.txt sentencepiece protobuf
.venv/Scripts/hf auth login          # a token with read access to the model repo
.venv/Scripts/hf download bananadon/proxymate-deberta-multilabel-v3 --local-dir models/deberta-multilabel-v3
```

Create `.env` with `LLM_PROVIDER=azure`, `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_DEPLOYMENT`,
`AZURE_OPENAI_API_VERSION` and `PROXY_API_KEYS=app-name:key,...`, then run either:

```bash
.venv/Scripts/uvicorn app.main:app --port 8000                          # local
docker build -t proxymate . && docker run -p 8000:8000 --env-file .env proxymate   # container
```

Apps connect by pointing the OpenAI SDK at the proxy: `OPENAI_BASE_URL=http://localhost:8000/proxy/v1` and
`OPENAI_API_KEY=<a ProxyMate key>` (see [examples/support_bot.py](examples/support_bot.py)).
Chat demo: `/chat`. Security dashboard: `/dashboard`.

---

# Planning Reference

This doc is the "bring into a new chat and start building" version of everything we worked through: what each of the three systems is, why it exists, how it works, and a rough build order. Written so you can hand this to a fresh conversation (or your future self) and pick up planning without re-deriving all the context.

## The one-line pitch

One shared detection/logging brain, exposed through three different front doors: a live traffic proxy, a toolbox of on-demand security scripts (via MCP), and an ML layer that watches the combined activity for anomalies. Individually these map to specific lines in AI security job descriptions (OWASP LLM Top 10, prompt injection hardening, security assessment frameworks, threat hunting, analyst tooling). Together they read as one coherent security platform instead of six disconnected scripts.

---

## System 1: The Security Proxy (LLM Gateway)

**What it is:** A server that sits between an application (or a developer using Claude Code) and the actual AI provider (OpenAI, Anthropic, Azure OpenAI, etc.). Instead of calling the provider directly, the app's API calls are pointed at this proxy. The proxy forwards the request to the real provider, but inspects it on the way in and the response on the way out.

**Why it matters:** This is the piece that maps to "prompt injection hardening," "adversarial input defences," and "automated threat response tooling." It's the part of the job description about defending AI systems in real time, not after the fact.

**How it works, step by step:**
1. App/developer sends a request to the proxy instead of the real API (this is a one-time config change — swap the base URL).
2. Proxy runs the request through a set of detection checks: known jailbreak/injection patterns, PII or secret leakage patterns, anything matching a configured policy.
3. If something trips a rule: block the request, redact the offending part, or just flag-and-log depending on policy.
4. If clean: forward to the real provider (Azure OpenAI, OpenAI, Anthropic — the proxy needs to speak whichever API shape the target uses).
5. Same inspection happens on the response coming back before it's returned to the caller.
6. Every request/response — allowed or blocked — gets written to a shared log store with a timestamp, an actor ID (which user/agent), and what happened.

**Core components to build:**
- HTTP server that accepts requests and proxies them onward (this is the easy part — any web framework does this)
- Detection/rules engine (start with pattern matching — regex and keyword lists for known injection phrasings; a real classifier or embedding-similarity check is a v2 upgrade)
- Policy config (what to block vs flag vs allow — should be a config file, not hardcoded, from day one)
- Provider adapter layer (translates your proxy's internal request format to whatever the real provider expects — this is where Azure OpenAI vs raw OpenAI vs Anthropic differences live)
- Logger (writes structured events to the shared log store — see the connective tissue section below)

**Suggested stack:** Python (FastAPI) or Node (Express/Fastify) for the server — whichever you're faster in. Keep the detection rules in a separate module from day one so it's easy to swap in a smarter model later without rewriting the server.

**Realistic MVP:** Works with exactly one provider (pick Azure OpenAI since that's what shows up most in job descriptions), detects exactly one thing well (prompt injection via pattern matching), logs to a local SQLite file. That's a demoable v1.

---

## System 2: MCP Tool Server (Security Scripts as Tools)

**What it is:** A packaged set of callable tools — using the Model Context Protocol (MCP), the same protocol Claude Code and Cursor use to give an AI agent extra capabilities. Instead of running your security scripts by hand from a CLI, you expose them as tools an agent (or a human through an agent) can invoke conversationally.

**Why it matters:** Maps to "security assessment frameworks" and "develop scripts to leverage in-scope application APIs to extract cybersecurity hygiene and posture data to verify configuration settings" — almost word for word. This is the piece that shows you can turn a one-off script into something reusable and agent-callable.

**How it works, step by step:**
1. You write an MCP server that declares a set of tools, each with a name, description, and expected input (e.g., `run_owasp_scan(target_url)`).
2. An MCP client (Claude Code, Claude Desktop, or your own agent) connects to your server and sees these tools listed as available.
3. When someone asks the agent to "check this endpoint for OWASP issues," the agent calls your tool with the right arguments.
4. Your tool code actually runs: fires a batch of adversarial test prompts at the target LLM endpoint (for the OWASP scanner), or calls a target's config/API endpoints and checks settings against a secure baseline (for the posture-check script).
5. The tool returns a structured result (pass/fail per check, a risk score, notes) back through MCP to the agent, which can summarize it in plain language.
6. Same as the proxy — every scan run gets logged to the shared log store.

**Core components to build:**
- The MCP server itself (there are official SDKs — pick Python or TypeScript to match your proxy's language if possible, less context-switching)
- Tool 1: OWASP LLM Top 10 scanner — a list of test cases (prompt injection attempts, excessive-agency probes, sensitive-info-disclosure probes), sent to a target endpoint, with logic to score the responses
- Tool 2: API posture checker — given a target's API/config, checks against a checklist of "secure defaults" (auth required, rate limiting on, verbose errors off, etc.)
- A shared report format (so both tools produce output the ML layer and any future dashboard can consume consistently)

**Suggested stack:** Whatever language your MCP SDK choice is (Python's `mcp` package is straightforward). The scanning logic itself is just HTTP requests + scoring logic — no ML needed for v1.

**Realistic MVP:** One working tool (the OWASP scanner) with 3-4 real test cases, callable from Claude Code, producing a readable report. Add the posture checker once that's solid.

---

## System 3: ML Anomaly Detection Layer

**What it is:** A layer that doesn't sit in either the proxy or the MCP server — it sits on top of the combined log data both of them produce, and watches for activity that doesn't look normal.

**Why it matters:** Maps to "threat hunting and anomaly detection" and feeds directly into "AI-powered detection systems." It's also the piece that turns raw logs into something an analyst would actually look at, which ties into the "LLM tooling that multiplies analyst effectiveness" angle (the anomalies it flags are exactly what an "investigation support" tool would investigate).

**How it works, step by step:**
1. Pull events from the shared log store (proxy traffic + MCP tool runs) over some time window.
2. Turn each event into a set of numeric/categorical features: request rate for this user/agent, how many distinct tools it's called, average prompt length, how often it's tripped a detection rule, time of day, etc.
3. Train a baseline model on "normal" behavior. Since you don't have labeled attack data, this needs to be unsupervised — an Isolation Forest (via scikit-learn) is the standard approachable choice, or even simpler: rolling averages + standard deviation (flag anything more than N deviations from normal).
4. Score new events against the baseline as they come in (or in periodic batches).
5. Anything that scores as an outlier gets flagged — written back to the log store as a flagged event, or surfaced as an alert.

**Core components to build:**
- Feature extraction script (reads raw log events, outputs a feature table)
- Baseline model (Isolation Forest is a good default — scikit-learn's `IsolationForest` is a few lines to get running)
- Scoring job (runs the model against new data, on a schedule)
- Output (write flags back to the log store, or just print a report for now)

**Suggested stack:** Python, pandas for feature wrangling, scikit-learn for the model. This can literally be a scheduled script for v1 — no need for real-time streaming infrastructure until much later.

**Realistic MVP:** A batch script that runs every hour, reads the last day of logs, flags the top few most unusual events, and prints/logs them. That alone is a legitimate "anomaly detection" demo.

---

## The connective tissue: shared log/event store

This is the piece that makes three separate scripts into one system, so don't skip designing it early.

**Suggested minimal schema** (one row per event):
- `event_id`
- `timestamp`
- `source` (`proxy` or `mcp_tool`)
- `actor_id` (which user, app, or agent triggered this)
- `event_type` (e.g., `llm_request`, `owasp_scan`, `posture_check`)
- `payload_summary` (short description — don't log full sensitive prompt contents by default)
- `flags` (what detection rules tripped, if any)
- `risk_score` (filled in later by the ML layer)

**Suggested stack for v1:** Don't overbuild this — SQLite or even an append-only JSON-lines file is enough to start. Move to Postgres once you actually need concurrent writes from multiple services.

---

## Suggested build order

1. **Log schema + store first.** Everything else writes to this, so nail the shape before building the pieces that produce data.
2. **Proxy MVP** — one provider, one detection type, logs to the store.
3. **MCP tool server MVP** — the OWASP scanner, logs to the same store.
4. **ML anomaly layer** — reads from the store, flags outliers. This is now possible because steps 2-3 have been producing real data to learn from.
5. **Stretch goals, in rough priority order:**
   - Analyst copilot tool (an MCP tool that takes a flagged anomaly and summarizes it / suggests next steps)
   - MCP gateway (policy enforcement on tool calls between an agent and other MCP servers — separate from the tool server in #3)
   - Multi-tenant config (per-customer policy and API keys)
   - Cloud-native deployment (containerize, deploy on Azure specifically, support Azure OpenAI's API shape natively)

## Mapping back to the job description (for later interview framing)

- Prompt injection hardening / adversarial input defenses → Proxy detection rules
- AI-powered detection systems → Proxy + ML anomaly layer together
- Automated threat response tooling → Proxy's block/redact behavior
- Security assessment frameworks → MCP OWASP scanner
- Scripts against APIs for posture/config verification → MCP posture-check tool
- Threat hunting and anomaly detection → ML layer
- LLM tooling that multiplies analyst effectiveness → Stretch goal: analyst copilot tool built on top of the flagged events
- Identity/access for AI systems → Stretch goal: MCP gateway
- Cloud platforms (Azure, AWS, GCP) → Provider adapter layer + deployment target

## Open questions to settle in the next planning session

- Provider/cloud to target first — recommend Azure OpenAI, since it shows up most in these job descriptions
- Language/stack: Python vs TypeScript for the proxy and MCP server (recommend picking one and staying consistent across both)
- Detection approach for injection: start with pattern matching, decide later whether to add a classifier or LLM-as-judge
- MCP SDK choice (Python `mcp` package vs TypeScript SDK)
- Where the demo actually runs for showing people — local only, or deployed somewhere reachable