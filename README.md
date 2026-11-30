# data-analyst

A conversational data analyst agent built with the [Mistral Agents SDK](https://docs.mistral.ai/studio/agents/getting-started/quickstart).
Give it a link to a CSV, txt or html file in your Google Drive, ask questions in
plain language, and it answers with real numbers from the file.

The agent:

- mounts the `google_drive_mcp` Studio connector, which runs with the Google
  connection of the user who starts the session;
- exposes exactly four fixed tools — `load_file`, `describe_columns`,
  `filter_rows`, `group_by_aggregate` — with no shell, no sandbox and no
  arbitrary code execution;
- keeps the file loaded for the whole session, so follow-ups need no
  re-explaining.

## Local development

```bash
uv sync
uv run --env-file .env python tests/test_tools.py   # pure-function tests, no API key needed
uv run --env-file .env agents info                  # validates the agent definition
uv run --env-file .env agents chat                  # chat locally; set MISTRAL_API_KEY in .env
```

## Deploy

Mistral-managed deployment:

```bash
git push
uvx --python 3.12 --from mistralai-agents agents deploy
```

The deploy builds the pushed commit's Dockerfile and creates a Workflows
managed deployment. Because the agent uses a connector at the default
`run_as` (it acts as the session user), the deployment is hardened
automatically. After it is live, open it in Vibe from the URL the deploy
prints (`https://chat.mistral.ai/managed-agents/data-analyst?...`).

## Files

- `main.py` — the agent and its four tools
- `tests/test_tools.py` — offline tests of the parsing, filtering and aggregation logic
- `Dockerfile`, `.python-version` — build files used by `agents deploy`
