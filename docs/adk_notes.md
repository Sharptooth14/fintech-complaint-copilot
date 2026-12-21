# ADK notes (P4.1 spike)

Checked against **google-adk 2.17.1** (pinned `>=2.17.1,<2.18`, with the `db` extra),
google-genai 3.12.0, litellm 1.114.2 and mcp 2.4.0, on 2026-12-21. Each finding comes from the
installed source and from a live run: a `SequentialAgent` (custom redactor + `LlmAgent` driven by a
scripted fake `BaseLlm`) called the real MCP container, with sessions stored in Postgres. No
Gemini key was needed.

## Decisions

| Question | Answer | Consequence for Phase 4 |
| --- | --- | --- |
| Case id to the MCP server | `McpToolset(header_provider=lambda ctx: {"X-Case-Id": ctx.session.id})`; session id = case id | Verified: `audit_log` rows carry the case id. No argument injection is needed, and the model never sees the case id |
| `output_schema` with tools | Supported. On the Gemini API (not Vertex) ADK adds a `set_model_response` tool and validates its arguments against the schema; the result lands in `output_key` | The investigator uses `output_schema=Findings`; the fallback in the risk table (JSON in the final message) is not needed. **The tool-call limit must not count `set_model_response`** |
| `load_memory` and the product filter | ADK's `load_memory` passes only `query`; `search_memory(app_name, user_id, query)` has no product argument | Use our own function tool named `load_memory(query, tool_context)`: it reads `triage.product` from state and calls `PgVectorMemoryService.search_episodic(product=..., query=...)`. `search_memory` is still implemented (product = none) so the ADK interface holds |
| Memory scope | ADK scopes memory by `user_id` (the analyst) | Episodic memory is shared across analysts and filtered by product; `user_id` is used only for semantic facts |
| `add_session_to_memory` | Abstract; the Runner never calls it on its own | Implemented as a no-op: memory is written only by `writer.py` after an analyst approves or edits, never by the agent |
| Session store | `DatabaseSessionService(db_url, **create_async_engine_kwargs)`; needs an async driver and the `google-adk[db]` extra (greenlet). `postgresql+psycopg://` works because psycopg 3 is async: **no asyncpg** | It runs `create_all` for `sessions`, `events`, `app_states`, `user_states`, `adk_internal_metadata`. Put them in their own schema: migration creates `adk`, service gets `connect_args={"options": "-c search_path=adk"}`. Call `await service.close()` on shutdown (otherwise a ResourceWarning) |
| Root agent | `SequentialAgent` works but warns: *deprecated in favor of Workflow*; `Workflow` is a graph engine that "cannot yet be used as an LlmAgent sub-agent" | Keep `SequentialAgent` on the pinned 2.17.x; revisit in Phase 8 |
| `adk web` with pgvector memory | `--memory_service_uri` / `--session_service_uri` accept custom schemes registered in `<agents_dir>/services.py` | Add `src/services.py` registering `pgvector://` |

## Signatures (2.17.1)

```python
# Agent and model callbacks (sync or async; return None to continue)
before_agent_callback / after_agent_callback(callback_context: CallbackContext) -> types.Content | None
before_model_callback(callback_context, llm_request: LlmRequest) -> LlmResponse | None   # return = skip the model
after_model_callback(callback_context, llm_response: LlmResponse) -> LlmResponse | None
before_tool_callback(tool: BaseTool, args: dict, tool_context: ToolContext) -> dict | None  # return = skip the tool
after_tool_callback(tool, args, tool_context, tool_response: dict) -> dict | None

# Contexts expose .session (.id), .state, .user_id, .agent_name, .invocation_id
# Token counts: LlmResponse.usage_metadata (prompt/candidates token counts) -> collect in
# after_model_callback; after_agent_callback has no token data.

class BaseMemoryService:
    async def add_session_to_memory(self, session: Session) -> None            # abstract
    async def search_memory(self, *, app_name: str, user_id: str, query: str)
        -> SearchMemoryResponse                                                # abstract
    # optional: add_events_to_memory, add_memory, delete_memory
MemoryEntry(content: types.Content, custom_metadata: dict, id, author, timestamp: str | None)

class BaseAgent:  # custom agents (the redactor)
    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]
    # write state with Event(author=..., invocation_id=ctx.invocation_id,
    #                        actions=EventActions(state_delta={...}))

McpToolset(connection_params=StreamableHTTPConnectionParams(url=..., headers=None, timeout=5.0,
           sse_read_timeout=300.0), tool_filter=[...], header_provider=..., tool_list_cache_ttl_seconds=None)
Runner(app_name=..., agent=..., session_service=..., memory_service=...)
runner.run_async(*, user_id, session_id, new_message, state_delta=None, run_config=None, abort_signal=None)
LiteLlm(model="openai/<name>", api_base=..., api_key="not-needed")   # checked in P3.5
```

Instruction templates substitute `{state_key}` from session state (seen working with
`{complaint_redacted}` written by a preceding custom agent).

## `adk eval` (for P5.5)

`adk eval AGENT_MODULE_FILE_PATH [EVAL_SET_FILE_PATH_OR_ID[:case1,case2]]...` with
`--config_file_path`, `--num_runs N`, `--parallelism N` (default 4; use 1 against the free tier),
`--print_detailed_results`, `--eval_storage_uri file://<path>`, `--log_level`,
`--enable_features` / `--disable_features`. `adk eval_set` manages sets; `adk test` runs agent test
JSON files under pytest.

## Found while building the agent (live runs, 2026-12-21)

- **Gemini rejects `additionalProperties` in `response_schema`.** ADK's `set_output_schema` always
  uses `config.response_schema`; our models forbid extra fields, so the API returns 400. Agents
  without tools get the `json_schema_output` before-model callback, which moves the Pydantic schema
  to `response_json_schema` (full JSON Schema). Triage builds its request itself: Gemini gets
  `response_json_schema`, LiteLLM gets the Pydantic class in `response_schema` (it reads only that
  field and turns it into a strict `json_schema` response format). The `set_model_response`
  declaration (tools + schema) is accepted unchanged.
- **`output_key` stores `model_dump()` (Python mode).** `Decimal` money broke JSON in state, so
  `Money` serialises to a string in every mode.
- **Raw complaint never persisted.** The API sends a neutral user message and passes the complaint
  as `temp:complaint_raw` in `run_async(state_delta=...)`; `temp:` keys are applied to the live
  session and stripped before storage (checked in `tests/integration/test_api.py` against the
  `adk` tables). LLM agents use `include_contents="none"` and read only `complaint_redacted`.
- **Chunk ids look like phone numbers.** `cfr-1005.11:7026320729` tripped the PII guard on a tool
  result; digit runs after `:` or `/` are now excluded (test over every manifest chunk id).
- **Overloaded Flash.** The genai SDK's default retry waited minutes on 503s; our client has a
  20 s timeout and explicit attempts, and `FallbackLlm` skips Flash for 120 s after an overload.
- **In-place `args` edits in `before_tool_callback` reach the tool** (same dict), which is how
  `scope_customer` pins `query_transactions` to the triage customer id.
- **`adk web src` lists every package under `src/`** (`api`, `common`, ...) as an app; only
  `copilot` has an `agent.py` and works.
