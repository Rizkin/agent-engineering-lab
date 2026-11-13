# Glossary

- **ReAct**: loop where the model alternates reasoning with tool calls until it answers.
- **Tool call**: a model request to run a named tool with JSON arguments; its result returns as a `tool` message.
- **Step**: one model request/response; `max_steps` bounds them.
- **Retryable error**: `RetryableToolError`, the only failure retried, with exponential backoff.
- **Seam**: a boundary where behaviour can be swapped or observed in tests (`chat`, `sleep`, tools).
- **Graph state**: the typed dict (`messages`, `steps`, `limit_reached`) that LangGraph nodes read and update; list fields merge through a reducer.
- **Node / edge**: a node is a function that returns a state update; edges (fixed or conditional) pick which node runs next.
- **Reducer**: the function that merges a node's update into a state field (`operator.add` appends messages).
- **Checkpointer**: saves state after each node, keyed by thread id; `InMemorySaver` keeps it in process memory.
- **Thread id**: the key that selects one conversation's checkpointed history; a new id starts empty.
- **RAG**: retrieval-augmented generation; the model calls a search tool and answers from the returned chunks.
- **Chunk**: one paragraph of an article, the unit stored and retrieved (`load_chunks` splits on blank lines).
- **Embedding**: a vector representing a text; similarity is compared as cosine via inner product of normalised vectors.
- **FAISS index**: the vector store searched for nearest neighbours; here a flat inner-product index (`IndexFlatIP`).
- **Citation**: the article name returned with each chunk so the model can attribute its answer.
