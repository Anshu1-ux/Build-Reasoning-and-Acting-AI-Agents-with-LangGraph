# ReAct: Reasoning and Acting AI Agents with LangGraph

A hands-on implementation of the **ReAct** (Reasoning + Acting) pattern using
[LangGraph](https://www.langchain.com/langgraph) and
[LangChain](https://www.langchain.com/), built while working through the IBM
Skills Network lab *"ReAct: Build Reasoning and Acting AI Agents with
LangGraph."*

## What is ReAct?

ReAct combines three things in a loop:

1. **Reasoning** — the agent thinks step by step about what it needs to do.
2. **Acting** — the agent calls external tools (search, calculators, APIs) to
   gather information or take action.
3. **Observing** — the agent incorporates tool results back into its
   reasoning and decides on the next step.

```
Think -> Act -> Observe -> Think -> Act -> ... -> Final Answer
```

This lets an LLM-based agent go beyond its training-data cutoff and static
knowledge, by pulling in live information and performing calculations or
lookups on demand.

## What's in this repo

```
.
├── notebooks/
│   └── react_langgraph_agent.ipynb   # Original lab notebook (walkthrough + exercises)
├── src/
│   └── react_agent.py                # Consolidated, runnable script version of the agent
├── requirements.txt                  # Pinned dependency versions
├── .env.example                      # Required environment variables
└── README.md
```

### The agent

The graph has two nodes:

- **`agent`** — invokes the LLM (GPT-4o-mini) with the running conversation;
  the model decides whether it has enough information to answer or needs to
  call a tool.
- **`tools`** — executes whatever tool call(s) the model requested and feeds
  the results back into the conversation.

A conditional edge (`should_continue`) routes control between the two nodes
until the model produces a final answer with no further tool calls, at which
point the graph ends.

```
        ┌────────┐   needs tool   ┌────────┐
 START →│ agent  │ ──────────────▶│ tools  │
        └────────┘                └────────┘
             ▲                         │
             └─────────────────────────┘
                    (loop back)
             │
             │ no tool needed
             ▼
            END
```

### Tools implemented

| Tool | Purpose |
|---|---|
| `search_tool` | Live web search via the Tavily API |
| `recommend_clothing` | Rule-based clothing advice from a weather description |
| `calculator_tool` | Safe (AST-based, no `eval` of arbitrary code) math evaluation |
| `news_summarizer_tool` | Uses the LLM to structure/summarize raw news text |

The calculator and news summarizer were built as part of the lab's exercises.

## Setup

```bash
git clone <this-repo-url>
cd <this-repo>
python -m venv .venv && source .venv/bin/activate   # optional but recommended
pip install -r requirements.txt
cp .env.example .env   # then fill in your keys
```

You'll need:

- An **OpenAI API key** (`OPENAI_API_KEY`) — the agent uses `gpt-4o-mini`.
- A **Tavily API key** (`TAVILY_API_KEY`) — free tier available at
  [tavily.com](https://tavily.com) — used for the web search tool.

## Usage

Run the notebook interactively:

```bash
jupyter notebook notebooks/react_langgraph_agent.ipynb
```

Or run the consolidated script directly:

```bash
export OPENAI_API_KEY=...
export TAVILY_API_KEY=...
python src/react_agent.py "What's the weather like in Zurich, and what should I wear based on the temperature?"
```

Example output (abbreviated):

```
================================ Human Message =================================
What's the weather like in Zurich, and what should I wear based on the temperature?
================================== Ai Message ===================================
Tool Calls: search_tool(query="weather in Zurich today")
================================= Tool Message ==================================
[... search results ...]
================================== Ai Message ===================================
Tool Calls: recommend_clothing(weather="...")
================================= Tool Message ==================================
Wear a warm jacket or sweater.
================================== Ai Message ===================================
It's currently ... in Zurich, so I'd recommend wearing a warm jacket or sweater.
```

## Notes on attribution

The notebook in `notebooks/` is IBM Skills Network course material
(© IBM Corporation, authored by Joseph Santarcangelo, Tenzin Migmar, and
Faranak Heidari), included here for personal reference. `src/react_agent.py`
is a cleaned-up, consolidated rewrite of the same logic for easier reuse
outside of a notebook environment. See the notebook itself for the full
lab instructions, explanations, and exercises.

## License

The code in `src/` is provided under the MIT License (see `LICENSE`). The
notebook content in `notebooks/` remains © IBM Corporation and is included
for personal/educational reference — see the copyright notice at the end of
the notebook.
