# Single Agent vs Multi-Agent

Runs the same question through one tool-calling agent and through a manager with two helper agents, then compares how many tokens each used. Written directly on the Groq API, with no agent framework.

## How it works

1. The single agent has both tools, web search and a calculator, and decides which to call.
2. In the multi-agent version, a manager picks the next step: ask the search helper, ask the maths helper, or finish.
3. Each helper has one tool. It sees only the task the manager writes, not the original question.
4. Helper replies are saved to `notes.md`. The manager reads the question and the notes again on every turn.
5. Every agent gets at most 5 turns. A helper or the single agent then has to answer with what it has.
6. Calls, input tokens and output tokens are counted per agent and printed side by side.

Search results are cached during a run, so an identical query returns the same result to both systems. The calculator parses the expression instead of using `eval()`.

## Single agent

```mermaid
flowchart LR
    Q["Question"] --> A["Agent<br/>max 5 turns"]
    A <--> S["web_search<br/>Tavily"]
    A <--> C["calculator"]
    A --> R["Answer"]
```

## Multi-agent

```mermaid
flowchart LR
    Q["Question"] --> M["Manager<br/>max 5 turns"]
    M -- "search task" --> S["Search helper"]
    M -- "maths task" --> H["Maths helper"]
    S <--> T["web_search<br/>Tavily"]
    H <--> C["calculator"]
    S -- "reply" --> N[("notes.md")]
    H -- "reply" --> N
    N -- "read every turn" --> M
    M -- "finish" --> R["Answer"]
```

## Example output

A real run with the default question. `[...]` marks where the single agent's long answer was cut.

```text
Model: openai/gpt-oss-120b
Question: Find the current populations of India and Japan. How many times larger is India's? If India grows 0.9% a year for 5 years, what will its population be, and what is the difference from Japan's population today?

=== Single agent ===
  [single] web_search({"query":"current population of India 2023"})
  [single] web_search({"query":"current population of Japan 2023"})
  [single] calculator({"expression":"(1.009)**5"})
  [single] calculator({"expression":"1.438069596e9 * 1.0458173228640484"})
  [single] calculator({"expression":"1.438069596e9 / 124.352e6"})
  [single] malformed output, asking again (tokens not counted)
  [single] malformed output, asking again (tokens not counted)

**Current populations (2023)**  
- **India:** ≈ 1.438 billion people (1 438 069 596) – source: PopulationPyramid.net (2023).  
- **Japan:** ≈ 124.352 million people (124 352 000) – source: Statistics Bureau of Japan, “Current Population Estimates as of 1 Oct 2023”.

[...]

So, after five years India would have **about 1.38 billion more people** than Japan has right now.

[...]

=== Multi-agent ===
  [manager] ask_search: Search for the most recent reliable estimates of the current total population of India and the current total population of Japan (preferably 2023 or the latest year available). Provide the numbers in plain numeric form (e.g., 1,416,000,000).
  [search] web_search({"query":"India population 2023 estimate"})
  [search] web_search({"query":"Japan population 2023 estimate"})
  [manager] ask_maths_llm: Using the provided numbers: India population = 1,428,627,663; Japan population = 124,352,000; annual growth rate for India = 0.9% (0.009 as a decimal); period = 5 years. Calculate: 1) How many times larger India's population is than Japan's (India/Japan). 2) India's population after 5 years of 0.9% annual compound growth. 3) The difference between that future Indian population and Japan's current population. Provide results rounded to two decimal places for the ratio and to the nearest whole person for the population figures and difference.
  [maths] calculator({"expression":"1428627663 / 124352000"})
  [maths] calculator({"expression":"(1+0.009)**5"})
  [maths] calculator({"expression":"1428627663 * (1+0.009)**5"})
  [maths] calculator({"expression":"1494083558 - 124352000"})
  [manager] finish: 

Current population estimates (2023):
- India: 1,428,627,663 people
- Japan: 124,352,000 people

India’s population is about 11.49 times larger than Japan’s (rounded to two decimal places).

If India grows at 0.9 % per year compounded for 5 years, its population will be approximately 1,494,083,558 people (rounded to the nearest person).

The difference between that future Indian population and Japan’s current population is about 1,369,731,558 people.

=== Token usage ===

                      calls    input   output    total
SINGLE TOTAL              6     6237     1426     7663
  manager                 3     1525      933     2458
  search                  3     2148      439     2587
  maths                   5     2065      616     2681
MULTI TOTAL              11     5738     1988     7726

The multi-agent system used more: 63 extra tokens (1.01x).
```

In this run the totals were almost the same, but the multi-agent system made 11 calls against 6. The single agent also had two malformed replies that were retried, and those tokens are not counted, so its real usage was a little higher. The two systems found different population figures for India, which is why their answers differ. This is one run, so the numbers will change from run to run.

## Stack

- Groq API (`openai/gpt-oss-120b`)
- Tavily search API
- Python, no agent framework

## Run it

Needs [uv](https://docs.astral.sh/uv/), a Groq API key and a Tavily API key.

```bash
git clone https://github.com/MalleshKumar-jpg/llm-agent-workflows.git
cd llm-agent-workflows/single-vs-multi
echo "GROQ_API_KEY=your_key_here" > .env
echo "TAVILY_API_KEY=your_key_here" >> .env
```

```bash
uv run multiagent
```

To ask your own question:

```bash
uv run multiagent "your question here"
```
