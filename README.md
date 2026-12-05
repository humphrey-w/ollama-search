# Ollama-Search

A command-line assistant that connects Ollama to SearXNG for web search. It
searches for current information, can fetch pages when search snippets are not
detailed enough, and renders citations to retrieved sources.

## Requirements

- Python 3.10 or later
- Ollama running with the desired model available
- A SearXNG instance with JSON search enabled

Install the application from the project directory:

```bash
python -m pip install -e .
```

By default, the application connects to Ollama at
`http://localhost:11434`, SearXNG at `http://localhost:8080`, and uses the
`llama3.1:8b` model. Set these environment variables or add them to a `.env`
file to change the endpoints or model:

```text
OLLAMA_BASE_URL=http://localhost:11434
SEARXNG_BASE_URL=http://localhost:8080
OLLAMA_MODEL=llama3.1:8b
```

## Usage

Ask a one-shot question:

```bash
ask "What is the latest Linux kernel version?"
```

Start an interactive conversation:

```bash
ask
```

Start a conversation with an initial question:

```bash
ask -c "What is the latest Linux kernel version?"
```

In chat, Enter inserts a newline. Submit with Ctrl+Enter when supported by the
terminal, or use Escape followed by Enter. Type `/help` to see available chat
commands.

Web search is enabled by default. The assistant searches when current evidence
does not support the requested facts and can fetch a result page for more
detail. Source citations link to retrieved pages; use `--no-search` to query
Ollama without web search.

Choose a model or disable Rich formatting with:

```bash
ask --model qwen3:4b "Explain this topic"
ask --plain "Explain this topic"
```
