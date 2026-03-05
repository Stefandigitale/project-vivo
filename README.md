# TERMINALE VIVO — CLAUDE.md

## ⚠️ CRITICAL PHILOSOPHY — READ FIRST

**This project is NOT a simulation of the human brain.**

Terminale Vivo builds a **vector space infrastructure** — a structured cognitive environment where **any LLM model** can plug in and use the infrastructure to:
- **Think** — structured reasoning with visualization
- **Remember** — persistent memory across sessions via SQLite
- **Understand context** — relational user profiling that evolves over time
- **Decide what to do** — autonomous background processing and spontaneous thought generation

The goal is to create a **model-agnostic cognitive layer** — an infrastructure that makes any model behave more naturally, more relationally, and more thoughtfully. Not by simulating neurons or brain regions, but by providing the scaffolding (memory, reasoning pipelines, relational awareness) that current LLMs lack out of the box.

Think of it as: **the operating system for AI cognition, not a brain emulator.**

---

## Project Overview

**Name**: Terminale Vivo (part of "Progetto Senza Nome" / The Nameless Project)
**Type**: Terminal-based Python application
**Author**: Steve (stvffo.com) — full-stack developer, Sardinia, Italy
**Stage**: Experimental prototype, iterating from v0.1 to v0.4+
**Related work**: An intermediate language/protocol for human-AI communication (technical specification + philosophical manifesto)

### What it does
A terminal interface that experiments with more natural, human-like AI communication through:
1. **Streaming responses** — real-time token-by-token output, not batch responses
2. **Spontaneous background thoughts** — the system can surface ideas unprompted
3. **Relational user profiling** — builds understanding of the user over time (not just storing facts, but understanding patterns, preferences, communication style)
4. **Reasoning visualization** — shows the model's thinking process transparently
5. **Persistent memory** — SQLite-based storage that survives across sessions
6. **Desktop notifications** — system-level alerts for background processes

---

## Technical Architecture

### Stack
- **Language**: Python 3
- **Database**: SQLite (persistent memory, user profiles, conversation history)
- **LLM Provider**: Anthropic API (Claude models)
- **Interface**: Terminal/CLI (rich text formatting)
- **Concurrency**: asyncio for concurrent I/O (streaming + background tasks)

### Key Technical Decisions

**Two-call reasoning approach**: The original plan was to use Claude's extended thinking API for reasoning visualization. However, extended thinking caused crashes on Claude Haiku (the lightweight model). The solution: a two-call architecture where:
1. First call: generates the reasoning/thinking process
2. Second call: generates the actual response informed by that reasoning

This is more expensive (2x API calls) but works reliably across all model tiers.

**SQLite over external DBs**: Chosen for zero-dependency local operation. The entire cognitive state lives in a single `.db` file — portable, inspectable, no server required.

**Model-agnostic design**: The infrastructure should work with any LLM API. Current implementation uses Claude, but the architecture should not be Claude-specific. Provider abstraction is a priority.

### Version History
- **v0.1**: Basic terminal chat with streaming
- **v0.2**: Added SQLite persistent memory
- **v0.3**: Desktop notifications, concurrent I/O improvements
- **v0.4**: Two-call reasoning visualization (after extended thinking API crashes on Haiku)
- **v0.8**: Full vector space infrastructure — providers/, vettori/, memoria/, profilo/, cognizione/, visualizzazione/

### v0.8 Module Map
```
providers/          → LLM abstraction (Mistral, Anthropic, any future)
vettori/            → embedding, indice, spazio, clustering, navigazione
memoria/            → traccia (Ebbinghaus), recupero, consolidamento, associazioni
profilo/            → grafo (relational), pattern, evoluzione (snapshots)
cognizione/         → contesto (assembler), stato, loop (model-agnostic pipeline)
visualizzazione/    → grafici/ (6 ASCII widgets), dashboard, descrizioni
cervello/           → legacy neural sim (kept) + nuovo stato_emotivo.py vettoriale
```

### Key Architecture Decisions (v0.8)
- **Graceful degradation**: vector space requires numpy; if missing, terminal still works
- **No API key needed for core**: local character n-gram embedding (512-dim) as fallback
- **Model-agnostic loop**: `cognizione/loop.py` works with any Provider implementation
- **Non-destructive integration**: old cervello/ neural sim kept intact, new infra added alongside
- **Dashboard commands**: `/dashboard`, `/mappa`, `/cluster`, `/movimento`, `/vettore_stato`

---

## The Vector Space Concept

The core innovation is treating the AI's cognitive environment as a **navigable vector space** rather than a flat conversation history. This means:

### Memory is not a log — it's a space
Instead of just appending messages to a history, memories exist in a structured space where:
- Related memories cluster together
- Emotional weight affects retrieval priority
- Temporal decay is configurable (recent memories are more accessible but old important ones persist)
- Cross-session connections form naturally

### User profiling is relational, not transactional
The system doesn't just store "user likes X" — it builds a relational model:
- Communication patterns (how does this user express frustration? excitement? confusion?)
- Interaction rhythms (when do they come back? what triggers engagement?)
- Knowledge level tracking (what can I assume they know? what should I explain?)
- Evolving relationship dynamics (trust level, formality, inside references)

### Background cognition
The system can process thoughts asynchronously:
- While waiting for user input, the system can review recent context
- Spontaneous thoughts can emerge from pattern matching across memory
- Background processes can prepare context before the user even asks

---

## The Intermediate Language / Protocol (Related Project)

Terminale Vivo connects to a broader vision: designing an **intermediate language for human-AI communication**. This is not a programming language — it's a protocol that sits between natural language (ambiguous, rich) and machine instructions (precise, rigid).

Key principles:
- Natural enough for non-technical users
- Precise enough to eliminate ambiguity
- Expressive enough to capture complex intentions
- The protocol itself is both a technical specification and a philosophical manifesto

The foundational conversation for this project happened at Le Palmette (Steve's workplace). Conversation transcripts should be preserved to maintain continuity.

---

## Development Constraints

### Hardware
- **Primary machine**: Chromebook 2016 running Linux (Crostini)
- **RAM**: Limited (~2-4GB available)
- **Implications**: Everything must be lightweight. No heavy ML inference locally. All model calls go through API.

### Budget
- Steve is a freelance developer with limited resources
- API costs matter — the two-call approach doubles costs, so efficiency is important
- Prefer Claude Haiku for routine operations, Sonnet/Opus only when reasoning quality demands it

### Philosophy
- **Open source mindset** — this infrastructure should eventually be usable by anyone
- **No corporate AI aesthetics** — the interface should feel raw, honest, terminal-native
- **Retro/cyberpunk sensibility** — Steve has deep roots in terminal aesthetics, CRT vibes, Pip-Boy style
- **Sardinian cultural identity** — the project carries the spirit of building something real from limited resources

---

## Code Conventions

- Python with type hints where practical
- Async-first architecture (asyncio)
- Clear separation between:
  - `infrastructure/` — the vector space, memory, profiling (model-agnostic)
  - `providers/` — LLM API integrations (Claude, potentially others)
  - `interface/` — terminal UI, formatting, notifications
  - `core/` — orchestration, the "cognitive loop"
- SQLite schema should be self-documenting
- Comments in English for code, Italian for user-facing strings
- No heavy dependencies — keep the footprint minimal

---

## Current Priorities

1. **Stabilize the cognitive loop**: streaming + reasoning + memory retrieval working smoothly together
2. **Refine the relational profiling system**: move beyond key-value storage to actual relational modeling
3. **Make it model-agnostic**: abstract the LLM provider so swapping models is trivial
4. **Design the memory vector space**: implement semantic clustering and retrieval, not just chronological storage
5. **Document the protocol**: the intermediate language spec needs to be written down formally

---

## What This Project Is NOT

- ❌ NOT a chatbot wrapper — it's cognitive infrastructure
- ❌ NOT a brain simulation — it's a vector space for augmented AI cognition
- ❌ NOT Claude-specific — it's model-agnostic infrastructure
- ❌ NOT a product (yet) — it's research and experimentation
- ❌ NOT trying to achieve AGI — it's trying to make existing models work better within a structured cognitive environment

## What This Project IS

- ✅ A vector space where any model can think, remember, and understand
- ✅ An experiment in more natural human-AI communication
- ✅ Infrastructure that gives LLMs what they lack: persistence, relational awareness, autonomous thought
- ✅ A bridge between the philosophical question "how should AI think?" and practical engineering
- ✅ A labor of love built on a Chromebook in Sardinia
