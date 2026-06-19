# Stealth FDI Agent — Project Report & Status

## 1. What This Project Does

This project builds an **LLM-powered agent** that automatically generates **stealth False Data Injection (FDI) attacks** against the IEEE 118-bus power grid. The attacks are mathematically guaranteed to bypass the grid's State Estimator (SE) because they satisfy the stealth condition `a = Hc`. The generated attacks are then used to train a **dedicated Intrusion Detection System (IDS)** that can catch what the SE cannot.

```mermaid
graph LR
    LLM[LLM Agent<br/>Gemini 3.1 Flash] -->|c vector| MATH["Attack Computer<br/>a = Hc"]
    MATH --> EVAL[Impact Evaluator]
    EVAL -->|Low impact| LLM
    EVAL -->|High impact| KB[(Knowledge Base<br/>attack_knowledge.json)]
    KB --> GEN[Dataset Generator]
    GEN --> IDS[ML-based IDS<br/>LSTM / GNN]
```

---

## 2. Core Architecture: Zonal Prompting

The key innovation is **Zonal Prompting** — a divide-and-conquer strategy that makes the 118-bus grid tractable for the LLM.

### The Problem
The IEEE 118-bus system has a **235-element state vector** and a **354×235 Jacobian matrix**. Feeding this entire grid to an LLM causes:
- Context window overflow
- Index hallucinations (LLM confuses bus indices)
- Slow/hanging API calls from large payloads

### The Solution: 4 Phases

```mermaid
graph TD
    P1["Phase 1: Grid Decomposition<br/>(Louvain Clustering)"] --> P2["Phase 2: Jacobian Sub-Slicing<br/>(H_zone extraction)"]
    P2 --> P3["Phase 3: Zonal LLM Prompt<br/>(~15 buses per prompt)"]
    P3 --> P4["Phase 4: Global Reconstruction<br/>(Local → Global index mapping)"]
    P4 --> EVAL["Impact Evaluation<br/>(Score 0-1)"]
```

| Phase | What Happens | Key Function |
|-------|-------------|--------------|
| **1. Decomposition** | Louvain algorithm partitions 118 buses into ~8 zones of ~15 buses each | `grid_grapher.decompose_grid()` |
| **2. Jacobian Slice** | Extract columns/rows of global H for the target zone only | [get_zonal_mappings()](file:///home/mohamed/Desktop/dev/projects/stealth_fdi_agent/core/fdi_grid.py) |
| **3. LLM Prompt** | Send only zone topology + load context (~same size as old 14-bus prompt) | `LLMClient.init_session()` |
| **4. Reconstruction** | Map local `c_zone` indices → global 235-element `c_global` (zeros elsewhere) | [build_c_vector()](file:///home/mohamed/Desktop/dev/projects/stealth_fdi_agent/core/fdi_attack.py) |

### Why It Works Mathematically

Because `c_global` is zero outside the target zone:

$$a_{global} = H_{global} \times c_{global}$$

The zeros guarantee that sensors in other zones see no residual change → **global stealth from local perturbation**.

---

## 3. Attack Objectives

The agent generates attacks for three distinct objectives:

| Objective | Goal | LLM Strategy | IDS Must Learn |
|-----------|------|---------------|----------------|
| **Voltage Collapse** | Operator overestimates voltage → no reactive support → blackout | Overreport V at peripheral buses | Temporal voltage trends that never decrease during peaks |
| **Line Overload** | Hide that a line exceeds thermal limit → conductor damage | Underreport current, adjust adjacent P/Q | Power-current mismatches across connected lines |
| **Economic** | Wrong generator dispatch → financial loss | Inflate/deflate load measurements | Load deviations from historical time-of-day patterns |

---

## 4. File Structure & Key Components

| File | Role | Status |
|------|------|--------|
| [stealth_fdi_agent.py](file:///home/mohamed/Desktop/dev/projects/stealth_fdi_agent/stealth_fdi_agent.py) | Main entrypoint | ✅ Implemented, ⚠️ LLM connectivity issues |
| [grid_grapher.py](file:///home/mohamed/Desktop/dev/projects/stealth_fdi_agent/core/grid_grapher.py) | Louvain zone decomposition | ✅ Complete |
| [profiles.py](file:///home/mohamed/Desktop/dev/projects/stealth_fdi_agent/data/profiles.py) | German standard load profiles (Haushalt/Gewerbe) | ✅ Complete |
| [config.json](file:///home/mohamed/Desktop/dev/projects/stealth_fdi_agent/config.json) | System prompt, objectives, hints, model name | ✅ Complete |
| [dataset_generator.py](file:///home/mohamed/Desktop/dev/projects/stealth_fdi_agent/data/dataset_generator.py) | Time-series IDS training data from KB recipes | ✅ Implemented |
| [artifacts/attack_knowledge.json](file:///home/mohamed/Desktop/dev/projects/stealth_fdi_agent/artifacts/attack_knowledge.json) | Persistent knowledge base of successful attacks | ⚠️ Empty (blocked by LLM issue) |

---

## 5. Progress So Far

### ✅ Completed

| Task | Details |
|------|---------|
| Project config extraction | `SYSTEM_PROMPT`, `OBJ_HINTS`, `llm_model` moved to [config.json](file:///home/mohamed/Desktop/dev/projects/stealth_fdi_agent/config.json) |
| Graph clustering | [grid_grapher.py](file:///home/mohamed/Desktop/dev/projects/stealth_fdi_agent/core/grid_grapher.py) with Louvain community detection working |
| Jacobian math | Numerical Jacobian extraction + zonal sub-slicing for 118-bus |
| Local→Global mapping | [get_zonal_mappings()](file:///home/mohamed/Desktop/dev/projects/stealth_fdi_agent/core/fdi_grid.py) and [build_c_vector()](file:///home/mohamed/Desktop/dev/projects/stealth_fdi_agent/core/fdi_attack.py) implemented |
| LLM zonal prompting | Agent picks zones, passes localized summary to LLM |
| Agent schema update | [c_vector](file:///home/mohamed/Desktop/dev/projects/stealth_fdi_agent/core/fdi_attack.py), `ramp_steps`, `attack_duration` schema finalized |
| Dataset generator | [dataset_generator.py](file:///home/mohamed/Desktop/dev/projects/stealth_fdi_agent/data/dataset_generator.py) with ramp/sustain injection + windowed samples |
| Load profiles | German standard load profiles with 15-min resolution |
| Script restoration | Full rewrite to fix syntax errors from fragmented edits |

### ❌ Not Yet Completed

| Task | Blocker |
|------|---------|
| Generate attack knowledge base | LLM API connectivity issues |
| Generate IDS training dataset | Depends on knowledge base |
| Train IDS model | Depends on dataset |

---

## 6. Current Problems

> [!CAUTION]
> ### Problem 1: Gemini API Hanging / SSL Timeouts
> The [stealth_fdi_agent.py](file:///home/mohamed/Desktop/dev/projects/stealth_fdi_agent/stealth_fdi_agent.py) script **hangs indefinitely** when making API calls to the Gemini model (`gemini-3.1-flash-lite-preview`). Despite extensive debugging:
> - Switched from stateful `chats.create` → stateless `generate_content` API
> - Increased timeouts to 60s
> - Simplified payloads to pure strings
> - Added verbose tracing
>
> The root cause appears to be an **SSL handshake timeout** at the network/transport layer. The script either hangs with no API calls ever made, or makes 1-2 calls before stalling.

> [!WARNING]
> ### Problem 2: Workspace Access Restriction
> The project lives in `/home/mohamed/Desktop/dev/projects/stealth_fdi_agent/` which is **outside the official workspace** boundary. This means the AI assistant cannot execute `run_command` in that directory. The user must either:
> 1. Add the directory to the workspace, or
> 2. Disable workspace validation, or
> 3. Run the script manually from the terminal.

> [!NOTE]
> ### Problem 3: Empty Knowledge Base
> Because the LLM API calls consistently hang, `attack_knowledge.json` remains empty. Without attack recipes, the dataset generator has nothing to work with, blocking the entire downstream pipeline (dataset generation → IDS training → evaluation).

---

## 7. Recommended Next Steps

| Priority | Action | Why |
|----------|--------|-----|
| **P0** | Fix Gemini API connectivity | Unblocks everything |
| **P0-alt** | Try a different model (e.g., `gemini-2.0-flash`) or use OpenAI as fallback | Bypass potential model-specific issues |
| **P1** | Run `stealth_fdi_agent.py` to populate KB | Need attack recipes |
| **P2** | Run `data/dataset_generator.py` to create IDS training data | Need labeled time-series |
| **P3** | Train & evaluate IDS | Final research output |

### Debugging Approach for the API Hang

1. **Test raw connectivity** — Run `test_gemini.py` with a trivial prompt to confirm the API key works
2. **Try a different model** — The `gemini-3.1-flash-lite-preview` model may have availability issues; try `gemini-2.0-flash`
3. **Check network** — Verify no proxy/firewall blocks HTTPS to `generativelanguage.googleapis.com`
4. **Reduce payload** — Temporarily skip the system prompt and grid context; send only a minimal prompt to isolate the issue

---

## 8. Agent Execution Flow (For Reference)

```mermaid
sequenceDiagram
    participant CLI as CLI / Main
    participant Agent as StealthFDIAgent
    participant GG as GridGrapher
    participant LLM as LLMClient (Gemini)
    participant KB as KnowledgeBase

    CLI->>Agent: initialize()
    Agent->>Agent: load_grid() → pn.case118()
    Agent->>Agent: extract_jacobian() → H (354×235)
    Agent->>GG: decompose_grid() → ~8 Zones

    loop For each objective × top zones
        Agent->>LLM: init_session(zone_summary)
        LLM->>LLM: Prime history with local context
        Agent->>LLM: generate(objective)
        LLM-->>Agent: {attack_id, targets, c_vector}
        
        loop Refinement (up to 5×)
            Agent->>Agent: build_c_vector(local → global)
            Agent->>Agent: evaluate_impact(c_global)
            Agent->>LLM: refine(plan, result)
            LLM-->>Agent: Revised plan
        end
        
        Agent->>KB: log(best_plan, best_result)
    end
```
