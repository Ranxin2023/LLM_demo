# RAG

## Table of Contents

- [RAG Fundamentals](#rag-fundamentals)
- [Generation of RAG](#generation-of-rag)
    - [Generation 1 — Naive RAG](#generation-1--naive-rag)
    - [Generation 2 — Advanced RAG](#generation-2--advanced-rag)
    - [Generation 3 — Multi-Hop RAG](#generation-3--multi-hop-rag)
    - [Generation 4 — Graph RAG](#generation-4--graph-rag)
    - [Generation 5 — Agentic RAG](#generation-5--agentic-rag)
    - [Generation 6 — Multimodal RAG](#generation-6--multimodal-rag)
    - [Summary of RAG Generation](#summary-of-rag-generation)
- [Three Principles of Embedding](#three-principles-of-embedding)
- [Embeddings](#embeddings)
- [Semantic Gap in RAG](#semantic-gap-in-rag)
- [RAG vs. Fine-Tuning](#rag-vs-fine-tuning)
- [Vector Store Use Case](#vector-store-use-case)
- [Knowledge Graph Integration](#knowledge-graph-integration)
- [LangChain Vector Store Example](#langchain-vector-store-example)

## RAG Fundamentals

#### Concept
- RAG combines **retrieval** (finding relevant data) with **generation** (LLM producing output).
- When the user asks a question, the system first retrieves documents or passages from a **vector database(VDB)** — such as FAISS or Chroma — and then **feeds those retrieved chunks** into the prompt context for the LLM to generate a grounded answer.
- **Pipeline**:
1. Embed all documents into vectors and store in a database.
2. Convert the user query to an embedding vector.
3. Retrieve similar chunks using cosine similarity.
4. Pass retrieved chunks + question → LLM for response.

## Generation of RAG

> The generation labels follow your notes; they are a learning taxonomy rather than a formal version standard.

### Generation 1 — Naive RAG

#### Naive RAG Overview

```text
User → Embedding → Vector Search → Top-K Documents → LLM → Answer
```

#### Naive RAG Pipeline

1. Split documents.
2. Create embeddings.
3. Store vectors.
4. Retrieve Top-K.
5. Put documents into prompt.
6. Generate answer.

#### Example of Naive RAG

- Question: What is the PTO policy?
- Retrieve: Employee Handbook, Section 5.3, Paid Time Off.

```text
Context: [Retrieved handbook passage]
Question: What is the PTO policy?
```

#### Advantages of Naive RAG

- Very easy to build; needs embeddings, a vector store and an LLM.
- Libraries and services: Chroma, FAISS, Pinecone, Milvus.

#### What Is Vanilla RAG?
- Vanilla RAG = the original, basic Retrieval-Augmented Generation framework introduced by Lewis et al., 2020/2021.
- It is the simplest and cleanest form of RAG without extra tricks like:
    - Self-reflection
    - Query decomposition
    - Iterative retrieval
    - Entropy correction
    - Tool usage
- It’s just:
    - 🔍 Retrieve relevant documents →
    - ✍️ Feed them into LLM →
    - 📖 Generate grounded answer
#### Vanilla RAG Architecture
##### 1. Retriever (Non-Generative)
```css
Query → Top-k documents

```
- using similarity: 
sim(q,d)=q⋅d
##### 2. Generator (LLM)
- The generator receives:
```css
[Query] + [Retrieved Documents]

```
#### Vanilla RAG Pipeline (Step-by-Step)
##### Step 1: User asks question
##### Step 2: Retriever searches vector DB
- Returns top-3 passages:
    - Passage 1: Iron deficiency explanation
    - Passage 2: Blood loss
    - Passage 3: Chronic disease
##### Step 3: Prompt Construction
```csharp
Context:
[Passage 1]
[Passage 2]
[Passage 3]

Question:
What causes anemia?

Answer:

```

### Generation 2 — Advanced RAG

- Improves retrieval quality rather than relying on a basic single retrieval pipeline.

#### Pipeline of Advanced RAG

```text
Query → Rewrite Query → Hybrid Search → Reranker → Context Compression → LLM
```

#### New Techniques

##### Query Rewriting

- Original: How do I change it?
- Rewritten: How do I change my password?
- LLMs rewrite ambiguous queries using available context.

##### Hybrid Search

```text
Vector Search + Keyword Search (BM25) + Metadata filtering
```

### Generation 3 — Multi-Hop RAG

- The answer requires evidence from multiple documents.

#### Example of Multi-Hop RAG

- Question: Which hospital treated the CEO of Company X? (hypothetical)
- Document A: CEO name.
- Document B: Hospital records.
- Document C: Press release.

```text
Find CEO → Find event → Find hospital → Answer
```

#### Typical Architecture

```text
Question → Retrieve → Reason → Retrieve Again → Reason → Retrieve Again → LLM
```

### Generation 4 — Graph RAG

- Instead of treating documents independently, build relationships using a knowledge graph.

```text
Company → CEO → University → Location
```

#### Microsoft GraphRAG
- **GitHub**: [microsoft/graphrag](https://github.com/microsoft/graphrag)
- **Overview**
    - Microsoft **GraphRAG** is an advanced framework that combines **RAG (Retrieval-Augmented Generation)** with **knowledge graph reasoning**.
    - It’s designed for **enterprises** that need deep document understanding and contextual retrieval.
- **Key Features**
    - **Structured + Unstructured Knowledge Fusion**:
        - It builds a **graph-based index** (nodes and relationships) to connect entities, facts, and topics from documents.
        - Unlike basic RAG (which retrieves text chunks), GraphRAG enables **semantic reasoning** through graph traversal.
    - **Multi-hop Retrieval**:
        - Instead of fetching only the most similar chunks, it can find **indirectly related** information — e.g., A → B → C connections.
#### LightRAG
- **Github**: [HKUDS/LightRAG](https://github.com/HKUDS/LightRAG)
- **Overview**:
    - LightRAG is a **lightweight**, simplified version of GraphRAG. It provides most of the core RAG and graph reasoning capabilities but is easier to deploy and cheaper to run.
- **Features**:
    - **Simplified Graph Schema**:
        - Uses fewer entity types and edges — better for small to medium datasets.
        - Example: Text embeddings + minimal graph structure (like `Entity → Relation → Entity`).
    - **Single GPU / local machine friendly**:
        - Designed for **individual developers**, **researchers**, or **small teams**.
    - **Lower cost**:
        - Because it uses fewer parameters and smaller graphs, the cost of building and querying is much lower than Microsoft GraphRAG.
    - **Easier customization**:
        - You can directly modify graph construction, embedding logic, or query routing without heavy dependencies.

#### Fast-GraphRAG
- **Github**: [circlemind-ai/fast-graphrag](https://github.com/circlemind-ai/fast-graphrag)
- **Overview**
    - Fast-GraphRAG is an **optimized**, minimal version of GraphRAG focused on **speed** and **efficiency**.
    - It reduces computational and memory overhead to about **1/6 the cost** of Microsoft GraphRAG.
- **Key Features**
    - **Efficient graph construction**:
        - Uses batch-based or streaming indexing to build graphs much faster.
    - **Dynamic retrieval optimization**:
        - Automatically balances between graph reasoning and traditional vector retrieval — avoiding unnecessary graph traversals.
    - **Lightweight inference path**:
        - Smaller context windows, optimized embeddings, and reduced redundancy in retrieved documents.
    - **Fast startup time**:
        - Ideal for web apps, chatbots, or real-time inference scenarios.

#### Summary Comparison
| **Feature**       | **Microsoft GraphRAG**                 | LightRAG                        | Fast-GraphRAG                |
| ----------------- | -------------------------------------- | ------------------------------- | ---------------------------- |
| **Focus**         | Enterprise-grade + Knowledge reasoning | Lightweight RAG + Simple graphs | High-speed, low-cost RAG     |
| **Complexity**    | High                                   | Medium                          | Low                          |
| **Performance**   | Most accurate                          | Balanced                        | Fastest                      |
| **Hardware Need** | High (Azure / GPU)                     | Low–Medium                      | Very Low                     |
| **Cost**          | $$$                                    | $$                              | $                            |
| **Best For**      | Enterprises                            | Individual users                | Real-time or low-budget apps |

### Generation 5 — Agentic RAG

- Retrieval becomes one tool available to an agent.
- The LLM acts as a planner and decides which tools to use.

```text
Question → Planner → Select tool (Search / SQL / API / Calculator)
                     ↑                    ↓
                     └── More evidence? ──┘
                                          ↓
                                        Answer
```

#### What is Agentic-RAG
##### **🧠 Overview**
- Agentic RAG (Retrieval-Augmented Generation) is an advanced evolution of the traditional RAG framework.
- It integrates the reasoning and autonomy of AI agents with the retrieval power of RAG, creating intelligent systems that can plan, retrieve, and reason proactively rather than reactively.
##### **⚙️ Core Components of Agentic RAG**:
- Agentic RAG combines two foundational AI concepts: AI Agents and RAG.
1. **AI Agent**:
- An AI agent is an autonomous entity capable of:
    - **Perceiving its environment** (input, data sources, user intent),
    - **Making decisions** about what to do next,
    - **Taking actions** through tools, APIs, or retrieval systems,
    - **Evaluating outcomes** and improving over time.
2. **Retrieval-Augmented Generation (RAG)**:
- **RAG** bridges the gap between static AI models and dynamic, real-world data.
- Instead of relying solely on pre-trained knowledge, RAG systems:
    - **Retrieve** up-to-date, factual information from sources such as APIs, databases, or knowledge graphs.
    - **Augment** the prompt context with this retrieved content.
    - **Generate** a response that is both accurate and grounded in real data.
- This makes RAG powerful in domains like healthcare, finance, and education, where **real-time data** accuracy is crucial.
##### 🤝 The Fusion: How Agentic RAG Combines Both
| Concept                        | Role in Agentic RAG                                                                              |
| ------------------------------ | ------------------------------------------------------------------------------------------------ |
| **Autonomy**                   | The agent decides what steps to take next without explicit instruction.                          |
| **Dynamic Retrieval**          | The system pulls the most relevant, real-time data from multiple sources.                        |
| **Reasoning + Planning**       | The agent decomposes complex queries into smaller subtasks and selects tools dynamically.        |
| **Feedback + Self-Reflection** | The model evaluates its own answers, re-queries when uncertain, and iteratively refines outputs. |

#### How Does Agentic RAG Work?
- **Agentic RAG** builds on standard Retrieval-Augmented Generation by adding agency — that is, autonomous decision-making, adaptive retrieval, and iterative improvement.
- It operates through four foundational pillars:
1. **Autonomy**
- The agent takes full control of the entire process — from identifying what’s missing to producing the final answer.
    - It doesn’t wait for explicit human instructions.
    - If it detects incomplete data or unclear context, it autonomously determines what additional information is needed.
    - This independence makes it a **proactive problem-solver** rather than a reactive one.
- **Example**:
    - When asked a question that requires up-to-date statistics, an Agentic RAG agent identifies the data gap, queries an external API for current information, and integrates it — all without manual prompting.
2. **Dynamic Retrieval**
- Unlike traditional RAG (which retrieves from static corpora), Agentic RAG performs **real-time**, **adaptive data retrieval**.
    - It dynamically selects which retrieval pipeline to use (e.g., vector DB, API, or web search).
    - It can query APIs, databases, or knowledge graphs to fetch the **most relevant and recent data**.
    - The agent optimizes retrieval based on context, domain, and task complexity.
- **Example**:
    - For a financial report generator, Agentic RAG fetches the latest stock prices and quarterly data rather than relying on stale embeddings.
3. **Augmented Generation**
- Retrieved data isn’t simply pasted into the output — it’s **processed**, **contextualized**, and **reasoned over**.
    - The system fuses **external factual data** with its **internal model reasoning**.
    - This produces **coherent**, **contextually rich answers** that combine accuracy and natural language fluency.
    - It essentially upgrades the model from a “retriever + generator” to an **intelligent reasoning assistant**.
4. **Continuous Feedback Loop**:
- The feedback mechanism allows the system to **evaluate and refine** its own outputs.
    - After generating a response, it checks for factual gaps or reasoning errors.
    - The feedback layer can automatically re-query missing information or replan steps.
    - Over time, this loop helps the model **learn from prior runs**, improving performance and adaptability.
- **Exapmle**:
    - If an answer receives low confidence or contradicts earlier retrieved evidence, the feedback loop triggers a refinement step — fetching additional context and regenerating a more accurate response.
    
#### Comparison Between Agentic RAG and Traditional RAG
##### Conceptual Overview:
- Traditional RAG (Retrieval-Augmented Generation) systems work in a reactive manner — they depend on explicit human queries and predefined retrieval rules. In contrast, Agentic RAG introduces autonomy, context-awareness, and self-directed reasoning, enabling the model to decide what to retrieve, when, and why without needing continuous user guidance.
##### ⚙️ Traditional RAG
- Traditional RAG systems:
    - Follow a fixed pipeline: Retrieve → Generate → Respond.
    - Require **explicit**, **well-structured user queries**.
    - Retrieve information based only on static embeddings or indexes.
    - Lack contextual adaptability — they do not replan or refine when retrieval fails.
    - Depend on human input for error correction or deeper exploration.
- **Analogy**:
    - Traditional RAG is like visiting a library with a list of book titles — it retrieves exactly what you ask for, but won’t help you interpret, expand, or cross-reference the material.
###### Agentic RAG
- Agentic RAG systems, on the other hand, are **proactive and self-managing**:
    - Include **autonomous agents** (Planner, Retriever, Synthesizer, Critic) that collaborate dynamically.
    - Continuously analyze user intent, **decompose complex questions**, and route subtasks to specialized retrievers or APIs.
    - Integrate data from **multiple sources** — databases, web, APIs, knowledge graphs — in real time.
    - Employ a **feedback loop** to self-correct, re-query, or refine answers if evidence is weak or inconsistent.
    - Produce **coherent**, **multi-layered**, and **contextually enriched** responses.
- **Analogy**:
    - Agentic RAG is like hiring a research assistant who not only finds the most relevant books but also reads them, summarizes the findings, cross-checks facts, and delivers a polished report — saving both time and effort.

#### Planner in Agentic RAG

#### Question:How does the planner agent in AgenticRAG handle complex queries?
1. **Decomposition**
    - It converts the single complex query into a set of **manageable**, **dependency-aware sub-queries**. This prevents one monolithic retrieval step from missing critical evidence.
2. **Specialized routing**
    - Each sub-query is mapped to the **best retrieval pipeline**: vector DB for semantic needs, BM25 for keyword-exact matches, SQL for analytics, KG for relationship queries, code search for repos, or external APIs (web, Github, Jira).
3. **Parallel + staged execution**
    - Independent sub-queries run **in parallel** for speed; dependent ones wait for upstream evidence (e.g., use ticket analytics to parameterize later searches).
4. **Adaptive refinement**
    - If a sub-query returns weak/conflicting evidence, the planner can **replan**: widen time windows, change retrievers (e.g., try hybrid), increase top-k, or add a new sub-query (e.g., “look for failure modes in billing tickets”).
5. **Budgeting & guardrails**
    - It enforces limits (tokens, calls, top-k) and uses early-stop criteria when confidence is high enough—important for cost and latency.

### Generation 6 — Multimodal RAG

- Your notes identify documents containing images, tables, charts and text as the target scenario. The detailed architecture is not yet covered in the source notes.

### Summary of RAG Generation

| Scenario | Approach from your notes |
| --- | --- |
| Generic document QA: handbooks, PDFs, manuals, HR documents | Advanced RAG |
| Answers scattered across documents | Multi-Hop RAG |
| Complex entity relationship tracing | Graph RAG |
| Retrieval is one tool inside an agent | Agentic RAG |
| Documents contain images and tables | Multimodal RAG |

#### Examples

- Generic QA: How many PTO days do employees receive? How do I create an S3 bucket?
- Multi-hop (hypothetical): Identify an acquired company, identify the acquiring company's CEO, then retrieve evidence about the hospital.
- Graph: Person → Company → Investment → Patent → Country; Drug → Protein → Disease → Clinical Trial.
- Agentic: Book a flight, find a hotel, check weather and email a manager using search, APIs, calendar and email tools.
- Multimodal: Financial reports with charts, tables and footnotes; medical reports with scans; PDFs with diagrams and flowcharts.

## Three Principles of Embedding

### Overview

1. Coherence
2. Self-containedness
3. Granularity

## Embeddings

- **Definition**: 
    - **Embeddings** are high-dimensional vector representations of words, sentences, or documents that capture **semantic meaning**.
    - Words with similar meanings (e.g., “happy” and “joyful”) are close together in embedding space.
- **Used for**:
    - Semantic search
    - Text similarity
    - Retrieval-Augmented Generation (RAG)

## Semantic Gap in RAG

### What Is the Semantic Gap?
- The **Semantic Gap** refers to the **discrepancy between how humans express meaning (natural language) and how machines interpret or represent that meaning** (numerical embeddings, keywords, or features).
- Formally: The semantic gap is the difference between the intended meaning of a query (human language semantics) and the retrieved meaning based on how data is represented in the system (machine-level semantics).
### Example
- Let’s say the user asks:
    - “How can I make my website load faster?”
- If the knowledge base stores documents like:
    - “Ways to reduce server response time”
    - “Improving page performance using caching”
- A **semantic gap** may arise if the retriever fails to recognize that “load faster” ≈ “improving performance” ≈ “reducing response time.”
- Even though the human understands these are semantically related, the system might **miss them due to representational differences** in how embeddings or keywords are calculated.
### Where Semantic Gap Occurs

| **Stage**                                      | **Description**                                                               | Example Issue                                                    |
| ---------------------------------------------- | ----------------------------------------------------------------------------- | ---------------------------------------------------------------- |
| **1. Query Understanding**                     | The model fails to fully capture user intent from a short or ambiguous query. | “AI safety” vs “AI security”                                     |
| **2. Document Representation**                 | Embedding or indexing method doesn’t encode deep semantics.                   | Keyword-based search ignores synonyms.                           |
| **3. Cross-modal or Multi-source Integration** | Combining text, images, or tables causes loss of meaning alignment.           | “Figure 2 shows results” — but figure is not linked to the text. |
| **4. Domain/Context Drift**                    | Domain-specific terms not represented in general embeddings.                  | “LLM grounding” vs “retrieval conditioning.”                     |

### What cause semantic gap
#### 1. Context Disconnection
- The system fails to maintain coherent context between user queries and document content — often due to short query text or missing history.
#### 2. Insufficient Timeliness
- The data or model embeddings are outdated, so retrieval results are semantically stale.
#### 3. Cross-modal Mismatch
- When combining text with tables, charts, or images, semantic alignment across modalities fails.
#### 4. Accuracy Drop
- The retrieval model pulls documents that are semantically distant or only partially relevant.
### Techniques to Reduce the Semantic Gap
#### 1. Query Rewriting (LLM-based expansion)
- Rewrite user queries into more explicit and domain-aligned forms.
- Example:
    - “How to start my AWS server?” → “How to launch an Amazon EC2 instance?”
#### 2. Hybrid Retrieval (Keyword + Vector)
- Combine **BM25 (lexical)** and **semantic embeddings** to catch both exact matches and similar meanings.
#### 3. Cross-Encoder Re-ranking
- Use a transformer (like **BERT Cross-Encoder** or **E5**) to re-score candidate documents for semantic similarity.
#### 4. Domain-Adaptive Embeddings
-

## RAG vs. Fine-Tuning

- Both **Fine-Tuning** and **Retrieval-Augmented Generation (RAG)** are powerful strategies for adapting and improving Large Language Models (LLMs).
- They differ in **how** they enhance model performance and **when** each is best used.
#### Concept Overview:
| Aspect               | **Fine-Tuning**                                                                                                 | **Retrieval-Augmented Generation (RAG)**                                                                             |
| -------------------- | --------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------- |
| **Definition**       | Involves retraining a pre-trained model on domain-specific labeled data to specialize it for a particular task. | Combines a retriever (that fetches relevant external information) with a generator (that produces the final output). |
| **Goal**             | Embed new knowledge *inside* model weights.                                                                     | Provide up-to-date or specialized knowledge *from external sources* without retraining.                              |
| **Knowledge Source** | Static — knowledge becomes part of model parameters after training.                                             | Dynamic — knowledge retrieved in real time from databases or documents.                                              |
| **Example Use**      | A medical chatbot trained specifically on clinical notes.                                                       | A legal assistant retrieving the latest laws and case summaries.                                                     |

#### ⚙️ How Each Works
- **Fine-Tuning Process**:
1. Gather a **labeled dataset** relevant to the domain (e.g., customer support dialogues).
2. Use supervised training to adjust model weights.
3. Evaluate and deploy the fine-tuned model for consistent, domain-specific tasks.
- **RAG Process**:
1. **Retriever** component searches a vector database or knowledge graph for relevant context.
2. The retrieved information is inserted into the model prompt.
3. The **generator** (LLM) uses this context to produce a more factual and context-aware response.

#### ⚡ Key Benefits of RAG
1. **Dynamic Knowledge Integration** – RAG can access real-time or evolving information from external databases, APIs, or documents.
2. **Contextual Relevance** – It enhances model outputs by adding retrieved evidence or context directly into prompts.
3. **Versatility** – Works well across diverse or open-ended tasks where fine-tuning data might be limited or unavailable.
#### 🧠 Key Benefits of Fine-Tuning
1. **Deep Domain Specialization** – Embeds domain-specific knowledge directly into model parameters.
2. **Custom Behavior Control** – Tailors model tone, format, and reasoning style for specialized applications.
3. **Offline Operation** – Once trained, fine-tuned models can operate without external knowledge sources.

## Vector Store Use Case

### 🧠 Detailed Explanation
- A **vector store** (or **vector database**) stores embeddings — numerical representations of text that capture semantic meaning rather than literal words.
- This allows the model to **search by meaning** (semantic similarity) instead of by exact keyword matches.
### When You Need a Vector Store
- Vector stores are essential when your LLM must **retrieve external knowledge** to ground its responses.
- Examples include:
    - **Document Retrieval / Question Answering**
    - **Chat with Documents / PDFs / Knowledge Base**
    - **Retrieval-Augmented Generation (RAG) systems**
- **Reason**:
    - LLMs have limited context windows and can’t remember all your documents.
    - A vector store allows dynamic retrieval of relevant text based on embeddings created by models like text-embedding-3-small.

### When You Don’t Need a Vector Store
- Tasks like:
    - **Text summarization**
    - **Translation**
    - **Paraphrasing**
    - **Sentiment classification**
    - **Simple conversation flows**

### ⚖️ Summary Table
| Task Type               | Requires Vector Store? | Why                            |
| ----------------------- | ---------------------- | ------------------------------ |
| Document Q&A / RAG      | ✅ Yes                 | Needs semantic retrieval       |
| Knowledge-grounded chat | ✅ Yes                 | Pulls facts from stored data   |
| Summarization           | ❌ No                  | Uses text directly             |
| Translation             | ❌ No                  | Pure sequence-to-sequence task |
| Sentiment analysis      | ❌ No                  | Only depends on input text     |

## Knowledge Graph Integration

#### 🧠 What Are Knowledge Graphs?
- A **Knowledge Graph (KG)** is a structured representation of information that uses graph-based data structures to describe how different entities (like people, places, or things) are connected to one another.
- It serves as a **knowledge base** that represents facts in the form of nodes and edges:
    - **Nodes** = entities (e.g., “Paris”, “France”, “Eiffel Tower”)
    - **Edges** = relationships between those entities (e.g., “is located in”, “was built in”)
- For example:
```scss
    (Paris) — [is the capital of] → (France)
    (Eiffel Tower) — [is located in] → (Paris)
```
- This structure makes KGs not just data stores, but **semantic networks** — they understand meaning and relationships, not just raw text.

#### 🔍 Key Features of Knowledge Graphs
1. **Semantic Relationships**
- KGs capture **meaningful connections** between entities, based on **semantics** rather than just keyword matching.
- For instance, a KG understands that “Paris” and “France” are related through the relationship “is capital of,” which is very different from a simple co-occurrence in text.
- This semantic layer enables logical reasoning, contextual search, and better inference by LLMs.

2. **Queryable Structures**
- Knowledge graphs are typically stored in graph databases such as **Neo4j** or **Amazon Neptune**.
- These databases support **graph query languages** such as **SPARQL** (for RDF-based graphs) and **Cypher** (for property graphs).
- Such queries can perform complex reasoning, e.g.:
    - “Find all scientists born in Germany who won a Nobel Prize.”

3. **Scalability for Handling Vast Information**
- KGs can scale to **billions of entities and facts** by integrating data from multiple heterogeneous sources — websites, databases, documents, and APIs.
- They are designed to **handle complexity**, allowing continuous updates as new information is discovered.
- This scalability makes them suitable for large organizations like **Google**, **Microsoft**, and **Wikidata**, which manage ever-growing global knowledge bases.

#### Why Knowledge Graphs Matter for LLMs
- Integrating KGs into LLMs bridges **symbolic reasoning** and **statistical learning**:
    - **LLMs**: Understand text and generate fluent language but may hallucinate or lack facts.
    - **KGs**: Store verified, structured facts and relationships.
    - **Together**: The model can **ground its responses in truth**, **explain relationships**, and **perform reasoning** (e.g., "Who was Einstein’s student who also won a Nobel Prize?").

#### Summary

| **Feature**                | **Description**                                    | **Example**                           |
| -------------------------- | -------------------------------------------------- | ------------------------------------- |
| **Semantic Relationships** | Captures meaningful links between entities         | (France) — [hasCapital] → (Paris)     |
| **Queryable Structures**   | Supports powerful SPARQL/Cypher queries            | “Find all scientists born in Germany” |
| **Scalability**            | Can handle billions of facts from multiple sources | Google Knowledge Graph                |
| **Examples**               | Google Knowledge Graph, Wikidata                   | Billions of entity triples            |

## LangChain Vector Store Example

- **definition**: databases that store **embeddings** (numeric vectors) for semantic search (RAG).
- **when to use**: you want the model to answer using your data (docs, tickets, wikis).
- **example**:
```python
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

emb = OpenAIEmbeddings(model="text-embedding-3-small")
vectordb = Chroma(collection_name="docs", embedding_function=emb)

# add texts
ids = vectordb.add_texts(["LangChain composes LLM apps.", "RAG adds private knowledge."])
# similarity search
docs = vectordb.similarity_search("How do I add my own data?", k=1)

```
