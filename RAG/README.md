# RAG
## Table of Content
- [Generation of RAG](#generation-of-rag)
    - [Naive RAG](#naive-rag)
        - [Naive RAG Overview](#generation-1----naive-rag)
            - [Naive RAG Overview](#naive-rag-overview)
            - [Naive RAG Pipeline](#naive-rag-pipeline)
    - [Advantage RAG](#generation-2--advanced-rag)
    - [Multi-Hop RAG](#generation-3--multi-hop-rag)
    - [Graph RAG](#generation-4--graph-rag)
    - [Agentic RAG](#generation-5--agentic-rag)
    - [Multi-modal RAG](#generation-6--multimodal-rag)
    - [Summary of RAG Generation](#summary-of-rag-generation)
## Generation of RAG
### Generation 1 -  Naive RAG
#### Naive RAG Overview
```graphql
User
   │
   ▼
Embedding
   │
   ▼
Vector Search
   │
   ▼
Top-K Documents
   │
   ▼
LLM
   │
   ▼
Answer
```

#### Naive RAG Pipeline
1. Split documents
2. Create embeddings
3. Store vectors
4. Retrieve Top-K
5. Put documents into prompt
6. Generate answer

#### Example of Naive RAG
- "What is the PTO policy?"
- Retrieve
```
Employee Handbook
Section 5.3
Paid Time Off...
```

- Prompt becomes
```
Context:
...

Question:
What is the PTO policy?
```
#### Advantages of Naive RAG
- Very easy to build
- Only needs
    - embeddings
    - vector database
    - LLM

- Libraries
    - Chroma
    - FAISS
    - Pinecone
    - Milvus

- Problems
    Very common issues:


### Generation 2 — Advanced RAG
- Instead of retrieving once...
- It improves retrieval quality.
#### Pipeline of Advanced RAG
```graphql
Query

↓

Rewrite Query

↓

Hybrid Search

↓

Reranker

↓

Context Compression

↓

LLM
```

#### New techniques
##### Query Rewriting
- Instead of
    - "How do I change it?"
- rewrite into
    - "How do I change my password?"
- LLMs rewrite ambiguous queries.

##### Hybrid Search
- Instead of only vectors
- Combine
```
Vector Search
+

Keyword Search (BM25)

+
Metadata
```
### Generation 3 — Multi-Hop RAG
- Now the answer requires multiple documents.
#### Example of Multi-Hop RAG
- Question
    - Which hospital treated the CEO of Company X?
- Need
    - Document A: CEO Name
    - Document B: Hospital Records
    - Document C: Press Release
    - Reasoning:
    ```graphql
    Find CEO

    ↓

    Find event

    ↓

    Find hospital

    ↓

    Answer
    ```

- Typical architecture
```
Question

↓

Retrieve

↓

Reason

↓

Retrieve Again

↓

Reason

↓

Retrieve Again

↓

LLM
```
### Generation 4 — Graph RAG

- Instead of treating documents independently...
- Build relationships.
- Knowledge Graph
```
Apple

 ├── CEO
 │
 ▼
Tim Cook

 │
 ▼

Stanford

 │
 ▼

California
```

### Generation 5 — Agentic RAG
- This is where RAG becomes an AI Agent.
- Instead of Retrieving once
- The agent decides.
```
Question

↓

Planner

↓

Need Search?

↓

Need SQL?

↓

Need API?

↓

Need Calculator?

↓

Need More Retrieval?

↓

Answer
```
- The LLM becomes a planner.

### Generation 6 — Multimodal RAG

### Summary of RAG Generation
#### 1. Generic Document QA
- Examples
    - Company handbook
    - PDF chatbot
    - Product manuals
    - HR documents
    - User guides

- Example
    - Employee Handbook.pdf

- Question
    - How many PTO days do employees receive?
    - or
    - AWS Documentation
    - How do I create an S3 bucket?
- The slide recommends
    - Advanced RAG

#### 2. Answers are scattered across multiple documents.
- Question
    - Which hospital treated the CEO of the company that acquired Heyrevia?

- Need
```
Document A

↓

OpenLoop acquired Heyrevia
```
```
Document B

↓

CEO = Jon Lensing
```
```
Document C

↓

Hospital = Stanford
```
- No document contains the answer directly.

#### 3. Complex entity relationship tracing
- Examples
```graphql
Person

↓

Company

↓

Investment

↓

Patent

↓

Country
```

- or
```graphql
Drug

↓

Protein

↓

Disease

↓

Clinical Trial
```

#### 4. Retrieval is just one tool inside an Agent.
- Example
```
Book my flight.

Find a hotel.

Check weather.

Email my manager.
```
- Retrieval alone cannot solve this.
- Need
```
Planner

↓

Search

↓

Weather API

↓

Calendar

↓

Email

↓

Booking API
```

- Retrieval is only one tool.
#### 5. Documents contain images and tables.
- Examples
```
Financial Report

Chart

Table

Text

Footnote
```

- or
```
Medical Report

CT Scan

Radiology

Diagnosis
```
- or
```
PDF

Image

Diagram

Flowchart
```


## Three Principles of Embedding
### Overview
1. Coherence
2. Self-containedness
3. Granularity

