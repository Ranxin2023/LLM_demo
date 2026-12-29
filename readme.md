# LLM DEMO
## Table Of Contents
- [Setup](#setup)
    - [Clone the Repository](#1-clone-the-repository)
    - [Install Dependencies](#2-install-dependencies)
    - [Obtain an OPENAI Api Key](#3-obtain-an-openai-api-key)
    - [Configure OpenAI API Billing](#4-configure-openai-api-billing)
    - [Obtain a Claude API Key](#5-obtain-a-claude-api-key-anthropic)
    - [Configure Claude API Billing](#6-configure-claude-api-billing)
    - [Setup Environment Variables](#7-set-up-environment-variables)
- [What is LLM](#1-what-is-llm)
    - [Definition of LLM](#definition-of-llm)
    - [Key Components of LLM](#key-components-of-llm)
    - [Common Examples of LLMs](#common-examples-of-llms)
    - [Classification by Model Arthitecture](#classification-by-model-architecture)
    - [Classification by Model Accessbility](#classification-by-model-accessibility)
- [Evolution of LLM](#2-evolution-of-llm)
    - [Historical Evolution](#historical-evolution)
    - [Evolution of Language Model Architectures](#evolution-of-language-model-architectures)
    - [Modern LLM Architectures](#modern-llm-architectures)
    - [Evolution of Transformer Components](#evolution-of-transformer-components)
    - [Different Dimensions of Modern LLM Development](#different-dimensions-of-modern-llm-development)
- [Basic Concepts](#3-basic-concepts)
    - [Token & Tokenization](#31-token--tokenization)
        - [Token](#token)
        - [Tokenization](#tokenization)
    - [Parameters & Hyperparameters](#32-parameters--hyperparameters)
        - [Parameters](#parameters)
        - [Hyperparameters](#hyperparameters)
        - [Parameters vs HyperParameters](#parameters-vs-hyperparameters)
    - [Embeddings](#33-embeddings)
        - [Embedding](#embedding)
        - [Embedding Space](#embedding-space)
    - [Transformer Architecture](#34-transformer-architecture)
        - [Transformer](#transformer)
        - [Encoder & Decoder](#encoder--decoder)
        - [Attention Mechanism](#attention-mechanism)
        - [Self-Attention](#self-attention)
        - [Hidden States](#hidden-states)
    - [Model Output & Probability](#35-model-output--probability)
        - [Logits](#logits)
        - [Softmax](#softmax)
        - [Temperature](#temperature)
    - [Model Training](#36-model-training)
        - [Pre-Training](#pre-training)
        - [Post-Training](#post-training)
        - [Fine-Tuning](#fine-tuning)
        - [Loss Function](#loss-function)
        - [Gradient Descent](#gradient-descent)
        - [BackPropagation](#backpropagation)
    - [Model Types](#37-model-types)
    - [Inference & Text Generation](#38-inference--text-generation)
        - [Inference](#inference)
        - [Autoregressive Generation](#autoregressive-generation)
    - [Prompt & Context](#39-prompt--context)
        - [Prompt](#prompt)
        - [Context Window](#context-window)
        - [Prompt Engineering](#prompt-engineering)
        - [Context Engineering](#context-engineering)
- [Transformers](#4-transformers)
- [Common pre-training objectives for LLM](#5-what-are-some-common-pre-training-objectives-for-llms-and-how-do-they-work)
- [How do you Measure the Performance of an LLM](#6-how-do-you-measure-the-performance-of-an-llm)
    - [Perplexity](#51--perplexity)
    - [Accuray](#42--accuracy)
    - [F1 Score](#43-f1-score)
    - [BLUE](#44-bleu-bilingual-evaluation-understudy-score)
    - [ROUGE](#45-rouge-recall-oriented-understudy-for-gisting-evaluation)
- [Techiques for controlling the out of an LLM](#7-techniques-for-controlling-the-output-of-an-llm)
    - [Temperature](#71--temperature)
    - [Top K Sampling](#72--top-k-sampling)
    - [Top P Sampling](#73-top-p-sampling)
- [Hyperparameters](#8-hyperparameters)
    - [What are LLM Parameters](#what-are-llm-parameters)
    - [How LLM Parameters are Learned](#how-llm-parameters-are-learned)
    - [What are Hyperparameters](#what-are-hyperparameters)
    - [Relationship between Parameters and Hyperparameters](#relationship-between-parameters-and-hyperparameters)
- [How can you incorporate external knowledge into an LLM](#9-how-can-you-incorporate-external-knowledge-into-an-llm)
    - [Knowledge Graph](#91-knowledge-graph-integration)
    - [RAG](#92-rag)
    - [Fine Tuning](#93-fine-tuning-with-domain-specific-data)
    - [Prompt Engineering](#94-prompt-engineering)
- [Comparison Between RAG and Fine-tuning](#10-comparison-between-rag-and-fine-tuning)
- [RAG](#11-rag)
- [How can bias in prompt-based learning be mitigated?](#11-how-can-bias-in-prompt-based-learning-be-mitigated)
- [Fine Tuning](#13-fine-tuning)
- [Model Evaluation](#14-model-evaluation)
- [Adapter Tuning](#16-adapter-tuning)
- [Hallucination](#17-hallucinations)
- [Knowledge Distillation](#18-knowledge-distillation)
- [Model Uncertainty](#19-model-uncertainty)
- [Prompt Engineering](#20-prompt-engineering)
- [What are some approaches to reduce the computational cost of LLMs?](#21-what-are-some-approaches-to-reduce-the-computational-cost-of-llms)
- [What is the purpose of quantization in training large language models?](#21extra-what-is-the-purpose-of-quantization-in-training-large-language-models)
- [Quantitative metrics and Qualitative Evaluation](#22-quantitative-metrics-and-qualitative-evaluation)
    - [Quantitative Metrics](#quantitative-metrics)
        - [Common Quantitative Metrics](#common-quantitative-metrics)
    - [Qualitative Evaluation](#qualitative-evaluation)
- [React Agent](#23-react-agent)
    - [React Prompting](#react-prompting)
- [Vector Store Use Case](#24-vector-store-use-case)
- [FLOP](#25pre-flop)
- [MOE](#25-mixture-of-experts-moe)
    - [What is Mixture of Experts](#251-what-is-mixture-of-experts-moe)
    - [Core Idea of MOE](#252-core-idea-of-moe)
    - [MOE in Modern Transformer Architecture](#253-moe-in-modern-transformer-architecture)
    - [Key Components of MOE](#254-key-components-of-moe)
    - [How MOE Works](#255-how-moe-works)
    - [Dense Transformer vs MOE Transformer](#256-dense-transformer-vs-moe-transformer)
- [Different AI Frameworks](#26-different-ai-frameworks)
    - [The Crossrods of AI Application Development](#the-crossroads-of-ai-application-development)
    - [Langchain](#langchain-the-king-of-deep-customization)

## Setup

### 1. Clone the Repository

```sh
git clone https://github.com/Ranxin2023/LLM_demo.git
cd LLM_demo
```

### 2. Install Dependencies

Install all required Python packages:

```sh
python -m pip install -r requirements.txt
```

Add the Anthropic Python SDK to your existing `requirements.txt` without removing any existing dependencies:

```text
anthropic
```

If you only want to install the packages used by the Prompt Engineering Playground:

```sh
python -m pip install openai anthropic python-dotenv streamlit
```

Use current compatible SDK versions. If other demonstrations rely on older pinned packages, consider a separate virtual environment for the playground. Run `python -m pip check` to check installed dependency consistency.

### 3. Obtain an OpenAI API Key

Some demonstrations require access to the OpenAI API.

1. Visit the [OpenAI Platform](https://platform.openai.com/).
2. Sign in or create an account.
3. Open the [API Keys](https://platform.openai.com/api-keys) page.
4. Click **Create new secret key**.
5. Enter a name, such as `LLM_demo`.
6. Choose the appropriate project and permissions.
7. Copy the key to a secure location and add it to your local `.env` file.

> **Important:** Save the secret when you create it. If you lose it, create a replacement and revoke the unused key.

References:

- [Where do I find my OpenAI API key?](https://help.openai.com/en/articles/4936850-where-do-i-find-my-openai-api-key)
- [OpenAI API Documentation](https://platform.openai.com/docs/overview)

### 4. Configure OpenAI API Billing

1. Open the [OpenAI Billing Dashboard](https://platform.openai.com/settings/organization/billing/overview).
2. Set up a payment method or credits if required.
3. Monitor usage and configure available budget alerts. Do not assume an alert prevents further charges.

OpenAI API billing is separate from ChatGPT subscriptions.

- [API Pricing](https://openai.com/api/pricing/)
- [Usage Dashboard](https://platform.openai.com/usage)

### 5. Obtain a Claude API Key (Anthropic)

The playground uses the official Anthropic Python SDK to call Claude directly.

1. Open the [Claude Console](https://platform.claude.com/).
2. Sign in or create an account.
3. Navigate to the [API Keys](https://platform.claude.com/keys/api-keys) page.
4. Create a new **Developer API key**.
5. Name the key, for example `LLM_demo`.
6. Select a specific workspace that has access to the desired Claude models.
7. Copy the secret key and store it in your local `.env` file under the name `ANTHROPIC_API_KEY`.

Choose a workspace-scoped developer key for this demo. Organization-wide keys that can access multiple workspaces may require an additional workspace header; the example app does not configure one.

Do not use an Admin API key for model inference.

- [Get your Claude API key](https://platform.claude.com/docs/en/get-api-key)
- [Developer API keys](https://platform.claude.com/docs/en/manage-claude/api-keys)
- [Claude Platform Documentation](https://platform.claude.com/docs/en/overview)

### 6. Configure Claude API Billing

1. Open the [Claude Console Billing page](https://platform.claude.com/spending/billing).
2. Configure billing or use available API credits.
3. Check the model pricing and monitor API usage.

Claude API usage is billed separately from the Claude chat product. Some eligible subscriptions provide API credits, but do not assume that a paid chat subscription automatically gives unlimited API usage.

- [Claude API Pricing](https://platform.claude.com/docs/en/about-claude/pricing)
- [Claude API and subscription billing](https://support.claude.com/en/articles/9876003-why-is-claude-api-usage-billed-separately-from-my-paid-claude-plan)

### 7. Set Up Environment Variables

Create a `.env` file in the project root directory, keeping your existing OpenAI key:

```dotenv
OPENAI_API_KEY=your_openai_api_key_here
ANTHROPIC_API_KEY=your_anthropic_api_key_here
```

Replace the placeholders with your actual keys. You only need the API key for the provider you select in the playground.

```text
LLM_demo/
├── .env
├── .gitignore
├── README.md
├── requirements.txt
└── PromptEngineering/
    ├── app.py
    └── exercises.md
```

The SDK clients can load the environment variables using `python-dotenv`:

```python
import os
from dotenv import load_dotenv
from openai import OpenAI
from anthropic import Anthropic

load_dotenv()

# Initialize only clients with configured keys.
openai_client = OpenAI() if os.getenv("OPENAI_API_KEY") else None
claude_client = Anthropic() if os.getenv("ANTHROPIC_API_KEY") else None
```

### 8. Protect Your API Keys

Never hardcode actual keys in Python source files or upload them to GitHub.

Add these entries to `.gitignore`:

```gitignore
.env
.env.*
!.env.example
__pycache__/
.venv/
venv/
```

An optional `.env.example` file may be committed with empty values:

```dotenv
OPENAI_API_KEY=
ANTHROPIC_API_KEY=
```

If either API key is exposed, revoke it and generate a new one.

- [OpenAI API Key Safety Best Practices](https://help.openai.com/en/articles/5112595-best-practices-for-api-key-safety)

### 9. Verify API Connections

Run each example separately from the repository root. These are real, potentially billable API requests.

#### 9.1 OpenAI API

```python
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()

response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "Say Hello World!"}],
    max_completion_tokens=100
)

print(response.choices[0].message.content)
```

GPT-4o-mini is retained for the existing exercises. OpenAI lists its retirement date as January 14, 2027; use `gpt-6-luna` afterward or if you do not have access to GPT-4o-mini. The OpenAI branch in the playground also supports GPT-6 Luna.

#### 9.2 Claude API

```python
from dotenv import load_dotenv
from anthropic import Anthropic

load_dotenv()
client = Anthropic()

response = client.messages.create(
    model="claude-haiku-5-5",
    max_tokens=1000,
    system="Return a short greeting.",
    messages=[{"role": "user", "content": "Say Hello World!"}]
)

for block in response.content:
    if block.type == "text":
        print(block.text)
```

Illustrative expected answer from either model:

```text
Hello World!
```

Claude accepts the system instruction as a top-level `system` parameter. Its message content can contain multiple kinds of blocks; the demo extracts answer text only.

### 10. Run the Prompt Engineering Playground

Replace `PromptEngineering/app.py` with the updated multi-provider version.

From the project root, run:

```sh
python -m streamlit run PromptEngineering/app.py
```

Alternatively:

```sh
streamlit run PromptEngineering/app.py
```

Open http://localhost:8501.

#### Supported Models

| Provider | Model | API Model ID |
|---|---|---|
| OpenAI | GPT-4o-mini (legacy) | `gpt-4o-mini` |
| OpenAI | GPT-6 Luna | `gpt-6-luna` |
| Anthropic | Claude Haiku 5.5 | `claude-haiku-5-5` |
| Anthropic | Claude Sonnet 5.6 | `claude-sonnet-5-6` |
| Anthropic | Claude Opus 5.6 | `claude-opus-5-6` |

Model catalog checked December 24, 2026. Availability depends on API account access and data-retention settings; Opus 5.6 has additional retention requirements.

- [OpenAI model catalog](https://developers.openai.com/api/docs/models)
- [OpenAI deprecations](https://developers.openai.com/api/docs/deprecations)
- [Claude model catalog](https://platform.claude.com/docs/en/models/overview)
- [Claude Messages API](https://platform.claude.com/docs/en/api/python/messages/create)

#### Using the Playground

1. Choose a model in the sidebar.
2. Enter optional System Prompts A and B.
3. Enter User Prompts A and B.
4. Set the output token limit and temperature where available.
5. Click **Generate and Compare** to produce two responses.
6. Compare responses, token counts, and latency.

The selected model is used for both prompts in one experiment. To compare GPT and Claude, repeat the same experiment with the other model and record the results.

The temperature slider is available for GPT-4o-mini. The newer Claude models in the menu omit sampling parameters, and the GPT-6 Luna demo uses default sampling settings. Different tokenizers and reasoning settings mean token counts and latency are not directly comparable across providers.

This playground is for text prompt engineering. It does not register or execute external tools.

Practice exercises are available in [exercises.md](PromptEngineering/exercises.md).

## 1. What is LLM
### Definition of LLM
- A Large Language Model is a **deep neural network**, typically based on the Transformer architecture, trained on billions or trillions of words from books, websites, code, and other sources to predict the next word (token) in a sequence.
- Built on the **Transformer architecture**, LLMs are trained on massive text datasets to learn patterns in grammar, semantics, logic, and world knowledge.
- It is **“large”** because:
    - It has **billions of parameters** (learned weights),
    - It is trained on **massive datasets**, and
    - It requires **high computational power** to train.

### Key Components of LLM
1. **Model Architecture (Transformer)**
- The **Transformer** is the foundation of all modern LLMs.
- It consists of repeating layers of:
    - **Self-Attention Mechanism** – lets the model focus on relevant words in context.
    - **Feedforward Neural Network** – processes and transforms embeddings.
    - **Normalization & Residual Connections** – stabilize training and preserve gradients.
2. **Tokenization Layer**
- Before text enters the model, it’s converted into tokens:
    - Uses **Byte Pair Encoding (BPE)** or **SentencePiece**.
    - Converts words/subwords into **numerical IDs**.
    - Enables models to process arbitrary text efficiently.
3. **Embedding Layer**
- Transforms token IDs into **dense vectors** (numerical representations).
- These embeddings encode:
    - **Semantic meaning** of words.
    - **Positional information** (so the model knows word order).
4. **Positional Encoding**
- Since Transformers don’t inherently know sequence order, **positional encodings** add this information.
    - Each token’s embedding is adjusted based on its position in the sentence.
    - Can be **sinusoidal** (static) or **learned** (trainable).
5. **Training Objectives**
- LLMs learn via pre-training on massive text corpora:
    - **Autoregressive (AR)** — predict the next token (used in GPT).
    - **Masked Language Modeling (MLM)** — predict masked tokens (used in BERT).
    - **Sequence-to-sequence** — predict target sequence from input (used in T5).


### Common Examples of LLMs

| LLM Family | Developer | Example Models | Key Characteristics |
|---|---|---|---|
| GPT | OpenAI | GPT-4o, GPT-5 | General-purpose reasoning, coding, and multimodal capabilities |
| Claude | Anthropic | Claude Sonnet, Claude Opus | Long-context processing, reasoning, and coding |
| Gemini | Google DeepMind | Gemini 2.5 Pro, Gemini 2.5 Flash | Multimodal understanding and reasoning |
| Llama | Meta | Llama 3, Llama 4 | Open-weight models, customizable and locally deployable |
| DeepSeek | DeepSeek | DeepSeek-V3, DeepSeek-R1 | Reasoning, coding, and computational efficiency |
| Qwen | Alibaba | Qwen2.5, Qwen3 | Multilingual understanding, coding, and reasoning |
| Mistral | Mistral AI | Mistral Large, Mixtral | Efficient language models and MoE architecture in Mixtral |
| Gemma | Google | Gemma 2, Gemma 3 | Lightweight open-weight models |
| BERT | Google | BERT Base, BERT Large | Encoder-based language understanding |
| T5 | Google | T5, FLAN-T5 | Encoder-decoder architecture for text-to-text tasks |

#### Classification by Model Architecture

- **Encoder-only Models**
    - Examples: BERT, RoBERTa
    - Mainly used for language understanding, text classification, and information extraction.

- **Decoder-only Models**
    - Examples: GPT, Llama, Claude, DeepSeek
    - Mainly used for text generation, conversational AI, coding, and reasoning.

- **Encoder-Decoder Models**
    - Examples: T5, BART
    - Mainly used for translation, summarization, and text-to-text generation.

#### Classification by Model Accessibility

- **Closed-weight Models**
    - Examples: GPT, Claude, Gemini
    - Model weights are not publicly available.
    - Typically accessed through APIs or hosted applications.

- **Open-weight Models**
    - Examples: Llama, DeepSeek-R1, Qwen3, Gemma
    - Model weights are publicly available for supported releases.
    - Can be deployed locally, fine-tuned, and customized, subject to their licenses.

#### LLM vs. AI Application

- An **LLM** is the underlying language model.
- An **AI application** is a product built using one or more models.
- For example:
    - GPT-4o → LLM
    - ChatGPT → AI application
    - Claude Sonnet → LLM
    - Claude.ai → AI application

## 2. Evolution of LLM

Large Language Models (LLMs) have evolved from traditional statistical language models into advanced AI systems capable of understanding language, generating content, reasoning, and interacting with external tools.

Although LLMs have evolved significantly, the **Transformer architecture**, introduced in 2017, remains the dominant foundation of modern LLMs.

### Historical Evolution

| Period | Development | Representative Models / Techniques | Key Improvement |
| ------ | ----------- | ---------------------------------- | --------------- |
| Before 2003 | Statistical Language Models | N-gram, Hidden Markov Model (HMM) | Predict words using statistical probabilities |
| 2003–2012 | Neural Language Models | Feedforward Neural Networks, Word Embeddings | Learn semantic representations of words |
| 2013–2016 | Sequential Language Models | RNN, LSTM, GRU, Seq2Seq | Capture sequential information and contextual dependencies |
| 2017 | Transformer | Self-Attention, Multi-Head Attention | Improve contextual understanding and parallel training |
| 2018–2019 | Pre-trained Language Models | GPT, BERT, GPT-2 | Pre-training and fine-tuning |
| 2020–2021 | Large-scale Language Models | GPT-3 | Scaling, Zero-shot, Few-shot, In-Context Learning |
| 2022–2023 | Instruction-tuned and Aligned LLMs | InstructGPT, ChatGPT, SFT, RLHF | Improve instruction following and human alignment |
| 2023–2024 | Multimodal and Knowledge-Augmented LLMs | GPT-4V, GPT-4o, Gemini, RAG | Process multiple modalities and access external knowledge |
| 2024–2025 | Reasoning LLMs | OpenAI o1, DeepSeek-R1 | Improve complex reasoning through reinforcement learning and test-time computation |
| 2025–Present | Agentic AI Systems | AI Agents, MCP, Tool Calling, LangGraph | Perform multi-step tasks and interact with external environments |

### Evolution of Language Model Architectures

- **Statistical Language Models**
    - N-gram
    - Hidden Markov Model (HMM)

- **Neural Language Models**
    - Feedforward Neural Networks (FNN)
    - Word Embeddings

- **Sequential Neural Networks**
    - Recurrent Neural Networks (RNN)
    - Long Short-Term Memory (LSTM)
    - Gated Recurrent Unit (GRU)
    - Sequence-to-Sequence (Seq2Seq)

- **Transformer Architecture**
    - Encoder-Only Transformer
    - Decoder-Only Transformer
    - Encoder-Decoder Transformer

- **Modern LLM Architectures**
    - Dense Transformer
    - Mixture of Experts (MoE) Transformer
    - State Space Models (SSMs)
        - S4
        - Mamba
        - Mamba-2
    - Hybrid Architectures
        - Transformer + SSM
        - Transformer + MoE + SSM

### Modern LLM Architectures

| Architecture | Core Mechanism | Representative Models |
| ------------ | -------------- | --------------------- |
| Dense Transformer | Self-Attention + Dense FFN | GPT-3, Llama 3, Gemma 3 |
| MoE Transformer | Self-Attention + Sparse Expert Networks | Mixtral, DeepSeek-V3, DeepSeek-R1, Llama 4 |
| State Space Model (SSM) | Internal State Updates | S4, Mamba, Mamba-2 |
| Hybrid Architecture | Attention + State Space Models or other sequence mechanisms | Jamba, Granite 4.0 Hybrid |

### Evolution of Transformer Components

| Component | Original Transformer (2017) | Modern LLMs |
| --------- | --------------------------- | ----------- |
| Architecture | Encoder-Decoder | Mostly Decoder-Only for generative LLMs |
| Attention | Multi-Head Attention (MHA) | MHA, MQA, GQA, MLA |
| Positional Encoding | Sinusoidal Encoding | RoPE, ALiBi |
| Normalization | LayerNorm | RMSNorm, LayerNorm |
| Activation Function | ReLU | SwiGLU, GELU |
| Feed-Forward Network | Dense FFN | Dense FFN, MoE |
| Attention Implementation | Standard Attention | FlashAttention |
| Training | Task-specific Training | Pre-training and Post-training |
| Input Modality | Text | Text, Image, Audio, Video |
| Context Length | Relatively Short | Long Context Windows |

### Different Dimensions of Modern LLM Development

| Category | Concepts and Technologies |
| -------- | ------------------------- |
| Model Architecture | Transformer, MoE, SSM, Mamba, Hybrid Architecture |
| Attention Mechanism | Self-Attention, MHA, MQA, GQA, MLA |
| Pre-training | Autoregressive Language Modeling (AR), Masked Language Modeling (MLM) |
| Post-training | SFT, RLHF, RLAIF, DPO, GRPO |
| Fine-tuning | Full Fine-tuning, PEFT, LoRA, QLoRA |
| Inference Optimization | KV Cache, FlashAttention, Speculative Decoding |
| Model Compression | Quantization, Pruning, Knowledge Distillation |
| Reasoning | Chain-of-Thought, Reinforcement Learning, Test-Time Compute |
| Prompt Engineering | Zero-shot, Few-shot, In-Context Learning |
| Knowledge Augmentation | RAG, Advanced RAG, Graph RAG, Agentic RAG |
| Multimodality | Text, Image, Audio, Video |
| Agentic AI | AI Agents, ReAct, Multi-Agent Systems |
| External Integration | Function Calling, Tool Calling, MCP |
| Application Frameworks | LangChain, LangGraph |

### Summary

- Transformer remains the dominant architecture of modern LLMs.
- MoE improves model scalability through sparse expert activation.
- SSM provides an alternative approach to sequence modeling.
- Hybrid architectures combine the advantages of different architectures.
- Modern LLM development involves improvements in architecture, training, inference, reasoning, and external integration.
- RAG, reasoning models, and AI agents do not necessarily replace the underlying Transformer architecture.

Note: The historical periods are approximate and overlap. These categories represent educational groupings rather than officially standardized generations of LLMs.

## 3. Basic Concepts

### 3.1 Token & Tokenization

#### Token
- **Definition**:
    - A token is a unit of text processed by a language model, usually a word, subword, character, or symbol.
- **Examples**:
    - "I love cats" → [I] [love] [cats]
    - "unbelievable" → [un] [believ] [able]
- **Why it matters**:
    - Input and output lengths are measured in tokens.
    - LLM pricing, context window, and computational cost depend on token count.

#### Tokenization
- Tokenization is the process of converting raw text into tokens and mapping them to numerical IDs.
- **Common tokenization algorithms**:
    - Byte Pair Encoding (BPE)
    - WordPiece
    - Unigram
- **Pipeline**:

```text
Raw Text
    ↓
Tokenizer
    ↓
Tokens
    ↓
Token IDs
    ↓
Embedding Layer
```

#### Vocabulary
- A vocabulary is the complete set of tokens recognized by a tokenizer.
- Each token is associated with a unique numerical ID.
- Vocabulary size influences the size of the embedding layer and output layer.

#### Special Tokens
- Special tokens represent structural information rather than ordinary text.
- **Common examples**:
    - BOS: Beginning of Sequence
    - EOS: End of Sequence
    - PAD: Padding
    - MASK: Masked Token
    - UNK: Unknown Token
- Different models use different special tokens.


### 3.2 Parameters & Hyperparameters

#### Parameters
- Parameters are internal numerical values learned during model training.
- They determine how the model transforms inputs into outputs.
- **Examples**:
    - GPT-3: 175 billion parameters
    - BERT Large: 340 million parameters

#### Weights & Biases
- **Weights**:
    - Determine the strength and influence of input features.
- **Biases**:
    - Adjust the output of a neural network layer.

$$
y=f(Wx+b)
$$

- W: Weights
- x: Input
- b: Bias
- f: Activation Function

#### Hyperparameters
- Hyperparameters are external configurations that control model training or inference.
- They are not ordinary model parameters learned through training.
- **Examples**:
    - Learning Rate
    - Batch Size
    - Number of Layers
    - Hidden Dimension
    - Temperature
    - Top-K
    - Top-P

#### Parameters vs. Hyperparameters

| Aspect | Parameters | Hyperparameters |
|---|---|---|
| Source | Learned during training | Configured externally |
| Examples | Weights, Biases | Learning Rate, Batch Size |
| Purpose | Represent learned patterns | Control model behavior |
| Updated by optimizer | Yes, if trainable | Normally no |


### 3.3 Embeddings

#### Embedding
- Embeddings are high-dimensional numerical vector representations of tokens, sentences, documents, or other data.
- They can capture semantic and contextual relationships.
- **Applications**:
    - Semantic Search
    - RAG
    - Text Classification
    - Recommendation Systems

#### Embedding Space
- An embedding space is a multidimensional vector space where embeddings are represented.
- Semantically similar content tends to be located close together.

```text
King  ─── Queen

Man   ─── Woman


Cat   ─── Dog
```

#### Similarity Measurements
- Used to measure relationships between embedding vectors.
- **Common methods**:
    - Cosine Similarity
    - Dot Product
    - Euclidean Distance

##### Cosine Similarity

$$
\cos(\theta)=\frac{A\cdot B}{||A||||B||}
$$

- Measures the similarity of vector directions.
- Values range from -1 to 1.

#### Positional Encoding
- Attention alone does not inherently encode token order.
- Positional encoding provides information about token positions.
- **Common approaches**:
    - Sinusoidal Positional Encoding
    - Learned Positional Embeddings
    - Rotary Position Embedding (RoPE)


### 3.4 Transformer Architecture

#### Transformer
- The Transformer is the foundational architecture of most modern LLMs.
- It uses attention mechanisms to capture relationships between tokens.

#### Encoder & Decoder
- **Encoder-only**:
    - Mainly used for language understanding.
    - Example: BERT.
- **Decoder-only**:
    - Mainly used for autoregressive text generation.
    - Examples: GPT, Llama.
- **Encoder-Decoder**:
    - Used for sequence-to-sequence tasks.
    - Examples: T5, BART.

#### Attention Mechanism
- Attention allows the model to assign different importance to different input representations.
- **Three major components**:
    - Query (Q): What information am I looking for?
    - Key (K): What information is available for matching?
    - Value (V): What information can be retrieved?

$$
Attention(Q,K,V)=softmax(\frac{QK^T}{\sqrt{d_k}})V
$$

#### Self-Attention
- Self-attention allows tokens to attend to other permitted tokens within the same sequence.
- It helps capture contextual relationships between words.

#### Hidden States
- Hidden states are intermediate numerical representations produced by neural network layers.
- Each Transformer layer transforms the hidden states from the previous layer.
- They encode contextual information about tokens.


### 3.5 Model Output & Probability

#### Logits
- Logits are raw, unnormalized scores produced by a model.
- An autoregressive LLM produces a logit for each token in its vocabulary when predicting the next token.

#### Softmax
- Softmax converts logits into a probability distribution.
- All resulting probabilities sum to 1.

$$
P_i=\frac{e^{z_i}}{\sum_j e^{z_j}}
$$

- **Example**:

| Token | Logit | Probability |
|---|---:|---:|
| Cat | 3.0 | 66.5% |
| Dog | 2.0 | 24.5% |
| Bird | 1.0 | 9.0% |

#### Temperature
- Temperature controls the randomness of token sampling.

$$
P_i=\frac{e^{z_i/T}}{\sum_j e^{z_j/T}}
$$

- Lower temperature:
    - More focused probability distribution.
- Higher temperature:
    - More diverse probability distribution.

#### Top-K Sampling
- Restricts token sampling to the K most probable tokens.

#### Top-P Sampling
- Restricts token sampling to the smallest set of highest-probability tokens whose cumulative probability reaches P.

#### Output Generation Pipeline

```text
Hidden States
    ↓
Output Layer
    ↓
Logits
    ↓
Temperature Scaling
    ↓
Softmax
    ↓
Top-K / Top-P Filtering (Optional)
    ↓
Token Selection
```


### 3.6 Model Training

#### Pre-training
- The initial training stage in which a model learns general language patterns from large datasets.
- **Common objectives**:
    - Autoregressive Language Modeling
    - Masked Language Modeling
    - Denoising Objectives

#### Post-training
- Additional training performed after pre-training to improve model capabilities and behavior.
- **Common techniques**:
    - Supervised Fine-Tuning (SFT)
    - Reinforcement Learning from Human Feedback (RLHF)
    - Direct Preference Optimization (DPO)
- **Purpose**:
    - Improve instruction following.
    - Improve reasoning capabilities.
    - Align model behavior with human preferences.

#### Fine-Tuning
- Fine-tuning adapts a pre-trained model to a specific task or domain through additional training.
- **Common approaches**:
    - Full Fine-Tuning
    - Parameter-Efficient Fine-Tuning (PEFT)
    - LoRA
    - QLoRA
    - Adapter Tuning

#### Loss Function
- A loss function measures the error between model predictions and expected outputs.
- Training attempts to minimize the loss.
- Cross-Entropy Loss is commonly used in language modeling.

$$
L=-\sum_i y_i\log(p_i)
$$

#### Gradient Descent
- An optimization technique that updates model parameters to minimize the loss.

$$
\theta_{new}=\theta_{old}-\eta\nabla_\theta L
$$

- θ: Model Parameters
- η: Learning Rate
- L: Loss Function

#### Backpropagation
- Backpropagation calculates gradients of the loss with respect to model parameters.
- An optimizer uses these gradients to update trainable parameters.

#### Training Pipeline

```text
Training Data
    ↓
Tokenization
    ↓
Forward Pass
    ↓
Calculate Loss
    ↓
Backpropagation
    ↓
Optimizer
    ↓
Update Parameters
    ↓
Repeat
```


### 3.7 Model Types

#### Foundation Model
- A model trained on broad datasets that can be adapted to many downstream tasks.
- Foundation models can be adapted through prompting, fine-tuning, and other techniques.

#### Base Model
- A model primarily trained using general language modeling objectives.
- Typically designed to predict or complete text.

#### Instruct Model
- A model further trained to understand and follow human instructions.
- Better suited for conversational applications and question answering.

#### Base Model vs. Instruct Model

| Aspect | Base Model | Instruct Model |
|---|---|---|
| Objective | Text Prediction | Instruction Following |
| Training | Primarily Pre-training | Pre-training + Post-training |
| Typical Use | Model Adaptation | Chatbot, Assistant |
| Example | Llama 3 Base | Llama 3 Instruct |


### 3.8 Inference & Text Generation

#### Inference
- Inference is the process of using a trained model to generate predictions or responses.
- Unlike training, inference normally does not update model parameters.

#### Autoregressive Generation
- Generates output one token at a time.
- Each generated token becomes part of the context for predicting the next token.

```text
The
The cat
The cat is
The cat is sleeping
The cat is sleeping.
```

#### Decoding Strategies
- Determine how output tokens are selected from the predicted probability distribution.
- **Common strategies**:
    - Greedy Decoding
    - Beam Search
    - Temperature Sampling
    - Top-K Sampling
    - Top-P Sampling

#### KV Cache (Key-Value Cache)
- Stores previously computed Key and Value tensors during autoregressive generation.
- Avoids repeatedly calculating these tensors for previous tokens.
- **Advantages**:
    - Reduces redundant computation.
    - Improves inference speed.
- **Trade-off**:
    - Requires additional memory.

#### Prefill & Decode
- Autoregressive LLM inference generally consists of two phases.

##### Prefill
- Processes the input prompt.
- Computes the initial KV Cache.
- Produces logits for selecting the first output token.

##### Decode
- Generates subsequent output tokens sequentially.
- Reuses the KV Cache.

#### Inference Pipeline

```text
User Prompt
    ↓
Tokenization
    ↓
Prefill
    ↓
Initialize KV Cache
    ↓
Select First Token
    ↓
Decode Subsequent Tokens
    ↓
Stopping Condition
    ↓
Final Response
```

### 3.9 Prompt & Context

#### Prompt
- A prompt is the input text or instruction provided to an LLM.
- **Examples**:
    - Explain quantum computing.
    - Translate this sentence into French.

#### Context Window
- The maximum number of tokens a model can process within its supported context.
- Determines how much input and generated context can be handled.

#### Prompt Engineering
- The process of designing and optimizing prompts to guide model behavior.
- **Common techniques**:
    - Zero-Shot Prompting
    - Few-Shot Prompting
    - Chain-of-Thought Prompting
    - Role Prompting

#### Context Engineering
- The process of selecting, organizing, and managing information supplied to an LLM.
- **Common components**:
    - System Instructions
    - User Query
    - Conversation History
    - Retrieved Documents
    - Tool Definitions
    - Tool Results
    - Memory

#### Prompt Engineering vs. Context Engineering

| Aspect | Prompt Engineering | Context Engineering |
|---|---|---|
| Focus | Instructions | Overall Information |
| Scope | Prompt Design | Entire Model Context |
| Examples | Few-Shot Prompting | RAG, Memory, Tool Results |


### 3.10 Evaluation Metrics

#### Perplexity
- Measures how well a language model predicts a sequence.
- It is the exponential of the average negative log-likelihood.

$$
PPL=e^{Loss}
$$

- Lower perplexity indicates better predictive performance on the evaluated data.

#### Accuracy
- Measures the proportion of correct predictions.

$$
Accuracy=\frac{TP+TN}{TP+TN+FP+FN}
$$

#### Precision
- Measures the proportion of predicted positives that are actually positive.

$$
Precision=\frac{TP}{TP+FP}
$$

#### Recall
- Measures the proportion of actual positives correctly identified.

$$
Recall=\frac{TP}{TP+FN}
$$

#### F1 Score
- The harmonic mean of Precision and Recall.

$$
F1=2\times\frac{Precision\times Recall}{Precision+Recall}
$$


#### BLEU (Bilingual Evaluation Understudy)

- **Definition**:
    - BLEU is a text generation quality metric originally designed for machine translation.
    - It measures n-gram overlap between model-generated text and reference text.

- **How it works**:
    1. Split generated and reference text into n-grams.
    2. Calculate modified n-gram precision.
    3. Calculate the weighted geometric mean of n-gram precision scores.
    4. Apply a brevity penalty to penalize overly short outputs.

- **Formula**:

$$
BLEU=BP\cdot\exp\left(\sum_{n=1}^{N}w_n\log p_n\right)
$$

- BP: Brevity Penalty
- N: Maximum n-gram size (typically 4)
- w_n: Weight assigned to each n-gram size
- p_n: Modified n-gram precision

- **Interpretation**:
    - BLEU = 1 (or 100): Maximum overlap score.
    - BLEU ≈ 0: Little overlap.
    - Higher BLEU generally indicates greater similarity to reference translations.

- **Used for**:
    - Machine Translation
    - Text Generation
    - Summarization

- **Diagram of BLEU**:

![BLEU Workflow](images/BLEU_workflow.png)


#### ROUGE (Recall-Oriented Understudy for Gisting Evaluation)
- Measures textual overlap between generated text and reference text.
- Commonly used for summarization evaluation.
- **Common variants**:
    - ROUGE-1: Unigram Overlap
    - ROUGE-2: Bigram Overlap
    - ROUGE-L: Longest Common Subsequence

#### Summary of Evaluation Metrics

| Metric | Purpose | Desired Value |
|---|---|---|
| Perplexity | Predictive Performance | Lower |
| Accuracy | Overall Correctness | Higher |
| Precision | Positive Prediction Quality | Higher |
| Recall | Positive Instance Coverage | Higher |
| F1 Score | Balance Precision and Recall | Higher |
| BLEU | Translation Similarity | Higher |
| ROUGE | Text Overlap | Higher |


### 3.11 Inference Performance

#### Latency
- Measures the time required to process a request.
- Commonly measured in milliseconds or seconds.

#### Throughput
- Measures how much work a system completes within a given period.
- **Common measurements**:
    - Requests per Second
    - Tokens per Second

#### TTFT (Time to First Token)
- Measures the time between submitting a request and receiving the first generated token.
- Influenced by:
    - Prompt Length
    - Model Size
    - Hardware Performance
    - Request Queuing
    - Prefill Computation

#### TPS (Tokens per Second)
- Measures the number of tokens processed or generated per second.
- **Output TPS**:
    - Measures token generation speed.
- **Aggregate TPS**:
    - Measures total token throughput across requests.

#### TPOT (Time per Output Token)
- Measures the average time required to generate each subsequent output token after the first token.
- Lower TPOT generally means faster text generation.

#### Summary of Inference Performance

| Metric | Measures | Desired Value |
|---|---|---|
| Latency | Response Time | Lower |
| Throughput | System Capacity | Higher |
| TTFT | Initial Response Speed | Lower |
| TPS | Token Processing Speed | Higher |
| TPOT | Time per Generated Token | Lower |


### 3.12 Model Limitations

#### Hallucination
- Occurs when an LLM generates fabricated or unsupported information.
- **Examples**:
    - Invented Citations
    - Nonexistent API Methods
    - Unsupported Facts
- **Mitigation Techniques**:
    - RAG
    - Grounding
    - Tool Calling
    - Output Verification

#### Knowledge Cutoff
- Refers to the approximate time boundary of a model's training knowledge.
- The model may not know about more recent events.
- RAG and external tools can provide updated information.

#### Catastrophic Forgetting
- Occurs when learning new tasks causes a model to lose previously learned capabilities.
- Can occur during fine-tuning or continual learning.
- **Potential mitigation techniques**:
    - Parameter-Efficient Fine-Tuning
    - Experience Replay
    - Regularization
    - Freezing Selected Parameters


### 3.13 LLM Application Concepts

#### Grounding
- Connects model-generated responses to supporting external information.
- **Common sources**:
    - Retrieved Documents
    - Databases
    - Knowledge Graphs
    - API Responses
- Helps reduce hallucinations but does not guarantee correctness.

#### Tool Calling (Function Calling)
- Allows an LLM to request the execution of external functions or services.
- **Examples**:
    - Database Queries
    - Web Search
    - Calculator
    - External APIs

```text
User Query
    ↓
LLM
    ↓
Tool Call
    ↓
Application Executes Tool
    ↓
Tool Result
    ↓
LLM
    ↓
Final Answer
```

#### Structured Output
- Allows an LLM to generate responses following a predefined structure or schema.
- **Common formats and constraints**:
    - JSON
    - XML
    - JSON Schema
- **Applications**:
    - Information Extraction
    - API Integration
    - Automated Workflows
    - AI Agents

## [4. Transformers](./Transformer/readme.md)

## 5. What are some common pre-training objectives for LLMs, and how do they work?
### 5.1  Masked Language Modeling (MLM)
- **Used in models like**: BERT, RoBERTa
- **How it works**:
    - Random tokens in a sentence are masked (replaced with `[MASK]`).
    - The model is trained to predict the masked word using both left and right context (i.e., it's **bidirectional**).
### 5.2 Autoregressive Language Modeling (AR)
- **Used in models like**: GPT, GPT-2, GPT-3, GPT-4


## 6. How do you measure the performance of an LLM?
### 6.1 🔢 Perplexity
- **definition**:
Perplexity is a measurement of how well a language model predicts a sequence. It is the exponential of the average negative log-likelihood of the predicted tokens.
- **formula**:
Perplexity = *e*^Loss
- **interpretation**:
    **Low perplexity** → Model is confident and accurate in predicting the next tokens.
    **High perplexity** → Model is "surprised" by the actual tokens.
- **Use Case**:
    - Commonly used for **language modeling** and **text generation** tasks.

### 6.2 🧮 Accuracy
- **definition**:
Accuracy is the ratio of **correct predictions to total predictions**. It is commonly used in classification tasks (e.g., sentiment analysis, text classification).
- **formula**:
Accuracy = Number of Correct Predictions / Total Predictions
- **Interpretation**:
    - A higher accuracy value indicates better performance, though it can be misleading on **imbalanced datasets** (where some labels dominate).
### 6.3 F1 Score
- **definition**:
F1 Score is the **harmonic mean** of Precision and Recall. It is especially useful for imbalanced datasets.

- **Precision** = How many of the predicted positives are correct?

- **Recall** = How many of the actual positives did the model catch?

- **formula**:
F1=(2*Precision*Recall)/(Precision+Recall)

### 6.4 BLEU (Bilingual Evaluation Understudy) Score
#### **Definition**:
- BLEU measures how close the model-generated text is to one or more **reference translations**.
- It evaluates **machine translation** and **text generation** quality by comparing overlapping **n-grams** (word sequences).

#### **How it works**:
1. Split sentences into n-grams (e.g., unigrams, bigrams, trigrams).
2. Count overlapping n-grams between generated and reference text.
3. Apply a **brevity penalty** to prevent favoring overly short outputs.

#### **Interpretation**:
- **BLEU = 1 (100%)** → Perfect match.
- **Higher BLEU** = better translation fluency and adequacy.

#### Use Case:
- Commonly used in **machine translation**, **text summarization**, and **paraphrasing models**.

### 6.5 ROUGE (Recall-Oriented Understudy for Gisting Evaluation)
- **Definition**
    - ROUGE measures the overlap between **generated text** and **reference text**.
    - It’s primarily used for **summarization** and **text generation** tasks.
- **Variants**:
    - **ROUGE-N**: n-gram overlap (e.g., ROUGE-1 = unigram, ROUGE-2 = bigram).
    - **ROUGE-L**: Longest Common Subsequence (LCS)-based overlap.
    - **ROUGE-S**: Skip-bigram co-occurrence.
- **Formula (simplified)**:
    - ROUGE-N=Overlapping N-grams​/Total N-grams in Reference
- **Interpretation**
    - High **ROUGE recall** = generated text covers key reference content.
    - High **ROUGE precision** = concise and relevant summary.
- **Use Case**:
    - Evaluates **automatic summarization**, **headline generation**, and **answer synthesis**.

### Summary Table

| **Metric**     | **Purpose**                            | **Best For**            | Desired Value |
| -------------- | -------------------------------------- | ----------------------- | ------------- |
| **Perplexity** | Predictive uncertainty                 | Language modeling       | Lower         |
| **Accuracy**   | Overall correctness                    | Classification          | Higher        |
| **F1 Score**   | Balance between precision & recall     | NER, sentiment, QA      | Higher        |
| **BLEU**       | Quality of generated vs reference text | Translation, generation | Higher        |
| **ROUGE**      | Overlap with human summaries           | Summarization           | Higher        |

## 7. Techniques for Controlling the Output of an LLM
These methods let developers influence how a model responds, balancing between randomness, relevance, creativity, and determinism.
### 7.1 🔥 Temperature
#### **What it does:** 
Controls the level of randomness in token selection.
#### How it works:
During generation, the model uses probabilities to decide the next token. Temperature scales these probabilities:
- A **lower value** (e.g., 0.2) sharpens the distribution — the model is more confident and **chooses the most likely next word**, producing **deterministic and repetitive** outputs.
- A **higher value** (e.g., 1.0 or 1.5) flattens the distribution, allowing for more **diverse, creative, and unpredictable** text.

#### 🧊 Low Temperature (temperature=0.2)
- Explanation:
    - The output is **coherent**, **rhythmic**, and **safe**.
    - GPT-4 chooses tokens with the highest probability, so it sticks to standard poetic themes.
    - Less creative surprises, but more syntactically correct and “professional” sounding.

- ✅ Ideal for:
    - Factual tasks
    - Formal documentation
    - Summarization
    
#### High Temperature (temperature=1.0)
- Explanation:
    - The output is **more imaginative and colorful**.
    - Words like "Emerald galaxies", "ink-black canvas" indicate a **creative leap**.

### 7.2 🎯 Top-K Sampling
- **What it does**: Restricts the token selection pool to the **top K most probable tokens** at each generation step.
- **How it works**: If `top_k=50`, the model only chooses from the top 50 most likely next tokens rather than considering all options.


### 7.3 Top-p Sampling
#### 🔍 What Is Top-P Sampling?
Top-P sampling chooses from the smallest set of tokens whose cumulative probability exceeds the threshold p. Lower values restrict choice to high-confidence tokens; higher values allow more diverse token selection.

#### Explanation in Example
- 0.3:
    - **Summary**: Output is short and nearly identical to 0.6; it stops mid-sentence.
    - **Behavior**: Most focused — selects tokens only from the top ~30% cumulative probability mass. Tends to be **highly relevant but less diverse**.
- 0.6:
    - **Summary**: Nearly identical to 0.3.
    - **Behavior**: Balanced — more flexible than 0.3 but still somewhat focused, but still constrained to safe outputs.
- 0.8 
    - **Summary**: Output starts to diversify — adds some background explanation.

## 8. Hyperparameters
### What are LLM Parameters?
- **Parameters** are the internal values of a model that are **learned automatically during training**.
- They define how the model interprets input and produces output.
- **Examples**
    - **Weights** — the strength of connections between neurons.
    - **Biases** — the offset added to activations before applying non-linear functions.
- In mathematical terms, for a single neuron:
    - y=f(Wx+b)
- where:
    - 𝑊 → weights (parameters)
    - 𝑏 → bias (parameter)
    - f → activation function (e.g., ReLU or GELU)
    - 𝑦 → output of that layer
- 𝑦 → output of that layer
- When you train a large model like GPT, the training algorithm (usually gradient descent) **adjusts millions or billions of these weights and biases** so the model’s predictions match real examples.

### How LLM Parameters Are Learned
- Parameters are updated during training using **backpropagation** and **gradient descent**:
    - The model predicts an output (e.g., next token).
    - The loss function (like cross-entropy) compares prediction vs. ground truth.
    - The optimizer computes **gradients** (how much each parameter contributed to the error).
    - Parameters are updated:
    $$
    \theta_{new} = \theta_{old} - \eta \cdot \nabla_{\theta}L
    $$
    - where:
        - 𝜃 → parameter (weight/bias)
        - 𝜂 → learning rate (hyperparameter)
        - L → loss function
- This process repeats billions of times until the model “learns” patterns in the dataset.

### What are Hyperparameters?
- Hyperparameters are **external configuration settings** that control how the model learns — not what it learns.
- Unlike parameters, **hyperparameters are not learned automatically**.
- They are set manually before or during training and can drastically change the model’s quality, speed, and stability.
- **Examples**
    - **Learning rate** → how big each update step is.
    - **Batch size** → how many samples per update.
    - **Number of layers**, **hidden size**, **number of heads** → define model architecture.
    - **Dropout rate**, **weight decay** → regularization strength.
    - **Temperature**, **top-p**, **top-k** → affect randomness during generation.

### Relationship Between Parameters and Hyperparameters

| **Category**       | **Parameters**                               | **Hyperparameters**                           |
| ------------------ | -------------------------------------------- | --------------------------------------------- |
| **Definition**     | Internal weights/biases learned by the model | External settings chosen by humans            |
| **Examples**       | Layer weights, embedding vectors, biases     | Learning rate, batch size, dropout            |
| **Who sets them?** | Automatically updated by optimizer           | Defined manually by developer                 |
| **Storage**        | Inside model checkpoint                      | In config or training script                  |
| **Effect**         | Determines model knowledge                   | Determines training behavior and output style |

### Dataset Collection
- **dataset** — this is the source of knowledge the model learns from.
- The dataset provides examples (e.g., text, code, conversations).
- The **training algorithm** uses those examples to **adjust parameters**.
- The **hyperparameters** guide how that learning happens — for instance:
    - A **high learning rate** → model learns faster but may become unstable.
    - A **low learning rate** → more stable but slower learning.
    - A **larger batch size** → smoother gradients but more memory usage.

### Three major types of parameters in Large Language Models
#### Weights
- Weights are **trainable parameters** that determine the **strength or importance of each input** when generating outputs.
- In a neural network, every connection between two neurons has an associated **weight value**.
#### Biases
- Biases are **constant values added to the output of a neuron** before applying the activation function.
#### Hyperparameters
- **Definition**
    - Hyperparameters are **external configurations** set by developers **before training**.
#### Categories of Hyperparameters
- **Architecture Hyperparameters**
    - Number of layers (`num_layers`)
    - Hidden dimension size (`hidden_size`)
    - Number of attention heads (`num_heads`)
    - Feedforward dimension (`ffn_dim`)

- **Training Hyperparameters**: Affect how learning progresses
    - **Learning rate** → step size for weight updates
    - **Batch size** → number of samples per gradient update
    - **Dropout rate** → fraction of neurons deactivated to prevent overfitting
    - **Optimizer type** → e.g., AdamW, Adafactor
- **Inference Hyperparameters**:Affect how the model generates text
    - **Temperature** → controls randomness (higher = more creative)
    - **Top-p (nucleus) sampling** → restricts output to top probability mass
    - **Top-k** → restricts output to k most probable tokens
- **Memory and Compute Hyperparameters**
    - **Context window size** → max number of tokens model can “remember”
    - **Precision type (fp16/fp32)** → affects computation speed and accuracy
    - **Gradient accumulation steps** → balance between memory use and batch size
- **Output Quality Hyperparameters**: Used to fine-tune generation style
    - **Repetition penalty** → prevents the model from looping phrases

## 9. How can you incorporate external knowledge into an LLM?
- LLMs (Large Language Models) are trained on vast corpora of text, but their knowledge is static — limited to what they saw during training.
- To make them useful in **real-world**, **dynamic**, or **domain-specific applications**, we can inject external knowledge in several ways:
### 9.1 Knowledge Graph Integration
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

#### Summary Of Knowledge Graphs

| **Feature**                | **Description**                                    | **Example**                           |
| -------------------------- | -------------------------------------------------- | ------------------------------------- |
| **Semantic Relationships** | Captures meaningful links between entities         | (France) — [hasCapital] → (Paris)     |
| **Queryable Structures**   | Supports powerful SPARQL/Cypher queries            | “Find all scientists born in Germany” |
| **Scalability**            | Can handle billions of facts from multiple sources | Google Knowledge Graph                |
| **Examples**               | Google Knowledge Graph, Wikidata                   | Billions of entity triples            |

### 9.2 RAG
#### Concept
- RAG combines **retrieval** (finding relevant data) with **generation** (LLM producing output).
- When the user asks a question, the system first retrieves documents or passages from a **vector database(VDB)** — such as FAISS or Chroma — and then **feeds those retrieved chunks** into the prompt context for the LLM to generate a grounded answer.
- **Pipeline**:
1. Embed all documents into vectors and store in a database.
2. Convert the user query to an embedding vector.
3. Retrieve similar chunks using cosine similarity.
4. Pass retrieved chunks + question → LLM for response.

### 9.3 Fine-Tuning with Domain-Specific Data
- **Concept**:
    - Fine-tuning allows an LLM to specialize in a specific domain — for example, medical terminology, legal reasoning, or software engineering — by training it further on curated datasets.
    - This approach **changes model weights** to integrate domain expertise permanently.
- **Process**:
1. Collect domain-specific training data (e.g., Q&A pairs).
2. Format it properly (JSONL for supervised fine-tuning).
3. Train the model using frameworks like Hugging Face Transformers.

### 9.4 Prompt Engineering
#### 🧩 Definition and Core Concepts
- Prompt engineering is the **art and science of designing prompts**—structured questions or instructions—to guide an AI model, especially a Large Language Model (LLM), toward a desired output.
- It acts as the **interface between human intent and machine output**, determining how clearly the model understands and executes a task.
- Think of prompt engineering like teaching a child through questions:
    - A vague prompt (“Tell me about space”) yields a generic answer.
    - A refined prompt (“Explain how black holes distort space-time using an analogy”) guides reasoning toward a **specific goal**.
#### ⚙️ The Technical Side of Prompt Engineering
- Prompt engineering is not only about wording—it also relies on an understanding of **LLM internals**, which influence how prompts are processed and interpreted.
1. **Model Architectures**
- Large Language Models like GPT, BERT, or LLaMA are built on Transformer architectures.
- Transformers use **self-attention mechanisms** to understand context by weighing the importance of each word in a sequence relative to others.
- Understanding this helps prompt engineers design better context-driven inputs:
    - Place key information at the **beginning** of the prompt.
    - Maintain consistent **instruction** → **context** → **question** flow.
    - Avoid overly long or redundant inputs that dilute attention focus.
2. **Training Data and Tokenization**
- LLMs are trained on massive datasets and process text as **tokens**—smaller units of meaning.
- The model’s understanding of a prompt depends on **how it tokenizes** words.
- For instance:
    - "ChatGPT" might be one token in one model, two in another.
    - Token limits (like 4096 or 8192) also affect how much context fits in memory.
3. **Model Parameters**:
- Each LLM has millions or billions of parameters that determine its learned representations.
- During fine-tuning, these parameters adjust how the model responds to instructions.
- While users can’t modify parameters directly, understanding their role helps interpret **model bias**, **style**, and **confidence**.

## 10. Comparison between RAG and Fine-Tuning

- Both **Fine-Tuning** and **Retrieval-Augmented Generation (RAG)** are powerful strategies for adapting and improving Large Language Models (LLMs).
- They differ in **how** they enhance model performance, **where** knowledge is stored, and **when** each is best used.
- Fine-tuning improves the model by modifying its trainable parameters, while RAG improves the model's responses by providing relevant external information during inference.
- These two approaches are not mutually exclusive and can be combined to build more powerful and reliable LLM applications.

#### 📌 Concept Overview

| Aspect | **Fine-Tuning** | **Retrieval-Augmented Generation (RAG)** |
| --- | --- | --- |
| **Definition** | Further trains a pre-trained model on task-specific or domain-specific data. | Combines information retrieval with language generation. |
| **Primary Goal** | Adapt model behavior, capabilities, and task performance. | Provide relevant, accurate, and up-to-date knowledge. |
| **Knowledge Source** | Parametric knowledge stored in model weights. | Non-parametric knowledge stored in external sources. |
| **Knowledge Storage** | Model parameters or trained adapters. | Databases, documents, knowledge graphs, and APIs. |
| **Model Parameters** | Modified during training. | Usually unchanged. |
| **Knowledge Updates** | Usually requires additional training. | Update the external knowledge base or index. |
| **Training Required** | Yes. | Usually not for the generator. |
| **Data Requirements** | High-quality training examples. | Relevant documents or structured information. |
| **Training Cost** | Moderate to high, depending on the method. | Generally lower because generator retraining is unnecessary. |
| **Inference Cost** | Standard model inference cost. | Additional retrieval and context-processing costs. |
| **Inference Latency** | Usually lower without external retrieval. | Potentially higher due to retrieval and reranking. |
| **Hallucination Mitigation** | Can improve task-specific accuracy but does not guarantee factual correctness. | Can reduce hallucinations through external evidence. |
| **Explainability** | Difficult to identify where specific knowledge originated. | Can provide references and source citations. |
| **Customization** | Strong control over behavior, style, and output format. | Strong control over the information supplied to the model. |
| **Maintenance** | Dataset management, retraining, and model versioning. | Knowledge base management, indexing, and retrieval optimization. |
| **Example Use** | Sentiment classification or specialized customer support. | Legal assistants retrieving the latest laws and regulations. |

#### ⚙️ How Each Works

##### Fine-Tuning Process

1. Select a suitable **pre-trained model**.
2. Gather a high-quality **training dataset** relevant to the target task or domain.
3. Preprocess and tokenize the training data.
4. Perform training to adjust model parameters using techniques such as:
    - Full Fine-Tuning
    - Parameter-Efficient Fine-Tuning (PEFT)
    - LoRA
    - QLoRA
5. Evaluate the fine-tuned model using a separate validation or test dataset.
6. Deploy the fine-tuned model for consistent, specialized tasks.

```mermaid
flowchart TD
    A["Pre-trained LLM"] --> C["Fine-Tuning"]
    B["Task-Specific Training Dataset"] --> C
    C --> D["Loss Calculation"]
    D --> E["Backpropagation and Parameter Updates"]
    E --> F["Fine-Tuned LLM"]
    F --> G["Task-Specific Response"]

    style C fill:#7c3aed,color:#fff
    style E fill:#7c3aed,color:#fff
    style F fill:#2563eb,color:#fff
```

- Fine-tuning adapts the model during the **training stage**.
- The resulting model contains updated weights or trained adapters.
- During inference, the model uses its learned capabilities to generate responses.

##### RAG Process

1. Collect external information from documents, databases, websites, or APIs.
2. Split documents into smaller chunks when appropriate.
3. Convert document chunks into embeddings and store them in a vector database for dense retrieval.
4. Receive a user query.
5. Retrieve relevant documents using:
    - Semantic Search
    - Keyword Search
    - Hybrid Search
    - Knowledge Graph Retrieval
6. Optionally rerank the retrieved documents to improve relevance.
7. Insert the retrieved information into the model prompt.
8. Generate a context-aware response using the LLM.

```mermaid
flowchart TD
    A["External Documents"] --> B["Document Chunking"]
    B --> C["Embedding Model"]
    C --> D["Vector Database"]

    E["User Query"] --> F["Retriever"]
    D --> F
    F --> G["Relevant Documents"]
    G --> H["Augmented Prompt"]
    E --> H
    H --> I["Pre-trained LLM"]
    I --> J["Grounded Response"]

    style D fill:#2563eb,color:#fff
    style F fill:#16a34a,color:#fff
    style H fill:#16a34a,color:#fff
    style I fill:#7c3aed,color:#fff
```

- RAG augments the model during the **inference stage**.
- The generator's parameters usually remain unchanged.
- The model generates responses using both its internal knowledge and retrieved external information.

#### 🧬 Fundamental Difference: Parametric vs. Non-Parametric Knowledge

##### Parametric Knowledge (Fine-Tuning)

- Knowledge and learned patterns are encoded within the model's parameters.
- During training, the model adjusts its weights through backpropagation and gradient descent.
- The model learns statistical patterns, relationships, behaviors, and task-specific capabilities.
- Specific facts cannot be easily located, edited, or removed from model parameters.
- Knowledge may become outdated after training.
- Fine-tuning can introduce new knowledge, but it is not a reliable substitute for an external knowledge database.

##### Non-Parametric Knowledge (RAG)

- Knowledge is stored outside the model.
- The model accesses relevant information dynamically during inference.
- Knowledge can be added, updated, or deleted without retraining the generator.
- Retrieved information can be inspected, verified, and cited.
- The model's response quality depends heavily on the quality of the retrieved information.

| Knowledge Type | **Parametric Knowledge** | **Non-Parametric Knowledge** |
| --- | --- | --- |
| **Storage** | Model weights | External knowledge base |
| **Access** | Forward propagation | Information retrieval |
| **Modification** | Additional training | Database or index updates |
| **Traceability** | Difficult | Relatively easy |
| **Knowledge Freshness** | Depends on training | Depends on external sources |
| **Example** | Learned language patterns | Company policy documents |

```mermaid
flowchart LR
    A["LLM Knowledge"] --> B["Parametric Knowledge"]
    A --> C["Non-Parametric Knowledge"]

    B --> D["Model Weights"]
    B --> E["Learned Patterns"]
    B --> F["Fine-Tuning"]

    C --> G["External Documents"]
    C --> H["Databases and APIs"]
    C --> I["RAG"]

    style B fill:#7c3aed,color:#fff
    style C fill:#16a34a,color:#fff
```

#### ⚡ Key Benefits of RAG

1. **Dynamic Knowledge Integration**
    - RAG can access real-time or evolving information from external databases, APIs, or documents.
    - It reduces the limitations caused by a model's training knowledge cutoff.

2. **Contextual Relevance**
    - Enhances model outputs by adding retrieved evidence or context directly into prompts.
    - Provides information relevant to the user's specific question.

3. **Versatility**
    - Works well across diverse or open-ended tasks where fine-tuning data might be limited or unavailable.
    - A single LLM can access multiple knowledge bases.

4. **Hallucination Mitigation**
    - Reduces the model's reliance on potentially inaccurate internal knowledge.
    - Encourages the model to generate responses based on external evidence.
    - Allows the model to acknowledge insufficient information.

5. **Cost-Effective Knowledge Updates**
    - Updating knowledge generally does not require expensive model retraining.
    - Developers can add, remove, or modify documents independently.

6. **Explainability and Traceability**
    - Responses can include citations, document names, URLs, or page numbers.
    - Users can verify the information against its original sources.

7. **Access to Private and Proprietary Data**
    - Enables LLMs to access internal company documents, technical manuals, and confidential knowledge bases.
    - Document-level access control can restrict retrieval according to user permissions.

8. **Model Independence**
    - The external knowledge base can often be reused across different LLMs.
    - Developers can upgrade the generator without rebuilding the entire knowledge base, provided the retrieval system remains compatible.

#### 🧠 Key Benefits of Fine-Tuning

1. **Deep Domain Specialization**
    - Adapts the model to domain-specific terminology, patterns, and tasks.
    - Improves performance in specialized fields such as finance, healthcare, and software engineering.

2. **Custom Behavior Control**
    - Tailors model tone, format, instruction-following behavior, and response style.
    - Helps produce consistent outputs across similar requests.

3. **Offline Operation**
    - Locally deployed fine-tuned models can operate without external knowledge sources or internet access.
    - Useful in environments with limited connectivity or strict data requirements.

4. **Improved Task-Specific Performance**
    - Can improve performance on well-defined tasks such as:
        - Sentiment Analysis
        - Named Entity Recognition (NER)
        - Text Classification
        - Information Extraction
        - Code Generation
        - Structured Output Generation

5. **Reduced Prompt Complexity**
    - Repeated instructions and demonstrations can be learned during training.
    - Reduces the need for long system prompts and extensive few-shot examples.

6. **Lower Retrieval Overhead**
    - Does not require document retrieval, reranking, or external database queries for tasks that can be completed directly.
    - Can reduce inference latency and input token consumption.

7. **Parameter-Efficient Adaptation**
    - Techniques such as LoRA and QLoRA reduce the computational and memory requirements of fine-tuning.
    - Multiple task-specific adapters can be maintained for a single base model.

8. **Consistent Output Format**
    - Can train models to follow specific output structures such as JSON, XML, or standardized reports.
    - Particularly useful for integrating LLMs into automated software pipelines.
    - Strict schema compliance may still require constrained decoding or output validation.

#### ⚠️ Limitations of RAG

| Limitation | Explanation |
| --- | --- |
| **Retrieval Quality Dependency** | Incorrect or irrelevant documents may lead to incorrect responses. |
| **Additional Latency** | Retrieval, reranking, and context processing introduce extra computation. |
| **Context Window Limitations** | Only a limited amount of retrieved information can be supplied to the LLM. |
| **Infrastructure Complexity** | Requires document processing, indexing, retrieval systems, and monitoring. |
| **Knowledge Base Quality** | Outdated, incomplete, or contradictory documents can reduce response accuracy. |
| **Context Noise** | Too much irrelevant information may distract the model. |
| **Prompt Injection** | Retrieved documents may contain malicious instructions that manipulate model behavior. |
| **Limited Behavior Adaptation** | RAG does not directly improve the model's underlying learned capabilities. |
| **Retrieval Failure** | The required information may exist in the knowledge base but fail to be retrieved. |
| **Multi-Hop Complexity** | Complex questions may require information from multiple documents or retrieval steps. |

#### ⚠️ Limitations of Fine-Tuning

| Limitation | Explanation |
| --- | --- |
| **Training Cost** | Full fine-tuning may require significant GPU resources and training time. |
| **Data Requirements** | Requires sufficient high-quality and representative training examples. |
| **Catastrophic Forgetting** | The model may lose previously learned capabilities while adapting to new tasks. |
| **Overfitting** | The model may memorize training examples instead of generalizing to unseen inputs. |
| **Knowledge Staleness** | Learned information may become outdated over time. |
| **Difficult Knowledge Removal** | Removing specific learned information from model parameters is challenging. |
| **Limited Explainability** | It is difficult to trace generated information back to individual training examples. |
| **Hallucination** | Fine-tuned models can still generate inaccurate or fabricated information. |
| **Data Memorization** | Sensitive training information may be memorized and exposed. |
| **Model Maintenance** | Changes in requirements may require additional training and evaluation. |

#### 🔍 Practical Example: Company Customer Support Chatbot

Suppose a company wants to build an AI chatbot that answers questions about its products, refund policies, and customer support procedures.

##### Initial Company Policy

```text
Customers can request a refund within 30 days of purchase.
```

##### Updated Company Policy

```text
Customers can request a refund within 60 days of purchase.
```

##### User Question

```text
Can I request a refund after 45 days?
```

##### 🧠 Fine-Tuning Approach

- Train the model using thousands of customer support conversations.
- Teach the model how to respond professionally and politely.
- Teach the model to follow standardized customer support procedures.
- Improve intent classification and structured response generation.

**Possible Model Output:**

```text
No. Customers can only request a refund within 30 days of purchase.
```

**Explanation:**

- The model may rely on outdated knowledge learned during training.
- The model does not automatically know that the company has updated its refund policy.
- Additional training or external context may be required to incorporate the updated policy.

##### ⚡ RAG Approach

- Store product documentation, refund policies, and FAQs in an external knowledge base.
- Retrieve relevant information whenever a customer asks a question.
- Update the knowledge base whenever company policies change.
- Generate responses based on the retrieved information.

**Possible Model Output:**

```text
Yes. According to the updated refund policy, customers can request
a refund within 60 days of purchase.
```

**Explanation:**

- The retriever successfully retrieves the updated refund policy.
- The LLM generates its response based on the retrieved information.
- No additional generator training is required.

##### Comparison of Results

| Aspect | Fine-Tuning | RAG |
| --- | --- | --- |
| **Knowledge Used** | Original 30-day refund policy | Updated 60-day refund policy |
| **Possible Response** | No | Yes |
| **Knowledge Freshness** | Outdated | Up-to-date |
| **Additional Training** | May be required | Not required |
| **Source Verification** | Difficult | Can reference the updated policy |

- These are illustrative outputs, assuming the fine-tuned model has not been updated and the RAG system successfully retrieves the latest policy.
- Neither approach guarantees a correct response.

##### Conclusion

- Fine-tuning is more suitable for teaching the chatbot **how to respond**.
- RAG is more suitable for providing the chatbot with **what information to respond with**.

#### 🎯 When Should You Use RAG?

RAG is generally more suitable when:

| Scenario | Reason |
| --- | --- |
| **Frequently Changing Information** | Knowledge can be updated without retraining. |
| **Enterprise Knowledge Bases** | Can retrieve private company documents. |
| **Legal and Regulatory Assistants** | Can retrieve updated regulations and laws. |
| **Research Assistants** | Can retrieve relevant papers and provide citations. |
| **Product Documentation Assistants** | Can access the latest technical specifications. |
| **Customer Support Knowledge Systems** | Can retrieve current policies and FAQs. |
| **Large Document Collections** | Avoids attempting to memorize every document through training. |
| **Fact-Checking Applications** | Provides external evidence for verification. |

**Common Examples:**

- Chatbots that answer questions about internal company policies.
- AI assistants that retrieve information from technical documentation.
- Research assistants that summarize academic papers.
- Legal assistants that retrieve relevant laws and regulations.
- Financial assistants that access current financial reports.
- Customer support assistants that access product information.

#### 🎯 When Should You Use Fine-Tuning?

Fine-tuning is generally more suitable when:

| Scenario | Reason |
| --- | --- |
| **Specialized Text Classification** | Learns task-specific classification patterns. |
| **Domain-Specific Terminology** | Adapts the model to specialized language. |
| **Consistent Output Formatting** | Learns desired response structures. |
| **Custom Writing Style** | Adapts tone, vocabulary, and response patterns. |
| **Information Extraction** | Learns how to identify specific entities and relationships. |
| **Repetitive Tasks** | Reduces the need for repeated prompt instructions. |
| **Specialized Instruction Following** | Improves performance on specific instructions. |
| **Offline Applications** | Locally deployed models can operate independently. |

**Common Examples:**

- Sentiment analysis models.
- Spam detection models.
- Medical entity recognition systems.
- Customer intent classification systems.
- Models that generate standardized reports.
- Coding assistants that follow company-specific coding conventions.
- Models that generate responses in a specific writing style.

#### 🔀 Hybrid Approach: Combining RAG and Fine-Tuning

##### What Is the Hybrid Approach?

- RAG and Fine-Tuning are **complementary rather than competing techniques**.
- A hybrid approach combines the behavioral adaptation of fine-tuning with the dynamic knowledge retrieval capabilities of RAG.
- This approach is particularly useful for complex enterprise LLM applications.
- Fine-tuning improves the model's task-specific capabilities, while RAG supplies relevant external knowledge during inference.

##### Hybrid Architecture

```mermaid
flowchart TD
    subgraph Training["Training Stage"]
        A["Pre-trained LLM"] --> C["Fine-Tuning"]
        B["Task-Specific Training Dataset"] --> C
        C --> D["Fine-Tuned LLM"]
    end

    subgraph Retrieval["Retrieval Stage"]
        E["User Query"] --> G["Retriever"]
        F["External Knowledge Base"] --> G
        G --> H["Relevant Documents"]
    end

    subgraph Generation["Generation Stage"]
        E --> I["Augmented Prompt"]
        H --> I
        I --> J["Fine-Tuned Generator"]
        D --> J
        J --> K["Final Grounded Response"]
    end

    style C fill:#7c3aed,color:#fff
    style D fill:#7c3aed,color:#fff
    style G fill:#16a34a,color:#fff
    style H fill:#16a34a,color:#fff
    style J fill:#2563eb,color:#fff
```

##### How the Hybrid Approach Works

1. Fine-tune a pre-trained model on high-quality task-specific examples.
2. Build an external knowledge base containing relevant documents.
3. Retrieve relevant information based on the user's query.
4. Insert the retrieved context into the fine-tuned model's prompt.
5. Generate a response using both learned task-specific capabilities and external knowledge.

##### Example Applications

| Application | Fine-Tuning Component | RAG Component |
| --- | --- | --- |
| **Medical Assistant** | Medical terminology and structured response generation | Medical literature and clinical guidelines |
| **Legal Assistant** | Legal document analysis and writing style | Current laws, regulations, and court cases |
| **Financial Assistant** | Financial analysis and report formatting | Market data and financial reports |
| **Coding Assistant** | Coding conventions and output patterns | Latest API documentation and internal repositories |
| **Customer Support** | Professional tone and support procedures | Product information and current company policies |
| **Educational Assistant** | Teaching style and instructional behavior | Textbooks and course materials |

##### Benefits of the Hybrid Approach

1. **Improved Domain Specialization**
    - Fine-tuning improves task-specific behavior and capabilities.

2. **Dynamic Knowledge Access**
    - RAG provides relevant and updated information.

3. **Reduced Hallucination**
    - Retrieved evidence can ground model responses.

4. **Consistent Responses**
    - Fine-tuning improves response style and structure.

5. **Flexible Maintenance**
    - Knowledge and model behavior can be updated separately.

6. **Improved Context Utilization**
    - Fine-tuning can teach the model how to use retrieved context effectively.
    - The model can be trained to cite sources and acknowledge insufficient evidence.

##### Limitations of the Hybrid Approach

- Higher overall system complexity.
- Requires both training and retrieval infrastructure.
- More complicated evaluation and debugging.
- Additional development and maintenance costs.
- The fine-tuned model may still ignore or contradict retrieved information unless trained and evaluated appropriately.
- Errors can originate from either the retrieval system or the fine-tuned generator.

#### 📊 Cost and Performance Comparison

| Factor | RAG | Full Fine-Tuning | LoRA / QLoRA |
| --- | --- | --- | --- |
| **Initial Training Cost** | Low or none for generator | High | Low to moderate |
| **GPU Requirements for Adaptation** | Usually low | High | Lower |
| **External Storage** | Required | Not necessarily | Not necessarily |
| **Inference Latency** | Retrieval overhead | Standard inference | Usually close to base model |
| **Input Token Consumption** | Often higher | Potentially lower | Potentially lower |
| **Knowledge Update Cost** | Usually low | Potentially high | Moderate |
| **Behavioral Customization** | Limited | High | High |
| **Knowledge Freshness** | Depends on external sources | Depends on training | Depends on training |
| **Source Citations** | Supported | Not inherent | Not inherent |
| **Infrastructure Requirements** | Retrieval and knowledge storage | Training and model serving | Adapter training and model serving |
| **Maintenance** | Document and index updates | Model retraining and versioning | Adapter retraining and versioning |

- The actual cost depends on:
    - Model size
    - Training dataset size
    - Document collection size
    - Query volume
    - Context length
    - Hardware resources
    - Infrastructure and implementation

- RAG is not always cheaper than fine-tuning.
- For applications with extremely high query volumes, retrieval and additional input tokens may create significant long-term inference costs.
- Fine-tuning may have a higher initial cost but potentially lower per-query costs for certain repetitive tasks.

#### 🧪 Evaluation Metrics

RAG and Fine-Tuning require different evaluation strategies because they improve different aspects of an LLM system.

##### RAG Evaluation Metrics

| Metric | Description |
| --- | --- |
| **Recall@K** | Measures how many relevant documents are retrieved among the top K results. |
| **Precision@K** | Measures the proportion of retrieved documents that are relevant. |
| **MRR (Mean Reciprocal Rank)** | Measures how highly the first relevant result is ranked. |
| **NDCG (Normalized Discounted Cumulative Gain)** | Evaluates ranking quality while considering different relevance levels. |
| **Context Relevance** | Measures whether retrieved information is relevant to the query. |
| **Faithfulness** | Measures whether generated claims are supported by retrieved context. |
| **Answer Relevance** | Measures whether the generated answer addresses the user's question. |
| **Answer Correctness** | Measures whether the generated answer is factually correct. |
| **Citation Accuracy** | Measures whether citations correctly support generated claims. |
| **Retrieval Latency** | Measures the time required to retrieve relevant information. |

##### RAG Evaluation Components

RAG evaluation can be divided into three major components:

1. **Retrieval Evaluation**
    - Did the retriever find the correct documents?
    - Are the retrieved documents relevant to the user query?
    - Were the most relevant documents ranked highly?

2. **Generation Evaluation**
    - Did the LLM correctly use the retrieved information?
    - Is the generated response relevant and accurate?
    - Does the generated response contain unsupported claims?

3. **End-to-End Evaluation**
    - Did the complete RAG system successfully answer the user's question?
    - How long did the system take to generate the response?
    - What was the total cost of generating the response?

```mermaid
flowchart LR
    A["User Query"] --> B["Retriever"]
    B --> C["Retrieved Context"]
    C --> D["Generator"]
    D --> E["Final Response"]

    B -.-> F["Retrieval Evaluation"]
    D -.-> G["Generation Evaluation"]
    E -.-> H["End-to-End Evaluation"]

    style F fill:#16a34a,color:#fff
    style G fill:#7c3aed,color:#fff
    style H fill:#2563eb,color:#fff
```

##### Fine-Tuning Evaluation Metrics

| Metric | Description |
| --- | --- |
| **Training Loss** | Measures prediction error during training. |
| **Validation Loss** | Measures prediction error on unseen validation data. |
| **Perplexity** | Measures how well the model predicts token sequences. |
| **Accuracy** | Measures the proportion of correct predictions. |
| **Precision** | Measures the proportion of predicted positives that are correct. |
| **Recall** | Measures the proportion of actual positives correctly identified. |
| **F1 Score** | Measures the harmonic mean of precision and recall. |
| **BLEU** | Measures modified n-gram precision against reference text, with a brevity penalty. |
| **ROUGE** | Measures textual overlap with reference text, commonly used for summarization. |
| **Instruction Following** | Measures whether the model follows specified instructions. |
| **Format Compliance** | Measures whether generated outputs follow the required structure. |
| **Generalization** | Measures performance on unseen tasks or examples. |

##### Fine-Tuning Evaluation Components

1. **Training Performance**
    - Monitor training loss.
    - Monitor learning rate.
    - Check whether the model is learning from the training dataset.

2. **Validation Performance**
    - Evaluate the model using unseen validation examples.
    - Detect overfitting.
    - Select the best model checkpoint.

3. **Task-Specific Performance**
    - Evaluate the model on the intended downstream task.
    - Select appropriate metrics based on the task.
    - Compare the fine-tuned model with the original pre-trained model.

4. **Generalization and Robustness**
    - Test the model using previously unseen examples.
    - Evaluate its performance on different input distributions.
    - Check whether fine-tuning has degraded previously learned capabilities.

##### Evaluation Comparison

| Evaluation Aspect | RAG | Fine-Tuning |
| --- | --- | --- |
| **Primary Focus** | Retrieval and factual grounding | Learned behavior and task performance |
| **Retrieval Quality** | Important | Not applicable without retrieval |
| **Training Loss** | Usually not applicable to the generator | Important |
| **Validation Loss** | Depends on whether components are trained | Important |
| **Faithfulness** | Important | Important for grounded generation tasks |
| **Task Accuracy** | Important | Important |
| **Knowledge Freshness** | Important | Limited by training |
| **Generalization** | Important | Important |
| **Inference Latency** | Important | Important |
| **Hallucination Rate** | Important | Important |

#### 🛠️ Decision-Making Framework

When developing an LLM application, developers should identify the primary problem before selecting an adaptation technique.

```mermaid
flowchart TD
    A["Start with a Base LLM"] --> B{"Can Prompt Engineering Solve the Problem?"}

    B -->|Yes| C["Use Prompt Engineering"]
    B -->|No| D{"What Is the Primary Performance Gap?"}

    D -->|Missing Knowledge| E["Use RAG"]
    D -->|Poor Task Performance or Behavior| F["Use Fine-Tuning"]
    D -->|Both Knowledge and Behavior| G["Use RAG + Fine-Tuning"]
    D -->|External Actions Required| H["Use Tool Calling or AI Agents"]

    E --> I["Evaluate Performance"]
    F --> I
    G --> I
    H --> I
    C --> I

    style C fill:#64748b,color:#fff
    style E fill:#16a34a,color:#fff
    style F fill:#7c3aed,color:#fff
    style G fill:#2563eb,color:#fff
    style H fill:#ea580c,color:#fff
```

| Question | Recommended Approach |
| --- | --- |
| Can the problem be solved through better instructions? | **Prompt Engineering** |
| Does the model lack specific factual information? | **RAG** |
| Does the model need frequently updated knowledge? | **RAG** |
| Does the model need to provide source citations? | **RAG** |
| Does the model fail to follow specialized instructions consistently? | **Fine-Tuning** |
| Does the model need to learn a specific output style? | **Fine-Tuning** |
| Does the model perform poorly on a specialized task? | **Fine-Tuning** |
| Does the model need both specialized behavior and updated knowledge? | **RAG + Fine-Tuning** |
| Does the model need to execute external actions? | **Tool Calling / AI Agents** |

#### 🚀 Recommended LLM Development Strategy

In practical LLM development, developers should generally start with the simplest approach before introducing more complex techniques.

```mermaid
flowchart TD
    A["Step 1: Prompt Engineering"] --> B["Step 2: RAG"]
    B --> C["Step 3: Fine-Tuning"]
    C --> D["Step 4: Hybrid Approach"]

    A --- E["Improve Instructions"]
    B --- F["Improve Knowledge Access"]
    C --- G["Improve Learned Behavior"]
    D --- H["Combine Knowledge and Behavior"]

    style A fill:#64748b,color:#fff
    style B fill:#16a34a,color:#fff
    style C fill:#7c3aed,color:#fff
    style D fill:#2563eb,color:#fff
```

##### Step 1 — Prompt Engineering

- Establish a baseline using the original pre-trained model.
- Improve model performance through:
    - Zero-Shot Prompting
    - Few-Shot Prompting
    - Role-Based Prompting
    - Contextual Prompting
    - Structured Output Instructions
- Evaluate whether the model can solve the problem without additional infrastructure or training.

##### Step 2 — Retrieval-Augmented Generation (RAG)

- Introduce external knowledge when the model lacks factual information or requires updated data.
- Build an external knowledge base.
- Implement document retrieval and context augmentation.
- Evaluate retrieval quality and response faithfulness.

##### Step 3 — Fine-Tuning

- Improve specialized task performance when prompting alone is insufficient.
- Collect high-quality task-specific training examples.
- Select an appropriate fine-tuning technique:
    - Full Fine-Tuning
    - PEFT
    - LoRA
    - QLoRA
- Evaluate the fine-tuned model against the baseline model.

##### Step 4 — Hybrid Approach

- Combine RAG and Fine-Tuning when both knowledge and behavioral adaptation are required.
- Use fine-tuning to improve specialized capabilities.
- Use RAG to provide accurate and updated external information.
- Evaluate both individual components and the complete system.

**Important Note:**

- This is a general development strategy rather than a mandatory sequence.
- Depending on the application, developers may skip individual steps.
- For example, a sentiment classification system may require fine-tuning without RAG, while a company documentation chatbot may require RAG without fine-tuning.

#### 💡 Key Takeaways

| Technique | Core Purpose | What It Changes |
| --- | --- | --- |
| **Prompt Engineering** | Teach the model what to do through instructions. | Input prompt |
| **RAG** | Provide the model with relevant external knowledge. | Input context |
| **Fine-Tuning** | Teach the model how to perform specialized tasks. | Trainable parameters |
| **RAG + Fine-Tuning** | Combine external knowledge with specialized capabilities. | Parameters and input context |
| **Tool Calling** | Enable the model to interact with external systems. | Available actions |
| **AI Agents** | Enable multi-step task execution and decision-making. | Application workflow |

##### Fundamental Distinction

- **Prompt Engineering** → Improve the instructions.
- **RAG** → Improve the information available to the model.
- **Fine-Tuning** → Improve the model's learned behavior and task-specific capabilities.
- **Hybrid Approach** → Improve both knowledge access and model behavior.
- **Tool Calling** → Extend the model's ability to interact with external systems.
- **AI Agents** → Enable the model to accomplish complex, multi-step tasks.

```mermaid
flowchart TD
    A["LLM Enhancement Techniques"]

    A --> B["Prompt Engineering"]
    A --> C["RAG"]
    A --> D["Fine-Tuning"]
    A --> E["Tool Calling"]
    A --> F["AI Agents"]

    B --> G["Better Instructions"]
    C --> H["Better Knowledge Access"]
    D --> I["Better Learned Capabilities"]
    E --> J["External Actions"]
    F --> K["Multi-Step Workflows"]

    C --> L["Hybrid Approach"]
    D --> L
    L --> M["Knowledge + Specialized Behavior"]

    style B fill:#64748b,color:#fff
    style C fill:#16a34a,color:#fff
    style D fill:#7c3aed,color:#fff
    style E fill:#ea580c,color:#fff
    style F fill:#0891b2,color:#fff
    style L fill:#2563eb,color:#fff
```

##### Final Summary of Comparison between RAG and Fine-tuning

- **RAG** is primarily a knowledge augmentation technique.
- **Fine-Tuning** is primarily a model adaptation technique.
- RAG changes the information provided to the model during inference.
- Fine-tuning changes the model's trainable parameters during training.
- RAG can reduce knowledge-related hallucinations by providing external evidence.
- Fine-tuning can improve task-specific accuracy, consistency, and instruction-following capabilities.
- Neither RAG nor Fine-Tuning guarantees completely accurate responses.
- Combining RAG and Fine-Tuning can create more capable, specialized, and reliable LLM applications.
- The appropriate technique depends on the application's requirements, available data, computational resources, and evaluation results.

## 11. [RAG](./RAG/README.md)

## 12. How can bias in prompt-based learning be mitigated?
### 1. Prompt Calibration
- This involves carefully designing and testing prompts so that the LLM produces balanced, unbiased responses.
- For example, if a model tends to associate certain professions with specific genders, you can test multiple prompt formulations and adjust phrasing to reduce bias.
- **Example**:
    - Uncalibrated: “The nurse said he…” → likely produces bias.
    - Calibrated: “A person working as a nurse said…” → reduces gender association.

### 2. Fine-Tuning
- Fine-tuning retrains a pre-trained model on **diverse and balanced datasets**.
- This process teaches the model to correct its biased patterns learned during pretraining.

### 3. Data Augmentation
- This expands your dataset with **synthetic or mirrored examples** that counteract bias.
- For example:
    - If 70% of your data says “doctor → he,” generate more examples with “doctor → she.”
    - Use paraphrasing or back-translation to diversify data linguistically.

## [13. Fine-Tuning](./FineTuning/readme.md)

## 14. Model Evaluation
### Modern LLM Evaluation Summary
#### 1. “LLM metrics measure output quality across dimensions like correctness and relevance”
### What are LLM Evaluation Metrics?
#### LLM Evaluation Diagram
![LLM Evaluation Metrics](./images/LLM_Evaluation_Metrics.png)
1. **LLM Test Case (Left blue box)**
- **What it represents**
2. **LLM Evaluation Metric (Purple box)**
### Most Important and Common Metrics
#### 1. Answer Relevancy
- **“Does the output actually address the input?”**
- **What it measures**
    - Whether the response:
        - stays **on-topic**
        - answers the **user’s actual question** (not a nearby one)
        - avoids unnecessary tangents
        - 
#### 2. Task Completion
- **“Did the system actually do what it was asked to do?”**
##### What it measures
- This is especially important for **agents** and **multi-step systems**.
##### Examples:
- Booking a meeting
- Producing valid JSON
- Executing a plan
- Completing a workflow
##### Why it’s critical
- A partially correct answer that doesn’t finish the task is still a **failure** in production.
#### 3. Correctness
- **“Is the information actually true?”**
#### 4. Hallucination
- **“Is the model making things up?”**
##### What it measures
- Whether the output includes:
    - fabricated facts
    - unsupported claims
    - invented citations
    - details not present in context
- This is **not the same as incorrectness**:
    - Incorrect = wrong
    - Hallucinated = unjustified
##### Why it’s critical
- Hallucinations are:
    - confident
    - persuasive
#### 5. Tool Correctness

## 16. Adapter Tuning
### 16.1 Background
- As pre-trained models grow larger and larger, fine-tuning all parameters for each downstream task becomes both expensive and time-consuming.
- To address this, the authors proposed **Adapter Tuning** — a technique that inserts adapter layers into pre-trained models. These adapters contain a small number of task-specific parameters (about 3.6% of the full model size).
- During fine-tuning, the **original model parameters remain frozen**, and only the adapter layers are trained for the downstream task. This significantly reduces computational cost.
### 16.2 Technical Principle
- **Adapter Tuning** (from the paper Parameter-Efficient Transfer Learning for NLP) introduces an **adapter structure** into each Transformer layer.
- Specifically, two adapter modules are added to each Transformer layer —
    - one **after the multi-head attention block**,
    - and another **after the feed-forward network**.
- During fine-tuning, the pre-trained model’s original parameters remain **frozen**.
- Only the parameters in the **new adapter modules** and the **Layer Normalization layers** are updated.
- This ensures training efficiency and avoids catastrophic forgetting.
- 
### 16.3 Detailed Explanation
- Each Adapter module mainly consists of **two feed-forward sub-layers**:
    - The **first sub-layer (down-project)** takes the output of the Transformer block as input.
    - It projects the original high-dimensional feature (dimension 𝑑) **down to a smaller dimension** 𝑚(low-dimensional space),



## [17. Hallucinations](./Hallucinations/Readme.md)
## [18. Knowledge Distillation](./KnowledgeDistillation/Readme.md)
## 19. Model Uncertainty
### 1. What Is Uncertainty Quantification?
- Uncertainty Quantification is the process of estimating how uncertain a model’s predictions are — and where that uncertainty comes from.
- When a model predicts something (e.g., “this image is a cat with 95% confidence”), there are always potential sources of error:
    - Imperfect training data,
    - Simplified model assumptions,
    - Randomness in learning or sampling,
    - Real-world variability.
- UQ provides **numerical measures** (like variance, entropy, or confidence intervals) to describe these uncertainties.
### 2. Types of Uncertainty
- There are two main categories:
1. **Aleatoric Uncertainty (Data Uncertainty)**
- Comes from **inherent randomness** or **noise** in the data.
- Example: Two nearly identical X-ray images may lead to different diagnoses due to natural variation or poor image quality.
- Even with infinite data, this uncertainty **cannot be reduced**.
- Mathematically, it’s modeled as variability in the output distribution given the same input:
$$
p(y|x)
$$
2. **Epistemic Uncertainty (Model Uncertainty)**
- Comes from **lack of knowledge** or **limited data**.
- Example: A model trained only on dogs and cats will be uncertain when seeing a zebra.
#### 3. Methods for UQ (Uncertainty Quantification)
1. **Sampling-Based Methods**
- **Defintion**
    - These methods estimate uncertainty by **generating many versions of predictions** — through repeated sampling, simulation, or probabilistic perturbations.
    - Rather than computing uncertainty analytically (which is often impossible), they **build statistical distributions** from many samples.
- Monte Carlo Simulation
    - **Concept:**
        - Run the same model **thousands of times** with randomly varied inputs.
        - Each run produces an output → the set of all outputs forms a **distribution**.
    - **Purpose:**
        - This shows how outputs vary — i.e., how sensitive the model is to small input changes.
    - **Applications:**
        - Risk estimation (finance)
        - Reliability engineering
        - Scientific computing
2. **Latin Hypercube Sampling (LHS)**
- **Defintion:**
    - A smarter, more efficient variant of Monte Carlo simulation.
- **Idea:**
    - Instead of random sampling everywhere, it divides the input range into equal intervals and samples once per interval.
    - 
#### 4. How to Quantify Uncertainty
1. **Confidence Scores / Softmax Probabilities**
- Neural networks output probabilities through softmax.
- Low maximum probability ⇒ high uncertainty.
- But softmax can be **overconfident** — so not always reliable.
2. **Entropy**
- Entropy measures how “spread out” the prediction probabilities are.
    $$
    H(p) = - \sum_i p_i \log(p_i)
    $$
- Low entropy → model is confident (one class dominates).
- High entropy → model is uncertain (probabilities spread evenly).
3. **Monte Carlo Dropout**
- Keep dropout layers active during inference.
- Run the same input multiple times → each forward pass gives a different prediction.
- The **variance across predictions** estimates model uncertainty.
4. **Bayesian Neural Networks (BNNs)**
- Treat model weights as **probability distributions** rather than fixed values.
- Predictive uncertainty comes from integrating over all possible weight configurations:
$$
p(y \mid x, D) = \int p(y \mid x, \theta) \, p(\theta \mid D) \, d\theta
$$
- Computationally expensive but theoretically solid.
5. **Ensemble Methods**
- Train multiple models independently with different initializations.
- Average their outputs and compute variance → higher variance = higher uncertainty.
6. **Temperature Scaling (for Calibration)**
- Adjust the softmax “temperature” parameter 𝑇 to make probabilities better reflect actual likelihoods.
- A form of **uncertainty calibration**.
## [20. Prompt Engineering](./PromptEngineering/Readme.md)

## 21. What are some approaches to reduce the computational cost of LLMs?
### 1. Model Pruning — Remove what the model doesn’t really need
#### What it is
- Model pruning removes **less important parameters** (weights, neurons, or even entire attention heads) after or during training.
#### Why it reduces cost
- Fewer parameters → fewer multiplications
- Smaller model → lower memory footprint
- Faster inference
#### Types of pruning
- **Unstructured pruning**: removes individual weights (hard to accelerate on GPUs)
- **Structured pruning**: removes whole neurons, layers, or attention heads (hardware-friendly)
#### Trade-off
- Too much pruning can hurt accuracy
- Needs careful criteria (magnitude-based, gradient-based, or importance scoring)

### 2. Quantization — Use fewer bits per number
#### What it is
- Quantization reduces numerical precision:
    - FP32 → FP16 / BF16
    - FP16 → INT8 / INT4
#### Why it reduces cost
- Less memory bandwidth
- Faster matrix multiplication
- Lower power consumption
- Fits large models into smaller GPUs or even CPUs
#### Why performance is preserved
- Neural networks are **robust to small numeric noise**, especially at inference time.
### 3. Knowledge Distillation — Teach a small model to behave like a big one
#### What it is
- A large “teacher” model trains a smaller “student” model using soft probability outputs instead of hard labels.
#### Why it reduces cost
- Student model has:
    - fewer layers
    - fewer parameters
    - faster inference
- Still retains much of the teacher’s reasoning behavior
#### Why it works
- Teacher outputs encode **dark knowledge**:
### 4. Sparse Attention — Stop attending to everything
#### Problem with standard Transformers
- Self-attention scales as:
$O(n^2)$
- This becomes extremely expensive for long sequences.
#### Solution: sparse attention
- Instead of attending to all tokens:
    - attend to **local windows**
    - attend to **selected global tokens**
    - attend to **patterns (blocks, hashes, strides)**
#### Examples
- Longformer (local + global attention)
- Reformer (LSH attention)
- BigBird (block sparse attention)
#### Result
- Near-linear complexity
- Enables long-context LLMs efficiently
#### Analogy: “You don’t need to reread the entire book to understand the current chapter.”
### 5. Efficient Architectures — Design cheaper models from the start
#### What it means
- Instead of optimizing a costly Transformer after training, design architectures that are **efficient by construction**.
#### Examples
- **Reformer**: reversible layers → lower memory
- **Longformer**: sparse attention → long context
- **ALBERT**: parameter sharing → fewer weights
- **Mobile-style transformers**: optimized for edge devices
#### Why this matters
- Structural efficiency > post-hoc optimization
- Enables scaling to long sequences and low-resource devices

### Big-Picture Summary
| Technique               | Saves Memory | Saves Compute | Used in Training | Used in Inference |
| ----------------------- | ------------ | ------------- | ---------------- | ----------------- |
| Pruning                 | ✅            | ✅             | Sometimes        | Yes               |
| Quantization            | ✅✅           | ✅✅            | Mixed precision  | Yes               |
| Distillation            | ✅✅           | ✅✅            | Yes              | Yes               |
| Sparse Attention        | ❌            | ✅✅            | Yes              | Yes               |
| Efficient Architectures | ✅            | ✅             | Yes              | Yes               |

## 21Extra. What is the purpose of quantization in training large language models?
### Quantization is mainly about resource efficiency, but there are two common contexts:
#### **A)During training (less common, but important)**
- Training is expensive because you store:
    - weights
    - gradients
    - optimizer states (Adam keeps extra moment tensors)
    - activations for backprop
- So people use **mixed precision training**(FP16/BF16) to:
    - reduce memory (fit bigger batches / longer context)
    - speed up matrix multiplications on modern GPUs (Tensor Cores)
    - lower cost
- This is “quantization-like” (lower precision), even though it’s often not integer quantization.
#### **B) After training, for deployment/inference (most common)**
- After the model is trained, quantization is widely used to:
    - **shrink the model** so it fits in GPU/CPU RAM
    - **increase throughput** (more tokens/sec)
    - **reduce latency** (faster responses)
    - **reduce energy/cost**
- That’s exactly what the screenshot’s answer is describing: “use fewer bits (e.g., 8-bit instead of 32-bit), reduce memory + compute while maintaining performance.”

## 22. Quantitative metrics and Qualitative evaluation
### Quantitative Metrics
- Quantitative metrics are **numerical**, **measurable indicators** used to evaluate model outputs objectively.
- They help you determine how well a prompt performs based on consistent, repeatable criteria.
- These metrics allow for **statistical comparison** — essential when running automated or large-scale A/B tests.
#### **Common Quantitative Metrics**:
- **Similarity / Accuracy**
    - **Cosine Similarity** (using embeddings)
            - **Meaning**: Measures how semantically similar the output is to a reference answer. 1.0 = identical meaning.
            - **Example Use**: Comparing two summaries or answers.
    - **BLEU / ROUGE / METEOR**
            - **Meaning**: Text-overlap metrics from NLP — check how much of the output matches reference text.
            - **Example Use**: Summarization, translation tasks.
- **Classification / Decision**
    - **Accuracy**
        - **Meaning**: Ratio of correct outputs to total outputs.
        - **Example Use**: Sentiment classification or label prediction.
    - **Precision / Recall / F1**
        - **Meaning**: Measure correctness and completeness for classification tasks.
        - **Example Use**: Evaluating extracted entities, or yes/no answers.
- **Language Quality**-**Perplexity**
    - **Meaning**: Measures how confidently a model predicts the next token. Lower = better fluency.
    - **Example Use**: Evaluating LLM text generation consistency.
#### Qualitative Evaluation
- Qualitative evaluation is **human-centered** — it focuses on how good, natural, or useful the AI’s responses feel to a human reader.
- It deals with **meaning**, **tone**, **coherence**, and contextual accuracy — aspects that numbers alone can’t fully capture.

## 23. React Agent
### Definition
- A **ReAct agent** is an AI agent that uses the **Reasoning + Acting (ReAct)** framework.
- It combines two major AI mechanisms:
    - **Chain of Thought (CoT) reasoning** — the model’s internal “thinking process”.
    - **External tool use** — the model’s ability to act (e.g., retrieve data, call APIs, use calculators, search the web).
- Together, these make the model not just a “text generator” but a **decision-making agent** capable of interacting with the world.

### Core Idea
- The ReAct framework enables an LLM to:
    - **Reason** (analyze, infer, plan)
    - **Act** (take steps using external tools)
    - **Observe** (reflect on the results and adjust behavior)
### Origin
- ReAct was first introduced in the 2023 paper:
    - **“ReAct: Synergizing Reasoning and Acting in Language Models”** by Yao et al.
- It’s not just a programming trick — it’s a **conceptual framework in machine learning (ML)** designed to:
    - Integrate **reasoning (thinking)** and **acting (tool use)** inside a single loop.
    - Enable LLMs to **coordinate multiple steps** dynamically during interaction.
### Conceptual Framework
- 
### Workflow of React Agent
![React Agent Workflow](images/react_agent_loop.png)
#### 1. Query
- **Definition**: The user’s input or question, such as:
    - “What’s the latest stock price of Apple?”
- This query is sent to the **Agent**, which will plan how to solve it.
- The Agent doesn’t answer directly; instead, it **thinks** about what to do next.
#### 2. Thought (Reasoning Phase)
- The Agent uses the LLM’s **Chain-of-Thought (CoT)** ability to reason about the problem.
- Example reasoning:
    - “To answer this, I should fetch current stock data using a finance API.”
- This reasoning is an **internal process** — it’s not shown to the user but is crucial for determining which **tool** or action to use next.
#### 3. Tool (Action Phase)
- The Agent executes an **action** based on its reasoning.
- Common examples of tools:
    - API calls (e.g., weather, finance)
    - Database queries
    - Web searches
    - Calculators or Python code execution
#### 4. Output (Observation Phase)
- The tool returns a **result**, which the Agent observes.
- Example output:
    - “AAPL: $187.34 at 2:30 PM.”
- Now the Agent must evaluate:
    - **Is this output sufficient and correct?**
    -  **Or does it need further action or clarification?**
#### 5. Answer (Final Response Phase)
- If the output passes the Agent’s internal check (the “Ok” path), it becomes the final answer shown to the user:
    - ✅ “Apple’s stock price is $187.34 as of 2:30 PM.”
- If not, the Agent loops back to the reasoning step for another round of **thought → tool → output**.

#### The Loops Explained
- **“Not ok” Loop — The ReAct Feedback Loop**
    - If the Agent detects that the **output is incomplete**, **uncertain**, or **inconsistent**, it loops back to “Thought”.
    - This is the **core ReAct loop** — the Agent:
        1. **Reflects** on the last output.
        2. **Generates new reasoning** about what might have gone wrong.
        3. **Chooses another tool** or tries a different query/action.
    - **Example**:
        - Output: “Error: Data not found.”
        - Agent’s next reasoning: “Maybe I used the wrong API endpoint — I’ll retry using AlphaVantage API.”
    - This enables **iterative problem-solving** and **self-correction**.
- **“Ok” Path — Completion Condition**
    - Once the Agent validates that the **output satisfies the goal**, it proceeds to “Answer.”
### How does React Agent Work
#### Why the ReAct Framework Works (Human Analogy)
- The text draws an analogy to **how humans naturally think** when performing complex tasks.
- 
#### LLMs Dynamically Adjust, Instead of Following Rules
- Traditional AI systems rely on:
    - static rules,
    - predetermined workflows, or
    - rigid decision trees.
- ReAct agents do something more powerful:
    - **They rely on LLM reasoning capabilities**
- Instead of following fixed steps, the agent can:
    - interpret new information
    - reevaluate the situation
    - choose different actions
    - adjust its plan dynamically
- This is why ReAct agents are extremely flexible and can handle unexpected situations.
### React Prompting
#### 1. What Is ReAct Prompting?
- ReAct prompting is a specific prompting technique designed to guide an LLM to follow the **ReAct paradigm**, which consists of three interleaving steps:
    - **Thought** (reasoning)
    - **Action** (tool use)
    - **Observation** (reading results)
- A ReAct agent must alternate between these phases. To enforce this behavior, we use **ReAct prompts**, which teach the LLM:
    - How to express thoughts
    - When to call tools
    - How to read tool outputs
    - When to stop the loop and output the final answer
- Even though you can build a ReAct agent without explicit ReAct prompts (LangGraph can enforce tool execution), **most ReAct agents still use explicit prompting** because:
    - It increases clarity
    - It reduces hallucinations
    - 
#### 2. Purpose of ReAct Prompting
- The LLM learns what actions are available
- The LLM learns when it should reason internally
- The LLM learns **how** to structure Thoughts, Actions, and Observations
- The LLM understands the loop continues until it finds the final answer
- This is how an LLM becomes a **tool-using agent**, rather than just a chatbot.
#### 3. How ReAct Prompting Works
- ReAct prompting can be implemented in two ways:
- **Explicit instructions**
    - A system message tells the model:
        - “Reason step-by-step”
        - “Use the tools listed below”
        - “After each tool call, report an Observation”
- **Few-shot examples**
        - You show the model sample Thought → Action → Observation sequences.
#### 4. What Should a ReAct Prompt Contain?
- The text lists five core elements every ReAct prompt must include.
- Let’s break them down:
1. **Guide Chain-of-Thought Reasoning**
- “Prompt the model to reason its way through tasks by thinking step by step…”
- This tells the model to:
    - express internal reasoning as **Thought**:
    - break complex tasks into smaller pieces
    - think before acting
    - evaluate tool results
- This is the “Reason” part of **ReAct (Reason + Act)**.
2. **Define Actions (Tool Use)**
- “Establish the specific actions available to the model.”
- The prompt must explicitly tell the LLM:
    - which tools are available
    - what each tool is used for
    - how to call them
    - what format to follow
- For example:
```makefile
Action: Wikipedia
Action Input: "Albert Einstein"

```
- This is the “Act” part of ReAct.
- Without this, the model won't know how to use tools correctly.
3. **Instruct the Model to Make Observations**
- “Prompt the model to reassess its context after each action.”
- After each tool execution, the agent must read the returned output and write:
    ```javascript
    Observation: <tool response>

    ```
- This step is crucial:
    - It updates the agent’s knowledge
    - It triggers the next Thought step
    - It prevents the agent from hallucinating the tool output
- This is the “Observe” part of ReAct.
4. **Looping Behavior**
- “Instruct the model to repeat the previous steps if necessary.”
- A good ReAct prompt must specify:
    - loops may repeat several times
    - the agent should stop only when:
        - maximum loops reached, OR
        - the agent knows the final answer
- This prevents premature answers and ensures correct multi-step reasoning.

5. **Output the Final Answer**

### Benefits of ReAct Agents
#### Why ReAct Matters
- **Before ReAct**
    - LLMs worked mostly as text generators, limited to:
        - answering questions
        - writing content
        - doing simple reasoning
    - But they **could not take action**, fetch data, or use tools.
- **After ReAct**
    - LLMs became capable of:
        - retrieving real-time data (weather, stock prices, etc.)
        - calling APIs
        - searching documents or the internet
        - running tools or calculators
        - interacting with multi-step workflows
#### ReAct’s Influence on Modern Research
- Reflexion = LLMs learn from their mistakes through self-reflection.

## 24. Vector Store Use Case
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

## 25Pre. FLOP
### What “FLOP” Means
- FLOP stands for Floating-Point Operation — a single arithmetic computation (like addition or multiplication).
- When we talk about “FLOPs” in deep learning, we usually mean the **total number of floating-point operations needed** to run a model (per token, per batch, or per forward pass).
- For example:
    - A dense Transformer layer might require ~10⁹ FLOPs per token.
    - A Mixture of Experts layer (with sparse activation) might require only ~2×10⁸ FLOPs, even if its total parameters are much larger.
- So **FLOPs** ≈ **computational cost**.

### What “Quality-per-FLOP” Means
- **Quality-per-FLOP measures** how much performance or output quality you get for each unit of computation.
- Quality-per-FLOP=Number of FLOPs/Model Quality Metric​
- **Example Quality Metrics**
| **Domain**          | **Quality Metric**                     |
| ------------------- | -------------------------------------- |
| Language modeling   | ↓ **Perplexity** (lower = better)      |
| Classification      | ↑ **Accuracy** / **F1 score**          |
| Machine translation | ↑ **BLEU score**                       |
| Reasoning           | ↑ **Success rate**, **Win rate**, etc. |

### 

## 25. Mixture of Experts (MoE)

### 25.1 What is Mixture of Experts (MoE)?

- **Mixture of Experts (MoE)** is a neural network architecture
  that divides part of a large neural network into multiple
  specialized sub-networks called **experts**.
- A **gating network (router)** dynamically determines which
  experts should process each input token.
- Instead of activating all experts for every token, modern
  sparse MoE architectures activate only a small subset of
  experts.
- This mechanism is known as **Sparse Activation** or
  **Conditional Computation**.

The primary goal of MoE is to increase model capacity without
proportionally increasing computational cost.

### 25.2 Core Idea of MoE

Traditional dense neural networks use the same network
parameters to process every input.

In contrast, MoE introduces multiple expert networks and
dynamically selects a subset of them for each input token.

For example, suppose an MoE layer contains 8 experts:

- Token A activates Expert 1 and Expert 3.
- Token B activates Expert 2 and Expert 5.
- Token C activates Expert 4 and Expert 8.

Each token activates only 2 out of 8 experts.

This allows the model to:

- Increase the total number of parameters.
- Reduce computation relative to a similarly sized dense model.
- Learn different representations through different experts.
- Improve computational efficiency.
- Scale to hundreds of billions or trillions of parameters.

### 25.3 MoE in Modern Transformer Architecture

MoE does not replace the Transformer architecture.

Instead, it modifies the internal structure of selected
Transformer blocks by replacing the traditional dense
Feed-Forward Network (FFN) with a Mixture of Experts layer.

![MoE Transformer Architecture](./images/MOETransformer.svg)

#### Dense Transformer

A typical modern dense Transformer block contains:

```text
Input
  ↓
Normalization
  ↓
Self-Attention
  ↓
Residual Connection
  ↓
Normalization
  ↓
Dense Feed-Forward Network (FFN)
  ↓
Residual Connection
  ↓
Output
```

Every token passes through the same FFN within a given layer.

#### MoE Transformer

An MoE Transformer replaces selected dense FFNs with
multiple expert FFNs and a router.

```text
Input
  ↓
Normalization
  ↓
Self-Attention
  ↓
Residual Connection
  ↓
Normalization
  ↓
MoE Layer (Router + Experts)
  ↓
Residual Connection
  ↓
Output
```

The attention mechanism remains responsible for capturing
contextual relationships between tokens.

The MoE layer is responsible for dynamically selecting
expert networks to process each token.

Some architectures combine dense Transformer layers with
MoE Transformer layers rather than replacing every FFN.

### 25.4 Key Components of MoE

#### 1. Experts

- An expert is an individual neural network, typically a
  Feed-Forward Network (FFN) inside a Transformer block.
- Each expert has its own trainable parameters.
- Different experts may learn different input patterns
  or feature representations during training.
- Experts are generally not explicitly assigned to domains
  such as mathematics, programming, or natural language.

For example, an MoE layer may contain:

```text
Expert 1 → FFN 1
Expert 2 → FFN 2
Expert 3 → FFN 3
Expert 4 → FFN 4
...
Expert N → FFN N
```

#### 2. Gating Network (Router)

- The router is a trainable component that determines which
  experts should process a given token.
- It calculates a routing score for each expert based on
  the token's hidden representation.
- These scores determine which experts are activated.
- Different tokens can be routed to different experts.

#### 3. Top-K Routing

Top-K routing selects the K highest-scoring experts for
each token.

For example:

| Expert | Routing Probability | Selected |
| ------ | ------------------- | -------- |
| Expert 1 | 0.40 | Yes |
| Expert 2 | 0.10 | No |
| Expert 3 | 0.30 | Yes |
| Expert 4 | 0.05 | No |
| Expert 5 | 0.05 | No |
| Expert 6 | 0.04 | No |
| Expert 7 | 0.03 | No |
| Expert 8 | 0.03 | No |

If K = 2, only Expert 1 and Expert 3 are activated.

The remaining experts do not perform computation for
this token.

#### 4. Output Aggregation

The outputs of the selected experts are combined using
their corresponding routing weights.

The aggregated result becomes the output of the MoE layer.

#### 5. Load Balancing

Load balancing prevents the router from sending too many
tokens to a small number of experts.

Without effective load balancing:

- Some experts may become overloaded.
- Other experts may remain underutilized.
- Training efficiency may decrease.
- Distributed computation may become inefficient.

Modern MoE architectures use auxiliary losses, routing
constraints, expert bias adjustments, or other techniques
to encourage balanced expert utilization.

#### 6. Shared Experts (Optional)

Some modern MoE architectures introduce shared experts
in addition to routed experts.

- **Shared Experts:** Process every token and capture
  commonly useful representations.
- **Routed Experts:** Process only the tokens assigned
  to them by the router.

This approach allows the model to combine shared knowledge
with specialized representations.

DeepSeek-V2 and DeepSeek-V3 are examples of architectures
that use shared and routed experts.

### 25.5 How MoE Works

#### Step 1: Input Token Representation

Each input token is represented as a hidden-state vector
after contextual processing by the attention mechanism.

Let:

$$
x \in \mathbb{R}^{d}
$$

where:

- $x$ = input token representation.
- $d$ = hidden dimension.

#### Step 2: Calculate Routing Scores

The router calculates a score for each expert.

$$
z = W_g x
$$

where:

- $W_g$ = trainable router weight matrix.
- $x$ = input token representation.
- $z$ = routing logits.

#### Step 3: Calculate Routing Probabilities

A common routing approach applies the softmax function:

$$
w = \text{softmax}(W_g x)
$$

where:

- $w$ = expert routing probability vector.
- $w_i$ = routing probability of expert $i$.

Some modern architectures use sigmoid-based routing or
other routing mechanisms instead of softmax.

#### Step 4: Select Top-K Experts

The router selects the K experts with the highest
routing scores.

$$
S = \text{TopK}(w, K)
$$

where:

- $S$ = set of selected experts.
- $K$ = number of experts activated per token.

For example:

```text
Total Experts: 8
Top-K: 2

Selected Experts:
Expert 1
Expert 3
```

#### Step 5: Normalize Selected Expert Weights

In architectures that renormalize the selected routing
weights:

$$
\hat{w}_i =
\frac{w_i}{\sum_{j \in S} w_j}
$$

For example:

```text
Expert 1: 0.40
Expert 3: 0.30
```

After normalization:

$$
\hat{w}_1 = \frac{0.40}{0.40 + 0.30}
\approx 0.5714
$$

$$
\hat{w}_3 = \frac{0.30}{0.40 + 0.30}
\approx 0.4286
$$

The normalized weights sum to 1.

The exact normalization strategy depends on the
MoE architecture.

#### Step 6: Execute Selected Experts

Only the selected experts process the input token.

$$
E_1(x), E_3(x)
$$

where:

- $E_i(x)$ = output of expert $i$.
- Each expert is an independently parameterized network.

#### Step 7: Aggregate Expert Outputs

The final output is the weighted combination of the
selected expert outputs.

$$
y = \sum_{i \in S} \hat{w}_i E_i(x)
$$

For the previous example:

$$
y = 0.5714 E_1(x) + 0.4286 E_3(x)
$$

This mechanism enables sparse computation because only
a subset of experts is executed for each token.

### 25.6 Dense Transformer vs. MoE Transformer

| Feature | Dense Transformer | MoE Transformer |
| ------- | ----------------- | --------------- |
| Core Architecture | Transformer | Transformer |
| Attention | Self-Attention | Self-Attention |
| FFN Structure | Single dense FFN per layer | Multiple expert FFNs in MoE layers |
| Routing Network | No | Yes |
| Expert Selection | No | Yes |
| Parameter Activation | Dense | Partially sparse |
| Computation | Uses the same FFN for every token | Uses selected expert FFNs |
| Scalability | Compute increases with model size | Capacity can grow faster than active compute |
| Memory Requirements | Depends on model size | Can be high due to total expert parameters |
| Distributed Training | Relatively straightforward | More complex |
| Examples | GPT-3, Llama 3 | Mixtral, DeepSeek-V3, Llama 4 |

### 25.7 Why MoE Improves LLM Efficiency

#### 1. Sparse Activation (Conditional Computation)

In a dense Transformer, every token is processed by the
same dense FFN in each layer.

In an MoE Transformer, only selected expert FFNs process
each token.

For example:

```text
Total Experts: 64
Active Experts per Token: 2
```

Only 2 out of 64 routed experts are activated for a token.

$$
\text{Expert Activation Ratio}
= \frac{2}{64} \times 100\%
= 3.125\%
$$

This percentage refers only to routed experts, not the
entire model.

Other components, such as attention, normalization,
shared experts, and output layers, still perform
computation.

#### 2. Total Parameters vs. Active Parameters

MoE introduces an important distinction between total
parameters and active parameters.

- **Total Parameters:** All parameters stored in the model,
  including all experts.
- **Active Parameters:** Parameters involved in processing
  a particular token.

For example, consider DeepSeek-V3:

| Parameter Type | Size |
| -------------- | ---- |
| Total Parameters | 671B |
| Active Parameters per Token | 37B |

$$
\text{Active Parameter Ratio}
= \frac{37}{671} \times 100\%
\approx 5.51\%
$$

DeepSeek-V3 therefore activates approximately 5.5% of
its total parameters per token.

However, this does not mean that the model only requires
memory for 37B parameters.

The complete model's weights generally need to be stored
or made accessible across the deployment infrastructure.

#### 3. Increase Capacity Without Proportional Compute Growth

Suppose each expert contains P parameters, and the
MoE layer contains N experts.

The total expert parameters are approximately:

$$
P_{\text{total}} = N \times P
$$

If only K experts are activated per token:

$$
P_{\text{active}} = K \times P
$$

For example:

| Total Experts | Active Experts | Total Expert Parameters | Active Expert Parameters |
| ------------- | -------------- | ----------------------- | ------------------------ |
| 8 | 2 | 8B | 2B |
| 16 | 2 | 16B | 2B |
| 32 | 2 | 32B | 2B |
| 64 | 2 | 64B | 2B |
| 128 | 2 | 128B | 2B |

Assuming each expert contains 1B parameters and the
number of active experts remains fixed.

The total model capacity increases while the active
expert parameters remain approximately constant.

However, routing, memory, and communication overhead
may still increase.

#### 4. Learned Expert Specialization

Different experts may learn to process different
types of input patterns.

For example, experts may become more responsive to:

- Mathematical expressions.
- Programming syntax.
- Multilingual text.
- Natural language patterns.
- Specific semantic or syntactic structures.

This specialization emerges during training rather than
being manually assigned.

Effective specialization can improve model quality
relative to the amount of computation performed.

#### 5. Expert Parallelism

Different experts can be distributed across multiple
GPUs or other accelerators.

For example:

```text
GPU 1 → Experts 1–4
GPU 2 → Experts 5–8
GPU 3 → Experts 9–12
GPU 4 → Experts 13–16
```

The router determines which experts should process
each token, and the system dispatches tokens to the
appropriate devices.

This technique is known as **Expert Parallelism (EP)**.

It allows large MoE models to scale across distributed
computing infrastructure.

However, transferring tokens between devices introduces
additional communication overhead.

### 25.8 Real-World Examples of MoE LLMs

| Model | Release Year | Total Parameters | Active Parameters per Token | Architecture |
| ----- | ------------ | ---------------- | --------------------------- | ------------ |
| Switch Transformer | 2021 | Up to 1.6T | Variant-dependent | Top-1 MoE |
| GLaM | 2021 | 1.2T | 97B | Top-2 MoE |
| Mixtral 8x7B | 2023 | 46.7B | 12.9B | Top-2 MoE |
| Mixtral 8x22B | 2024 | 141B | 39B | Top-2 MoE |
| DeepSeek-V2 | 2024 | 236B | 21B | Shared + Routed Experts |
| DeepSeek-V3 | 2024 | 671B | 37B | Shared + Routed Experts |
| DeepSeek-R1 | 2025 | 671B | 37B | MoE Reasoning Model |
| Llama 4 Scout | 2025 | 109B | 17B | MoE Transformer |
| Llama 4 Maverick | 2025 | 400B | 17B | MoE Transformer |
| Qwen3-235B-A22B | 2025 | 235B | 22B | MoE Transformer |

Note:

- The table contains representative publicly documented
  MoE models rather than an exhaustive list.
- Active parameter counts are approximate and may be
  calculated differently across architectures.
- DeepSeek-R1 refers to the full-size model, not its
  smaller distilled variants.
- The detailed architecture of proprietary models such
  as GPT-4 has not been officially disclosed.

### 25.9 Advantages of MoE

| Advantage | Explanation |
| --------- | ----------- |
| Computational Efficiency | Only selected experts are executed for each token. |
| Scalable Capacity | Total parameters can increase without proportional growth in active computation. |
| Learned Specialization | Different experts can learn different input representations. |
| Quality per FLOP | Can improve model quality relative to computational cost. |
| Expert Parallelism | Experts can be distributed across multiple devices. |
| Flexible Architecture | Can be combined with attention, SSMs, and hybrid architectures. |

### 25.10 Challenges and Limitations of MoE

#### 1. High Memory Requirements

Although only a subset of experts is activated per token,
the complete model still contains all expert parameters.

Therefore, large MoE models may require substantial
memory and distributed infrastructure.

#### 2. Load Imbalance

The router may assign too many tokens to certain experts
while leaving other experts underutilized.

This can reduce training efficiency and create
computational bottlenecks.

#### 3. Communication Overhead

When experts are distributed across multiple GPUs,
tokens must be transferred between devices.

This introduces additional communication costs,
particularly during large-scale distributed training.

#### 4. Training Complexity

MoE models introduce additional challenges involving:

- Router optimization.
- Expert load balancing.
- Distributed training.
- Expert utilization.
- Training stability.

#### 5. Deployment Complexity

MoE models may require more sophisticated infrastructure
than dense models because of their large total parameter
counts and dynamic expert routing.

#### 6. Inference Latency

Lower active computation does not always guarantee
lower inference latency.

Actual inference performance depends on:

- Hardware architecture.
- Memory bandwidth.
- Batch size.
- Expert distribution.
- Routing efficiency.
- Communication overhead.

### 25.11 MoE and Other Modern LLM Technologies

MoE is not a replacement for Transformer, Attention,
or State Space Models.

These technologies address different aspects of
language model architecture.

| Technology | Primary Purpose |
| ---------- | --------------- |
| Transformer | Overall neural network architecture |
| Self-Attention | Capture contextual relationships between tokens |
| MoE | Increase capacity through sparse expert computation |
| SSM | Process sequences through internal state updates |
| Mamba | Selective and efficient state-space modeling |
| Hybrid Architecture | Combine attention and alternative sequence mechanisms |
| FlashAttention | Improve attention computation efficiency |
| KV Cache | Avoid repeated key and value computations during generation |
| Quantization | Reduce numerical precision and memory requirements |
| Knowledge Distillation | Transfer knowledge from a teacher model to a student model |

For example, a modern LLM can combine:

```text
Transformer
    + Grouped-Query Attention (GQA)
    + Rotary Position Embedding (RoPE)
    + Mixture of Experts (MoE)
    + RMSNorm
    + FlashAttention
    + KV Cache
    + Quantization
```

These technologies are complementary rather than
mutually exclusive.

### 25.12 Summary

Mixture of Experts (MoE) is an important architectural
technique used in modern Large Language Models.

Its core idea is to separate model capacity from
active computational cost through conditional computation.

- Dense models use the same network parameters for
  every token within a layer.
- MoE models dynamically select a subset of experts
  for each token.
- The router determines which experts are activated.
- Selected expert outputs are combined to produce
  the final output.
- MoE increases model capacity without proportionally
  increasing active computation.
- MoE introduces additional memory, routing, communication,
  and deployment challenges.

In modern Transformer-based LLMs, MoE typically replaces
selected dense Feed-Forward Networks (FFNs) with multiple
expert networks.

The Transformer remains the underlying architecture,
while MoE provides a more scalable approach to
parameter utilization and computation.

## 26. Different AI Frameworks
### The Crossroads of AI Application Development:
- Developers and teams often need to **balance and make trade-offs** across three key dimensions.
#### 1. Deep Customization Capability
- “How much control do you have over AI behavior and business logic?”
- What this dimension means
    - Deep customization capability measures **how freely you can design complex, domain-specific AI logic**, instead of relying on predefined templates.
- This includes:
    - Custom reasoning steps
    - Multi-agent coordination
    - Complex decision trees
    - Fine-grained prompt control
    - Custom memory schemas
    - Tool orchestration logic
    - Domain rules & constraints
##### Why it matters
- Real-world AI applications are **not generic chatbots**.
- Examples:
    - A legal AI assistant must follow jurisdiction rules
    - A medical AI must respect clinical logic
    - A finance AI must enforce risk constraints
    - A job-matching AI must compute weighted scores
- These cannot be solved with “one prompt + one model”.
##### What high capability looks like
- You can **control every step**
- You can **insert custom logic anywhere**
- You can **debug and test each component**
- You can evolve the system over time
#### 3. Integration & Automation
- “How easily can AI become part of existing systems and workflows?”
##### What this dimension means
- This measures how well AI can:
    - Connect to databases
    - Trigger workflows
    - Call APIs
    - React to events
    - Automate repetitive tasks
    - 
### LangChain: The King of Deep Customization
#### 1. “Modular Thinking” — Why LangChain Is Powerful
![LangChain Workflow](images/langchain_agent_workflow.png)
- LangChain treats an AI application not as one giant prompt, but as a system composed of modules.
- Traditional approach ❌
```text
User input → Prompt → LLM → Output
```
- Hard to:
    - Debug
    - Reuse
    - Scale
    - 
#### 2. “Independent, Reusable Components” — What Are These Components?
##### The diagram shows:
1. **Models**
- GPT-4o, Claude, Gemini, LLaMA, DeepSeek, etc.
- LangChain **does not** **lock you into one model**
- You can swap models with minimal code changes
2. **Memory (Conversation & State)**
- Memory is **not just chat history**.
- It can store:
    - Conversation messages
    - User preferences
    - Intermediate reasoning
    - Tool outputs
    - Long-term summaries
- Types of memory:
    - Buffer memory (full history)
    - Summary memory (compressed)
    - Vector memory (semantic recall)
3. **Tools (External Abilities)**
- Tools turn an LLM from a “talker” into a doer.
- Examples:
    - Web search
    - Database queries
    - File reading
    - Code execution
    - APIs (weather, finance, email, Slack)
4. **Agent (The Brain That Orchestrates Everything)**
- The **Agent** is not a model — it is a **decision-making loop**.
- An Agent:
    1. Reads the current state
    2. Decides whether to:
        - Answer directly
        - Call a tool
        - Ask another agent
    3. Updates memory
    4. Repeats until task is done

### Dify: Zero-Code, Ultra-Fast Deployment
#### Core Capability
- Build AI applications in a **drag-and-drop** manner.
- Through an intuitive **visual interface**, no coding is required, which **greatly lowers the barrier** to AI development.
#### Rapid Prototyping
- Shorten the cycle from **idea to prototype** from weeks to just a few hours.
#### Democratized Development
- Enable **business users** (not just engineers) to directly participate in designing and building AI products.
#### Core Trade-off: Convenience vs. Flexibility
- **Convenience**
    - Achieve ultra-fast development through visual interfaces and prebuilt templates, significantly lowering technical barriers.
- **Flexibility**
    - When requirements exceed predefined capabilities, **deep customization becomes limited**, and migration costs may arise.
### Dify Detailed Explanation
#### 1. “Zero-Code, Ultra-Fast Deployment” — Why Dify Exists
- Dify is designed for **speed-first AI development**.
- Instead of writing backend code, prompt logic, memory handling, and APIs manually, Dify provides:
    - A **visual workflow editor**
    - Built-in prompt blocks
    - Built-in RAG pipelines
    - Built-in memory & conversation management
    - Built-in deployment (API + UI)
#### 2. Drag-and-Drop AI Application Building
- In practice, this can include:
    - User input node
    - Prompt template node
    - Knowledge base (RAG) node
    - LLM node
    - Output formatting node
## 26Extra. Idea to Prototype
- **Idea to prototype** is the process of turning a rough idea into a working, testable version of a product as quickly as possible—without trying to make it perfect.

