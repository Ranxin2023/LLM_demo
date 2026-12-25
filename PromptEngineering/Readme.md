# Prompt Engineering
## Table of Contennts
- [What is Prompt Engineering](#what-is-prompt-engineering)
    - [Definition](#definition)
    - [How Does Prompt Engineering Work](#how-does-prompt-engineering-work)
    - [Example in What is Prompt Engineering](#example-in-what-is-prompt-engineering)
- [Core Idea](#core-idea)
    - [Generative AI and its Dependence on Prompts](#generative-ai-and-its-dependence-on-prompts)
- [Why is Prompt Engineering Important](#why-is-prompt-engineering-important)
- [Prompt Core Elements](#prompt-elements)
    - [Instructions](#1-instructions)
    - [Context](#2-context)
    - [Input Data](#3-input-data)
    - [Output Instructions](#4-output-instructions)
    - [How these Elements Work Together](#how-these-elements-work-together)
- [Model By Model Prompt Engineering](#model-by-model-prompt-engineering)
    - [GPT Models(OpenAI)](#1-gpt-models-openai)
    - [Claude Models(Anthropic)](#2-claude-models-anthropic)
        - [Claude 3 Series](#21-claude-3--claude-35--claude-37)
        - [Claude 4 Series](#22-claude-4--claude-45--claude-46)
    - [Gemini(Google)](#3-gemini-google)
        - [Prompt Style of Gemini](#prompt-style-of-gemini)
        - [Recommended Strucuture of Gemini](#recommended-structure-of-gemini)
- [What Skills Does a Prompt Engineer Need](#what-skills-does-a-prompt-engineer-need)
    - [Familiar with LLMs](#familiarity-with-large-language-models-llms)
    - [Strong Communication Skills](#strong-communication-skills)
    - [Advanced Prompting Techniques](#advanced-prompting-techniques)
        - [Zero Shot Prompting](#zero-shot-prompting)
        - [Few Shot Prompting](#few-shot-prompting)
        - [Chain of Thought Prompting](#chain-of-thought-prompting-cot)
- [How Prompt Engineering Works](#how-prompt-engineering-works)
    - [Prompt Calibration](#1-prompt-calibration)
    - [Iterate and Evaluate](#2-iterate-and-evaluate)
    - [Calibrate and Fine tune](#3-calibrate-and-fine-tune)
    - [Summary: the Lifecycle of Prompt Engineering](#summary-the-lifecycle-of-prompt-engineering)
- [Prompt Engineering Responsibilities](#prompt-engineer-responsibilities)
    - [Craft Effective Prompts](#craft-effective-prompts)
    - [Test AI Behavior](#test-ai-behavior)
    - [Refine and Optimize Prompts](#refine-and-optimize-prompts)
- [Chain of Thought Prompting](#chain-of-thought-cot-prompting)
    - [Definition](#definition)
    - [Example Comparison](#-example-comparison)
- [Interview Questions](#interview-questions)
    - [How do you Evaluate the Effectiveness of a Prompt](#how-do-you-evaluate-the-effectiveness-of-a-prompt)
        - [Output Quality](#1-output-quality)
        - [Consistency](#2-consistency)
        - [Task Specific Metrics](#3-task-specific-metrics)
        - [Human Evaluation](#4-human-evaluation)
        - [A/B Testing](#5-ab-testing)
    - [What are Some Strategies for Avoiding Common Pitfalls in Prompt Design](#what-are-some-strategies-for-avoiding-common-pitfalls-in-prompt-design-eg-leading-questions-ambiguous-instructions)
        - [Avoid Leading Questions](#1-avoid-leading-questions)
        - [Clear and Concise Instruction](#2-clear-and-concise-instructions)
        - [Context Provision](#3-context-provision)
        - [Iterative Testing](#4-iterative-testing)
    - [How do you Approach Iterative Prompt Refinement to Improve LLM Performance](#how-do-you-approach-iterative-prompt-refinement-to-improve-llm-performance)
        - [Initial Design](#1-initial-design)
        - [Testing and Evaluation](#2-testing-and-evaluation)
        - [Analysis](#3-analysis)
        - [Refinement](#4-refinement)
        - [Repeat](#5-repeat)
    - [How Does the Choice of a Tokenizer Impact Prompt Engineering and Model Performance](#how-does-the-choice-of-a-tokenizer-impact-prompt-engineering-and-model-performance)
- [What is Zero Shot Learning and How Does It Apply to LLMs](#what-is-zero-shot-learning-and-how-does-it-apply-to-llms)
    - [What is Zero SHot Learning](#1-what-is-zero-shot-learning)
    - [Why Zero Shot Learning Works for LLMs](#2-why-zero-shot-learning-works-for-llms)
    - [Zero Shot Learning in LLMs(Prompt Based)](#3-zero-shot-learning-in-llms-prompt-based)
- [Explain the concept of "few-shot learning" in LLMs and its advantages](#explain-the-concept-of-few-shot-learning-in-llms-and-its-advantages)
    - [What is Few-Shot Learning in LLMs](#1-what-is-few-shot-learning-in-llms)
    - [How Few-Shot Learning Works in LLMs](#2-how-few-shot-learning-works-in-llms)
    - [Few-Shot Learning vs Zero-Shot Learning vs Fine-Tuning](#3-few-shot-vs-zero-shot-vs-fine-tuning)
    - [Advantages of Few-Shot Learning](#5-advantages-of-few-shot-learning-from-the-question)
        - [Reduced Data Requirements](#1-reduced-data-requirements)
        - [Increased Flexibility](#2-increased-flexibility)
        - [Cost Efficiency](#3-cost-efficiency)
    - [When Few-Shot Learning is Better than Zero Shot](#6-when-few-shot-learning-is-better-than-zero-shot)
- [Some Common Examples of Prompt Engineering](#some-common-examples-of-prompt-engineering)
    - [1. Zero Shot Prompting](#1-zero-shot-prompting)
    - [2. One Shot Prompting](#2-one-shot-prompting)
    - [3. Few Shot Prompting](#3-few-shot-prompting)
    - [4. Chain of Thought Prompting](#4-chain-of-thought-prompting-cot)
    - [5. Role-based Prompting](#5-role-based-prompting)
    - [6. Contextual Prompting](#6-contextual-prompting)
    - [7. Structured Output Prompting](#7-structured-output-prompting)
    - [8. Prompt Chaining](#8-prompt-chaining)
    - [9. Self COnsistency Prompting](#9-self-consistency-prompting)
    - [10. React Prompting-Reason Act](#10-react-prompting-reason--act)
    - [Comparison Prompt Chaining vs self](#comparison-prompt-chaining-vs-self-consistency-vs-react)
    - [Comparison: Common Prompt Engineering Techniques](#comparison-common-prompt-engineering-techniques)
    - [Prompt Engineering vs Fine Tuning](#prompt-engineering-vs-fine-tuning)

## What is Prompt Engineering?

### Definition

**Prompt Engineering** is the process of designing, structuring, refining, and optimizing the input provided to a Large Language Model (LLM) to influence its behavior and guide it toward generating the desired output.

Unlike fine-tuning, which modifies the model's internal weights through additional training, prompt engineering controls the model's behavior at **inference time without modifying its parameters**.

LLMs generate responses by predicting tokens based on the input context and previously generated tokens. Therefore, the wording, structure, instructions, examples, and contextual information included in a prompt can significantly influence the model's output.

### How Does Prompt Engineering Work?

A well-designed prompt may contain the following components:

- **Instruction:** Defines what task the model should perform.
- **Context:** Provides relevant background information or external knowledge.
- **Role:** Specifies the perspective or behavior the model should adopt.
- **Examples:** Demonstrates the expected input-output patterns.
- **Constraints:** Defines limitations, rules, or requirements.
- **Output Format:** Specifies how the response should be structured, such as JSON, Markdown, or plain text.
- **Input Data:** Contains the actual information that the model needs to process.

Not every prompt requires all these components. The appropriate structure depends on the complexity and requirements of the task.

### Example in What is Prompt Engineering

#### Basic Prompt

```text
Explain machine learning.
```

This prompt is ambiguous because it does not specify the target audience, level of detail, or expected output format.

#### Engineered Prompt

```text
Role:
You are a computer science professor.

Task:
Explain the fundamental concepts of machine learning.

Context:
The audience consists of undergraduate computer science
students with basic Python programming experience.

Requirements:
- Explain supervised and unsupervised learning.
- Provide one practical example for each.
- Use simple technical terminology.
- Keep the response under 300 words.

Output Format:
Return the explanation using Markdown headings.
```

The engineered prompt provides clearer instructions, reduces ambiguity, and gives the model more information about the expected response.

### Prompt Engineering Workflow

```mermaid
graph TD
    A[User Intent] --> B[Design Initial Prompt]
    B --> C[LLM Inference]
    C --> D[Generated Output]
    D --> E[Evaluate Output]
    E --> F{Meets Requirements?}
    F -->|No| G[Refine Prompt]
    G --> C
    F -->|Yes| H[Final Output]
```

Prompt engineering is typically an **iterative process**. Developers evaluate the generated outputs and refine the prompt until it satisfies the desired requirements.

### Why Does Prompt Engineering Matter?

- **Accuracy:** Can improve the correctness of generated responses.
- **Relevance:** Helps the model focus on the intended task.
- **Consistency:** Encourages predictable and standardized outputs.
- **Controllability:** Influences the model's tone, behavior, and output structure.
- **Efficiency:** Reduces unnecessary responses and manual post-processing.
- **Adaptability:** Allows a single pre-trained model to perform different tasks without retraining.
- **Grounding:** Can reduce hallucinations by providing relevant external information.

### Summary of Prompt Engineering

| Aspect | Explanation |
|--------|-------------|
| **Definition** | Designing and optimizing model inputs to influence LLM behavior and output |
| **Goal** | Translate human intent into instructions that an LLM can effectively follow |
| **Mechanism** | Influence token generation through instructions, context, examples, and constraints |
| **Execution Stage** | Inference time |
| **Model Weight Modification** | No |
| **Additional Training Required** | No |
| **Process** | Design, execute, evaluate, and iteratively refine prompts |
| **Result** | More accurate, relevant, consistent, and structured responses |
| **Common Applications** | Classification, summarization, code generation, RAG, and AI agents |
| **Limitations** | Cannot guarantee factual accuracy, eliminate hallucinations, or permanently change model behavior |

## Core Idea
### Generative AI and Its Dependence on Prompts
- Generative AI systems are designed to generate specific outputs based on the quality of provided prompts.
    - Generative AI refers to systems that can **create new content** — text, images, code, etc.
    - These models don’t just rely on their internal knowledge; the **prompt** (the user’s input) determines how they interpret and generate the response.
    - Therefore, **the better the prompt**, **the better the output**.
### **The Role of Prompt Engineering**
- Prompt engineering helps generative AI models better comprehend and respond to a wide range of queries, from the simple to the highly technical.
- This means prompt engineering:
    - Teaches models how to handle **different levels of complexity** in questions or tasks.
    - Makes AI more **context-aware** and **adaptive**.
    - Ensures the model produces responses aligned with user intent — whether it’s a simple question or a technical command.

### **The Basic Rule: Good Prompts = Good Results**
- “The basic rule is that good prompts equal good results.”
- This line summarizes the **core principle** of prompt engineering — the **output quality is directly tied to the input design**.
        
### **Iterative Refinement and Learning**
- Generative AI relies on the iterative refinement of different prompt engineering techniques to effectively learn from diverse input data and adapt to minimize biases, confusion, and produce more accurate responses.
- This highlights the **process-oriented nature** of prompt engineering:
    - It’s **iterative** — prompts are continuously refined and tested.
    - It helps AI models:
        - Learn from diverse examples
        - Reduce biases
        - Avoid confusion or hallucinations
        - Increase accuracy
- So, prompt engineering is not just writing prompts — it’s a **systematic method** of improving model behavior.
### **The Role of Prompt Engineers**
- Prompt engineers play a pivotal role in crafting queries that help generative AI models understand not just the language but also the nuance and intent behind the query.
- This part describes **the job of a prompt engineer**:
    - They design prompts that communicate **both meaning and intention**.
    - They must understand how the AI interprets text, so they can express instructions in a way that the model “understands.”
    - A good prompt engineer ensures the output (text, code, summary, etc.) matches the **desired context and tone**.
### **Impact on Output Quality**
- A high-quality, thorough, and knowledgeable prompt, in turn, influences the quality of AI-generated content, whether it’s images, code, data summaries or text.
- Here, the document emphasizes that **prompt quality** impacts **all forms of AI output**, not just text.
- Whether an AI is generating:
    - **Text** (e.g., essays, summaries)
    - **Code** (e.g., Python functions)
    - **Images** (e.g., using text-to-image models)
        - the structure and clarity of the prompt determine how effectively it performs.

### **The Bridge Between Raw Queries and Meaningful Responses**
- A thoughtful approach to creating prompts is necessary to bridge the gap between raw queries and meaningful AI-generated responses.
- This highlights the **core purpose** of prompt engineering — it acts as a **bridge** between what humans mean and what AI generates.
- Without well-engineered prompts, AI might misinterpret or oversimplify the query.

### **Role of Fine-Tuning and Optimization**
- By fine-tuning effective prompts, engineers can significantly optimize the quality and relevance of outputs to solve for both the specific and the general.
- Here, the author notes that prompt engineering works similarly to **fine-tuning** a model, but at the **instruction level**.
- Instead of retraining the model, prompt engineers **adjust the input** to make the model perform better on different kinds of tasks.

## Why is Prompt Engineering Important
### **Direct Influence on Output Quality**
- Prompt engineering is **critical** because the **quality**, **relevance**, and **accuracy** of AI-generated outputs depend heavily on the quality of the prompt.
    - A vague or poorly structured prompt can lead to irrelevant, incomplete, or incorrect responses.
- **Example**:
    - ❌ Bad prompt: “Explain AI.” → produces a generic response.
    - ✅ Good prompt: “Explain artificial intelligence in simple terms with two real-world examples.” → yields a clearer and more useful answer.
### **Ensuring AI Understands User Intent**
- A well-engineered prompt helps the AI **comprehend what the user truly wants**.
- Generative AI doesn’t “think” or “understand” context like humans do—it predicts text based on patterns.
- 
### Reducing Postprocessing Effort
- When prompts are poorly designed, users often need to **manually edit or filter** the AI’s responses afterward.
- Prompt engineering reduces this burden by **guiding the model** to produce high-quality, ready-to-use outputs right away — saving time and effort.
### Enabling Effective Use Across Industries
- As generative AI (gen AI) becomes widespread — in **education**, **software development**, **marketing**, **healthcare**, etc. — organizations need reliable ways to use it effectively.
- Prompt engineering provides **structure and best practices** to get consistent and actionable results from AI models.
### Bridge Between Queries and Outputs
- The text mentions that a **prompt engineering guide** serves as the key to unlocking AI’s full potential by bridging the gap between raw queries and actionable outputs.
## What skills does a prompt engineer need?
### **Familiarity with Large Language Models (LLMs)**
- Understanding how large language models (LLMs) work, including their capabilities and limitations, is essential for crafting effective prompts and optimizing AI outputs.
- Prompt engineers must understand:
    - How LLMs process language (tokenization, embeddings, attention mechanisms)
    - Their **strengths** (contextual reasoning, summarization, creativity)
    - Their **limitations** (bias, hallucination, factual inaccuracies)
- This knowledge allows engineers to **predict how the model will respond** and adjust prompts accordingly for best results.
### **Strong Communication Skills**
- Clear and effective communication is vital for defining goals, providing precise instructions to AI models and collaborating with multidisciplinary teams.
- Prompt engineers must be excellent communicators because:
    - They translate **human intent into structured prompts**
    - They collaborate with **data scientists**, **developers**, and **designers**
### Advanced Prompting Techniques
#### **Zero-Shot Prompting**
- The model is given a new task it has never been trained on — it must infer what to do from context alone.
    - Tests the model’s generalization ability.
    - Example:
        - “Translate this sentence into French: ‘How are you?’” — no example given.
#### **Few-Shot Prompting**
- The model is provided with a few examples before performing the actual task.
    - Helps the model **learn the pattern** of the desired response.
    - Example：
        - Hello → Bonjour
        - Thank you → Merci
        - Now translate: ‘Good night.’”
    - The examples (“shots”) help the model infer the correct output style.
#### **Chain-of-Thought Prompting (CoT)**
- Encourages the model to **explain its reasoning step-by-step**.
- This method improves accuracy and logical consistency, especially in **math**, **reasoning**, or **decision-making tasks**.
- Example:
    - “Let’s solve this step by step.”
- CoT allows the model to simulate human reasoning, producing more coherent and traceable answers.

### **Linguistic and Contextual Understanding**
- “English is often the primary language used to train generative AI… every word in a prompt can influence the outcome.”
- Prompt engineers need strong knowledge of:
    - **Vocabulary** and **linguistics**
    - **Tone**, **phrasing**, and **nuance**
### **Domain-Specific Knowledge**
- “If the goal is to generate code… image generators… or language context…”
- Depending on the use case, prompt engineers must also understand:
    - **Programming and software engineering** (for code generation)
    - **Art, photography, and film** (for visual models)
    - **Literary theory and storytelling** (for text generation)
- This helps create **domain-appropriate** and **contextually rich** prompts.
### **Broad Understanding of AI Tools and Frameworks**
### **Summary Table Of Skills of Prompt Engineer** 
| **Skill**                 | **Description**                                            |
| ------------------------- | ---------------------------------------------------------- |
| **LLM Knowledge**         | Understand how large language models work and their limits |
| **Communication**         | Translate human intent into precise AI instructions        |
| **Technical Explanation** | Explain complex AI behaviors to nontechnical teams         |
| **Python Programming**    | Automate, test, and integrate AI prompts                   |
| **Algorithms & Data**     | Optimize prompt logic and system performance               |
| **Creativity & Ethics**   | Innovate responsibly with awareness of AI risks            |
| **Advanced Prompting**    | Apply zero-shot, few-shot, and CoT prompting               |
| **Linguistics**           | Master nuance, phrasing, and context in prompts            |
| **Domain Expertise**      | Tailor prompts for code, art, or storytelling              |
| **Framework Knowledge**   | Use AI APIs and deep learning libraries effectively        |

## Prompt Elements
### 1. Instructions
- “Specific tasks or instructions that you want the model to perform.”
#### What this is
- This is the **core command** of the prompt — it defines **what task the model should do**.
- Examples of instruction verbs:
    - Explain
    - Summarize
    - Classify
    - Translate
    - Generate
    - Analyze
    - Compare
#### Example
```text
Summarize the following article.
```
#### Why it matters
- Without clear instructions:
    - The model doesn’t know the task
    - Outputs become generic or unpredictable

### 2. Context
#### What this is
- Context provides **background**, **role**, **constraints**, or **assumptions** that shape how the task should be performed.
- Context can include:
    - Role (“You are a data analyst”)
    - Audience (“for a non-technical audience”)
    - Domain (“in a medical setting”)
    - Constraints (“be neutral”, “avoid jargon”)
#### Example
```text
You are a financial analyst writing for executives.
```
#### Why it matters
- LLMs are **general-purpose**.
- Context temporarily turns them into **domain specialists**.
#### Without context:
- The model guesses your intent
- Output may be misaligned with expectations
- **Rule**: Context answers “In what situation should this task be done?”

### 3. Input Data
- “Content or questions entered by the user.”
#### What this is
- Input data is the **actual content to operate on**:
    - Text to summarize
    - Question to answer
    - Code to explain
    - Data to analyze
#### Example
```text
AI models like GPT are transforming how people create and learn...
```
#### Why it matters
- This is the **payload**.
- Instructions without input data often lead to:
    - Generic explanations
    - Hallucinated examples
#### Best practice
- Clearly separate input data from instructions:
```text
Summarize the following text:

[TEXT]
AI models like GPT are transforming...
[/TEXT]

```
- **Rule**: Input data answers “What information should the model work on?”

### 4. Output Instructions
- “Specifies the type or format of the output.”
#### What this is
-  Output instructions define **how the response should look**.
#### Example
```text
Output the summary in three bullet points.
Each bullet must be under 20 words.

```
#### Why it matters
- Without output instructions:
    - Formatting varies across runs
    - Downstream systems may break
    - Human readability decreases
- **Rule**: Output instructions answer “How should the response be structured?”

### How These Elements Work Together
- A **well-structured prompt** combines all four elements:
```text
Instructions:
Summarize the following article.

Context:
You are a technical writer explaining AI concepts to beginners.

Input Data:
AI models like GPT are transforming how people create and learn...

Output Instructions:
Provide three concise bullet points, each under 15 words.

```
- This prompt:
    - Removes ambiguity
    - Controls format
    - Improves consistency
    - Reduces hallucination

## Model-by-Model Prompt Engineering
### 1. GPT Models (OpenAI)

GPT models have evolved from traditional autoregressive
text-completion models into instruction-following,
reasoning-capable, multimodal, and tool-enabled AI systems.

Different generations benefit from different prompting strategies.

#### 1.1 GPT-3.5

##### Prompt style
- Explicit and detailed instructions.
- Benefits from few-shot examples.
- Clearly defined input and output formats.
- Requires more guidance for complex tasks.

##### Recommended structure

```text
Task:
<task description>

Instructions:
- <instruction 1>
- <instruction 2>

Examples:
Input: <example input>
Output: <example output>

Now perform the task.

Input:
<actual input>

Output:
```

#### 1.2 GPT-4 / GPT-4o / GPT-4.1

##### Prompt style
- Strong instruction following.
- Supports complex contextual information.
- Role-based and structured prompting.
- Multimodal prompting on supported models.
- Explicit workflow instructions when necessary.

##### Recommended structure

```text
Role:
<role description>

Objective:
<task objective>

Context:
<background information>

Instructions:
- <instruction 1>
- <instruction 2>

Constraints:
- <constraint 1>
- <constraint 2>

Input:
<input data>

Output format:
<expected format>
```

##### Multimodal prompting example (GPT-4o)

```text
Task:
Analyze the attached architecture diagram.

Requirements:
- Identify the major system components.
- Explain the data flow between components.
- Identify potential performance bottlenecks.
- Recommend architectural improvements.

Return:
1. Architecture overview
2. Component analysis
3. Potential problems
4. Recommendations
```


#### 1.3 OpenAI Reasoning Models (o1 / o3 / o4-mini)

##### Prompt style
- Goal-oriented rather than heavily procedural.
- Simple and direct instructions.
- Clearly defined constraints.
- Explicit success criteria.
- Zero-shot prompting as the initial approach.
- Avoid unnecessary instructions prescribing every reasoning step.

##### Recommended structure

```text
Problem:
<problem description>

Given:
<available information>

Objective:
<desired result>

Constraints:
- <constraint 1>
- <constraint 2>

Success criteria:
<conditions that a correct solution must satisfy>

Output:
<final answer and verifiable explanation>
```

##### Example

```text
Problem:
Design an algorithm to detect cycles in a directed graph.

Constraints:
- Time complexity must be O(V + E).
- The graph may contain disconnected components.
- Use Python.

Success criteria:
- Correctly detects all directed cycles.
- Handles empty graphs and self-loops.

Output:
- Algorithm explanation
- Python implementation
- Complexity analysis
- Test cases
```


#### 1.4 GPT-5 / GPT-5.6

##### Prompt style
- Objective-oriented instructions.
- Supports native reasoning and configurable reasoning effort.
- Suitable for complex coding and research workflows.
- Benefits from clearly defined task boundaries.
- Supports structured outputs and tool calling.
- Avoid redundant reasoning instructions.

##### Recommended structure

```text
Role:
<role and responsibilities>

Objective:
<desired outcome>

Context:
<relevant information>

Requirements:
- <requirement 1>
- <requirement 2>

Constraints:
- <constraint 1>
- <constraint 2>

Available tools:
<tools provided by the application>

Success criteria:
<conditions for successful completion>

Deliverables:
<expected artifacts or outputs>
```

##### Example

```text
Role:
You are a backend software engineer.

Objective:
Design a scalable REST API for an e-commerce platform.

Requirements:
- Support users, products, orders, and payments.
- Use FastAPI and PostgreSQL.
- Include authentication and authorization.
- Handle concurrent requests safely.

Constraints:
- Follow REST conventions.
- Avoid unnecessary dependencies.
- Do not invent unsupported API capabilities.

Success criteria:
- Clear endpoint definitions.
- Valid database schema.
- Appropriate error handling.
- Secure authentication design.

Deliverables:
1. Architecture
2. Database schema
3. API endpoints
4. Implementation examples
```


#### 1.5 GPT-6 / GPT-6.1 / GPT-6.2

##### Representative models
- GPT-6.2 Astra
- GPT-6.2 Sol
- GPT-6.1 Terra
- GPT-6 Luna

##### Prompt style
- Outcome-oriented prompting.
- Precise task definitions and acceptance criteria.
- Explicit scope and permission boundaries.
- Relevant context instead of excessive instructions.
- Tool-enabled and agentic execution.
- Configurable reasoning effort where supported.
- Verification based on the requirements of the task.

##### Recommended structure

```text
# Objective
<what must be accomplished>

# Context
<project information and relevant background>

# Scope
<what the model should and should not change>

# Requirements
- <functional requirement>
- <technical requirement>

# Tools
<available tools and when to use them>

# Acceptance Criteria
- <measurable condition 1>
- <measurable condition 2>

# Deliverables
<required outputs>

# Completion
Stop when the acceptance criteria are satisfied.
Report any unresolved issues or limitations.
```

##### Software engineering agent example

```text
# Role
You are a software engineering agent working in an
existing production repository.

# Objective
Implement Redis caching for the product search endpoint.

# Context
The application uses FastAPI, PostgreSQL, and Redis.

# Scope
- Modify only search-related components.
- Preserve existing public API behavior.
- Do not introduce unrelated architectural changes.

# Requirements
- Implement cache-aside behavior.
- Use a configurable TTL.
- Invalidate affected cache entries after product updates.
- Preserve database fallback when Redis is unavailable.

# Verification
- Run relevant existing tests.
- Add tests for cache hits, misses, and invalidation.
- Verify that Redis failures do not break the endpoint.

# Acceptance Criteria
- Existing tests continue to pass.
- Cache behavior satisfies the new requirements.
- No breaking API changes are introduced.

# Deliverables
- Updated implementation.
- Unit tests.
- Summary of changes.
- Actual test results and remaining limitations.
```

### 2. Claude Models (Anthropic)

Claude models support a wide variety of tasks, including
document analysis, software engineering, reasoning,
multimodal understanding, and agentic workflows.

Common prompting techniques include XML-based prompt
organization, contextual grounding, explicit instructions,
and configurable thinking capabilities.


#### 2.1 Claude 3 / Claude 3.5 / Claude 3.7

##### Prompt style of Claude 3 Series
- Clear natural-language instructions.
- XML tags for separating instructions and input data.
- Relevant background context.
- Few-shot examples for specialized tasks.
- Explicit output requirements.
- Long-document analysis.
- Extended thinking on supported variants.

##### Recommended structure of Claude 3

```xml
<role>
<role description>
</role>

<context>
<background information>
</context>

<task>
<task description>
</task>

<requirements>
- <requirement 1>
- <requirement 2>
</requirements>

<input>
<input data>
</input>

<output_format>
<expected format>
</output_format>
```

##### Example of Claude 3

```xml
<role>
You are a senior software architect.
</role>

<context>
The application is a distributed e-commerce system.
It uses microservices and an event-driven architecture.
</context>

<task>
Evaluate the proposed system architecture.
</task>

<requirements>
- Identify scalability bottlenecks.
- Identify potential single points of failure.
- Explain consistency trade-offs.
- Recommend practical improvements.
</requirements>

<output_format>
Return a technical report with clearly labeled sections.
</output_format>
```


#### 2.2 Claude 4 / Claude 4.5 / Claude 4.6

##### Prompt style
- Explicit task definitions.
- Clear instructions regarding actions versus recommendations.
- Context explaining the purpose of requirements.
- Tool-use instructions for agentic execution.
- Extended or adaptive thinking on supported variants.
- Avoid unnecessary emphasis and repetitive instructions.

##### Recommended structure

```xml
<objective>
<desired outcome>
</objective>

<context>
<project background>
</context>

<instructions>
<required actions>
</instructions>

<constraints>
<scope and limitations>
</constraints>

<tools>
<available tools and conditions for using them>
</tools>

<verification>
<criteria for evaluating the completed work>
</verification>

<deliverables>
<expected outputs>
</deliverables>
```

##### Agentic coding example

```xml
<objective>
Fix the authentication bug in the existing application.
</objective>

<context>
Users are unexpectedly logged out when their access token
expires because token refresh requests sometimes fail.
</context>

<instructions>
- Inspect the relevant authentication code.
- Identify the root cause.
- Implement the necessary fix.
- Run the relevant tests.
</instructions>

<constraints>
- Preserve the existing authentication architecture.
- Avoid unrelated refactoring.
- Do not weaken security controls.
</constraints>

<verification>
Confirm that expired access tokens can be refreshed
without interrupting valid user sessions.
</verification>

<deliverables>
- Code changes.
- Root cause explanation.
- Test results.
- Remaining limitations.
</deliverables>
```


#### 2.3 Claude Opus 5 / Opus 5.5

##### Prompt style
- High-complexity and outcome-oriented tasks.
- Suitable for architecture design and complex engineering.
- Native thinking capabilities.
- Strong task autonomy within defined boundaries.
- Avoid unnecessary verification loops.
- Avoid prescribing every implementation step.

##### Recommended structure

```xml
<mission>
<overall objective>
</mission>

<context>
<relevant information>
</context>

<requirements>
<what the completed result must contain>
</requirements>

<boundaries>
<allowed and prohibited changes>
</boundaries>

<acceptance_criteria>
<conditions for successful completion>
</acceptance_criteria>

<deliverables>
<final artifacts>
</deliverables>
```

##### Example

```xml
<mission>
Design a fault-tolerant distributed payment system.
</mission>

<context>
The system processes thousands of transactions per second
across multiple geographical regions.
</context>

<requirements>
- Idempotent payment operations.
- Event-driven processing.
- Recovery from partial failures.
- Prevention of duplicate payments.
- Appropriate transaction consistency.
</requirements>

<boundaries>
- Do not assume exactly-once network delivery.
- Identify architectural trade-offs.
- Clearly distinguish assumptions from established facts.
</boundaries>

<acceptance_criteria>
The architecture explains how duplicate charges,
service failures, and network failures are handled.
</acceptance_criteria>

<deliverables>
Architecture diagram, component descriptions,
failure scenarios, and implementation recommendations.
</deliverables>
```


#### 2.4 Claude Sonnet 5 / Sonnet 5.5

##### Prompt style
- Practical software engineering and professional workflows.
- Specific requirements with manageable task scope.
- Clear distinction between analysis and execution.
- Explicit deliverables.
- Adaptable reasoning effort on supported models.
- Avoid unnecessary expansion beyond the requested task.

##### Recommended structure

```xml
<task>
<specific task>
</task>

<context>
<relevant background>
</context>

<requirements>
<functional requirements>
</requirements>

<scope>
<allowed changes>
</scope>

<output>
<expected deliverables>
</output>
```

##### Example

```xml
<task>
Implement pagination for an existing REST API.
</task>

<context>
The backend uses Django REST Framework.
The current endpoint returns all database records.
</context>

<requirements>
- Support configurable page sizes.
- Preserve existing filter functionality.
- Include pagination metadata.
</requirements>

<scope>
Modify only the relevant endpoint and its tests.
</scope>

<output>
Updated code, tests, and a concise implementation summary.
</output>
```


#### 2.5 Claude Haiku 4.5 / Haiku 5.5

##### Prompt style
- Concise and focused instructions.
- Suitable for high-volume and latency-sensitive tasks.
- Clearly defined classification labels.
- Explicit output formats.
- Small numbers of representative examples when needed.

##### Recommended structure

```xml
<task>
<simple task description>
</task>

<rules>
- <rule 1>
- <rule 2>
</rules>

<input>
<input data>
</input>

<output_format>
<required format>
</output_format>
```

##### Example

```xml
<task>
Classify the following customer support ticket.
</task>

<rules>
Use exactly one of the following categories:
- Billing
- Technical
- Account
- Shipping
- Other

Return only the category name.
</rules>

<input>
My credit card was charged twice for the same order.
</input>
```

##### Expected output

```text
Billing
```


#### 2.6 Claude Fable 5.2 / Mythos 5.2

##### Prompt style
- Complex reasoning and long-duration workflows.
- Outcome-oriented task delegation.
- Explicit permission and approval boundaries.
- Clear completion criteria.
- Progress reporting for substantial tasks.
- Avoid unnecessary procedural instructions.

##### Recommended structure

```xml
<mission>
<overall project objective>
</mission>

<context>
<project state, background, and dependencies>
</context>

<scope>
<authorized work>
</scope>

<permissions>
<allowed actions and actions requiring approval>
</permissions>

<requirements>
<functional and non-functional requirements>
</requirements>

<success_criteria>
<conditions for completing the mission>
</success_criteria>

<reporting>
<progress and final reporting requirements>
</reporting>
```

##### Example

```xml
<mission>
Migrate an existing monolithic backend into a modular
service architecture.
</mission>

<context>
The application currently uses Django, PostgreSQL,
Redis, and a background task queue.
</context>

<scope>
Analyze dependencies, define module boundaries,
and implement approved migration stages.
</scope>

<permissions>
- Inspect the existing codebase.
- Create and modify local implementation files.
- Run local tests.
- Obtain approval before destructive database changes
  or production deployment.
</permissions>

<requirements>
- Preserve existing business behavior.
- Maintain backward compatibility.
- Minimize operational downtime.
</requirements>

<success_criteria>
Each approved migration stage passes its relevant tests
and has a documented rollback strategy.
</success_criteria>

<reporting>
Report completed stages, blocked tasks, actual test
results, and unresolved risks.
</reporting>
```
### 3. Gemini (Google)

#### Prompt Style of Gemini

- Instruction-driven and task-oriented.
- Supports structured and concise prompts.
- Strong multimodal capabilities, including text, images,
  audio, video, and documents on supported models.
- Supports long-context document analysis.
- Supports zero-shot and few-shot prompting.
- Supports structured output generation.
- Supports function calling and external tool integration.
- Supports grounding with external information sources.
- Supports configurable thinking capabilities on
  supported models.

#### Recommended Structure of Gemini

```text
Role:
<optional role definition>

Task:
<clear task description>

Context:
<relevant background information>

Input:
<text, image, video, audio, or document>

Requirements:
- <requirement 1>
- <requirement 2>

Constraints:
- <constraint 1>
- <constraint 2>

Output format:
<expected output format>
```

#### 3.1 Basic Instruction-Based Prompting

**Use case:** Technical concept explanation.

```text
Task:
Explain Retrieval-Augmented Generation (RAG).

Audience:
Software engineers with basic knowledge of LLMs.

Requirements:
- Explain the retrieval process.
- Explain the generation process.
- Provide a practical application.
- Explain how RAG can reduce hallucinations.

Constraints:
- Use fewer than 200 words.
- Avoid unnecessary mathematical details.

Output format:
1. Definition
2. Workflow
3. Example
4. Advantages
```

**Key concept:** Clearly define the task, audience,
requirements, and expected output structure.


#### 3.2 Role-Based Prompting

**Use case:** Software architecture design.

```text
Role:
You are a senior cloud solution architect.

Task:
Design a scalable backend architecture for
an e-commerce application.

Context:
The application serves 100,000 daily active users.

Requirements:
- User authentication
- Product search
- Order processing
- Payment processing
- Database storage

Constraints:
- Prioritize scalability and reliability.
- Consider infrastructure costs.
- Avoid unnecessary architectural complexity.

Output format:
1. Architecture overview
2. System components
3. Data flow
4. Scalability strategy
5. Architectural trade-offs
```

**Key concept:** Assigning a role helps guide the
model's technical perspective and priorities.


#### 3.3 Few-Shot Prompting

**Use case:** Customer support ticket classification.

```text
Task:
Classify customer support tickets.

Categories:
- Billing
- Technical
- Account
- Shipping
- Other

Examples:

Input: I was charged twice.
Output: Billing

Input: The application keeps crashing.
Output: Technical

Input: I forgot my password.
Output: Account

Input: My package has not arrived.
Output: Shipping

Input: What are your business hours?
Output: Other

Now classify the following ticket.

Input:
I cannot update my account email address.

Output:
```

**Expected output:**

```text
Account
```

**Key concept:** Demonstrations help the model
understand classification rules and output patterns.


#### 3.4 Multimodal Image Understanding

**Use case:** Analyze a software architecture diagram.

```text
Task:
Analyze the attached system architecture diagram.

Input:
<attached architecture image>

Requirements:
- Identify the visible system components.
- Explain the connections between components.
- Describe the data flow.
- Identify potential performance bottlenecks.
- Identify potential single points of failure.

Constraints:
- Do not invent components that are not visible.
- Clearly distinguish observations from assumptions.

Output format:
1. Identified components
2. Data flow
3. Potential problems
4. Recommendations
```

**Conceptual workflow:**

```mermaid
graph TD
    A[Text Instructions] --> C[Gemini]
    B[Architecture Image] --> C
    C --> D[Visual Understanding]
    D --> E[Architecture Analysis]
    E --> F[Recommendations]
```

**Key concept:** Gemini can combine textual
instructions with visual information to perform
multimodal analysis.


#### 3.5 Multimodal Image Data Extraction

**Use case:** Extract structured information from
a product specification image.

```text
Task:
Extract product specifications from the attached image.

Input:
<attached product specification image>

Requirements:
- Extract the product name.
- Extract the model number.
- Extract the operating frequency.
- Extract the power consumption.
- Extract the dimensions.
- Extract the supported network technologies.

Constraints:
- Use null for unavailable information.
- Preserve the original measurement units.
- Do not infer specifications that are not visible.

Output format:
Return valid JSON only.
```

**Illustrative output:**

```json
{
    "product_name": "Wireless Router",
    "model_number": "AX3000",
    "operating_frequency": [
        "2.4 GHz",
        "5 GHz"
    ],
    "power_consumption": "12 W",
    "dimensions": null,
    "supported_networks": [
        "Wi-Fi 6"
    ]
}
```

**Key concept:** Multimodal prompting can transform
visual information into machine-readable data.


#### 3.6 Video Understanding

**Use case:** Analyze a recorded technical presentation.

```text
Task:
Analyze the attached technical presentation video.

Input:
<attached video>

Requirements:
- Identify the main topics.
- Summarize each major section.
- Identify important technical concepts.
- Provide timestamps for significant events.
- Extract actionable recommendations.

Constraints:
- Base the analysis on the provided video.
- Mark uncertain timestamps as approximate.
- Do not invent statements that were not made.

Output format:
A table containing:
- Timestamp
- Topic
- Summary
- Important concepts
```

**Illustrative output:**

| Timestamp | Topic | Summary |
|-----------|-------|---------|
| 00:00 | Introduction | Introduction to LLMs |
| 02:30 | Transformers | Transformer architecture |
| 08:15 | Attention | Self-attention mechanism |
| 15:20 | RAG | External knowledge retrieval |
| 22:10 | Evaluation | LLM evaluation metrics |

**Key concept:** Video prompting allows the model
to analyze temporal, visual, and auditory information
on supported models.


#### 3.7 Audio Understanding

**Use case:** Analyze a recorded engineering meeting.

```text
Task:
Analyze the attached meeting recording.

Input:
<attached audio recording>

Requirements:
- Summarize the discussion.
- Identify major decisions.
- Extract action items.
- Identify deadlines and responsible individuals.
- Identify unresolved technical problems.

Constraints:
- Do not invent participant names.
- Use "Unknown" when the responsible person
  cannot be identified.
- Mark unclear audio segments as uncertain.

Output format:
1. Meeting summary
2. Decisions
3. Action items
4. Unresolved issues
```

**Illustrative output:**

| Action Item | Owner | Deadline |
|-------------|-------|----------|
| Optimize database queries | Backend Team | Friday |
| Add API integration tests | QA Team | Monday |
| Review deployment configuration | Unknown | Not specified |

**Key concept:** Audio prompting enables information
extraction and summarization from spoken content.


#### 3.8 Long-Context Document Analysis

**Use case:** Analyze a large technical document.

```text
Task:
Analyze the attached software design document.

Input:
<attached technical document>

Requirements:
- Summarize the overall system design.
- Identify functional requirements.
- Identify non-functional requirements.
- Extract architectural decisions.
- Identify inconsistencies between sections.
- Identify missing requirements.

Constraints:
- Base conclusions on the provided document.
- Reference relevant sections when possible.
- Clearly distinguish facts from recommendations.
- Do not invent undocumented requirements.

Output format:
1. Executive summary
2. Functional requirements
3. Non-functional requirements
4. Architectural decisions
5. Inconsistencies
6. Recommendations
```

**Conceptual workflow:**

```mermaid
graph TD
    A[Large Technical Document] --> B[Gemini Context Window]
    B --> C[Document Understanding]
    C --> D[Requirement Extraction]
    C --> E[Architecture Analysis]
    C --> F[Consistency Analysis]
    D --> G[Technical Report]
    E --> G
    F --> G
```

**Key concept:** Long-context prompting allows the
model to analyze relationships across multiple
sections of large documents.

The supported context window depends on the
specific Gemini model.


#### 3.9 Multiple-Document Comparison

**Use case:** Compare two technical proposals.

```text
Task:
Compare the two attached architecture proposals.

Input:
- Document A: Microservices Architecture
- Document B: Modular Monolith Architecture

Evaluation criteria:
- Scalability
- Maintainability
- Deployment complexity
- Infrastructure cost
- Fault tolerance
- Development productivity

Context:
The engineering team consists of five developers.
The application is expected to grow gradually.

Requirements:
- Compare both proposals objectively.
- Identify advantages and disadvantages.
- Support conclusions with document evidence.
- Recommend an architecture based on the context.

Output format:
1. Comparison table
2. Advantages and disadvantages
3. Recommendation
4. Supporting rationale
```

**Illustrative output:**

| Criterion | Microservices | Modular Monolith |
|-----------|---------------|------------------|
| Independent scaling | Higher flexibility | More limited |
| Deployment complexity | Higher | Lower |
| Operational overhead | Higher | Lower |
| Service isolation | Stronger | More limited |
| Initial development | More complex | Simpler |

**Key concept:** Gemini can analyze multiple documents
within the same context and compare their contents
using predefined evaluation criteria.


#### 4.10 Structured Output Prompting

**Use case:** Extract information into JSON.

```text
Task:
Extract employee information from the input text.

Input:
Alice is a 28-year-old software engineer at Google.
She specializes in Python, Java, and machine learning.
She has five years of professional experience.

Requirements:
- Return valid JSON.
- Use null for missing values.
- Do not invent information.
- Do not include Markdown code fences.

Output schema:
{
    "name": string,
    "age": integer,
    "company": string,
    "occupation": string,
    "skills": array of strings,
    "years_of_experience": integer
}
```

**Expected output:**

```json
{
    "name": "Alice",
    "age": 28,
    "company": "Google",
    "occupation": "Software Engineer",
    "skills": [
        "Python",
        "Java",
        "Machine Learning"
    ],
    "years_of_experience": 5
}
```

**Key concept:** Structured output prompting allows
LLM responses to be integrated with databases,
APIs, and downstream applications.

For stronger format guarantees, use Gemini's
API-level structured output capabilities where
supported.


#### 4.11 Contextual Prompting and Grounding

**Use case:** Answer questions using company policies.

```text
Context:

Company Return Policy:

- Unopened products can be returned within 30 days.
- Opened products can be returned within 15 days.
- Clearance products cannot be returned.
- Defective products can be exchanged within 90 days.

Task:
Answer the customer's question using only
the provided company policy.

Requirements:
- Do not use unsupported external information.
- Reference the relevant policy.
- If the answer is unavailable, return
  "Insufficient information."

Question:
Can I exchange a defective product after 60 days?
```

**Expected output:**

```text
Yes.

According to the company return policy,
defective products can be exchanged within 90 days.
```

**Key concept:** Contextual grounding reduces
unsupported answers by providing the model with
relevant external information.

This technique is commonly used in RAG systems.


#### 4.12 Google Search Grounding

**Use case:** Research information that may change
over time.

```text
Task:
Compare the current capabilities of major
commercial large language models.

Requirements:
- Use Google Search grounding if available.
- Prioritize official model documentation.
- Verify model names and release information.
- Compare context windows and supported modalities.
- Include sources and publication dates.

Constraints:
- Do not invent model specifications.
- Distinguish verified facts from assumptions.
- State when information cannot be verified.

Output format:
1. Model comparison table
2. Major differences
3. Limitations
4. References
```

**Conceptual workflow:**

```mermaid
graph TD
    A[User Question] --> B[Gemini]
    B --> C{External Information Required?}
    C -->|Yes| D[Google Search Grounding]
    D --> E[Retrieved Information]
    E --> F[Grounded Generation]
    C -->|No| F
    F --> G[Answer with Sources]
```

**Key concept:** Search grounding allows supported
Gemini models to retrieve external information
and generate responses based on retrieved sources.

Google Search grounding must be enabled through
the application or API. Prompt instructions alone
do not provide search access.


#### 3.13 Reasoning-Oriented Prompting

**Use case:** Solve an algorithmic problem.

```text
Problem:
Given an integer array, find the length of
its longest increasing subsequence.

Input:
[10, 9, 2, 5, 3, 7, 101, 18]

Requirements:
- Design an O(n log n) algorithm.
- Implement the solution in Python.
- Explain the binary search mechanism.
- Explain the algorithm's correctness.
- Provide time and space complexity.

Success criteria:
- Return the correct subsequence length.
- Handle empty arrays.
- Handle duplicate elements.
- Satisfy the required time complexity.

Output format:
1. Algorithm explanation
2. Python implementation
3. Complexity analysis
4. Test cases
```

**Expected output:**

```python
from bisect import bisect_left


def length_of_lis(nums):
    tails = []

    for num in nums:
        index = bisect_left(tails, num)

        if index == len(tails):
            tails.append(num)
        else:
            tails[index] = num

    return len(tails)


print(length_of_lis([10, 9, 2, 5, 3, 7, 101, 18]))
```

```text
Output: 4

Time Complexity: O(n log n)
Space Complexity: O(n)
```

**Key concept:** For reasoning-capable models,
define the problem, constraints, and success
criteria instead of unnecessarily prescribing
every internal reasoning step.


#### 3.14 Function Calling and Tool-Based Prompting

**Use case:** Warehouse inventory management.

```text
Role:
You are a warehouse management agent.

Available tools:
- get_inventory(product)
- get_price(product)
- calculate_total(quantity, price)

Task:
Determine whether the customer's order can
be fulfilled.

Requirements:
- Check inventory using the inventory tool.
- Obtain the current product price.
- Calculate the total using the calculation tool.
- Use actual tool results.
- Do not invent inventory or pricing information.
- Report unavailable tools or failed executions.

Customer request:
Can I purchase 12 laptops from the warehouse?

Output format:
- Order availability
- Available inventory
- Requested quantity
- Unit price
- Total price
- Projected remaining inventory
```

**Conceptual workflow:**

```mermaid
graph TD
    A[User Request] --> B[Gemini]
    B --> C{Tool Required?}
    C -->|Yes| D[Generate Function Call]
    D --> E[Execute External Function]
    E --> F[Return Function Result]
    F --> B
    C -->|No| G[Final Response]
```

**Key concept:** Function calling allows Gemini
to interact with external APIs, databases,
and executable functions.

The application must register and execute
custom functions and return their results.

Providing function definitions in a prompt
does not automatically execute those functions.


#### 4.15 Agentic Software Engineering Prompting

**Use case:** Implement a feature in an existing repository.

```text
Role:
You are a software engineering agent.

Objective:
Implement pagination for the existing product
search API.

Context:
The application uses FastAPI and PostgreSQL.

Scope:
- Modify only the product search endpoint.
- Update relevant unit tests.
- Preserve existing API behavior.

Requirements:
- Support page and page_size parameters.
- Validate pagination parameters.
- Return pagination metadata.
- Preserve existing filtering and sorting.

Acceptance criteria:
- Existing tests continue to pass.
- Pagination returns the correct records.
- Invalid parameters are handled appropriately.
- No unrelated files are modified.

Deliverables:
1. Updated implementation
2. Unit tests
3. Summary of changes
4. Actual test results
5. Remaining limitations
```

**Key concept:** Agentic prompting focuses on
objectives, authorized actions, verification,
and completion criteria.

Actual repository access and test execution
require appropriate tools and permissions.

### 5. Llama Models (Meta, Open-Weight)

Llama is a family of large language models developed by Meta.

Llama models can be accessed through hosted APIs or deployed
locally using frameworks such as Hugging Face Transformers,
Ollama, llama.cpp, and vLLM.

Unlike proprietary models such as GPT and Claude, many Llama
models provide downloadable model weights under model-specific
license agreements.

#### 5.1 Prompt Style

- Instruction-driven for instruction-tuned models.
- Model-specific chat templates are important.
- Explicit separation of system, user, and assistant messages.
- Supports zero-shot and few-shot prompting.
- Supports contextual and role-based prompting.
- Supports structured output prompting.
- Supports tool calling on compatible instruction-tuned models
  and inference frameworks.
- Supports multimodal prompting on selected models.
- Benefits from clear instructions, relevant context,
  representative examples, and explicit output requirements.

#### 5.2 Different Generations of Llama

| Model | Representative Variants | Main Characteristics |
|-------|-------------------------|----------------------|
| Llama 1 | 7B, 13B, 33B, 65B | Base language modeling and text completion |
| Llama 2 | 7B, 13B, 70B | Base and chat models |
| Llama 3 | 8B, 70B | Improved instruction following |
| Llama 3.1 | 8B, 70B, 405B | Long context, multilingual tasks, tool use |
| Llama 3.2 | 1B, 3B, 11B, 90B | Lightweight text models and vision models |
| Llama 3.3 | 70B Instruct | Text-based instruction following |
| Llama 4 Scout | 17B active / 109B total | Multimodal, mixture-of-experts, long context |
| Llama 4 Maverick | 17B active / 400B total | Multimodal, mixture-of-experts |

Not every model supports the same input modalities,
context window, or tool-calling capabilities.


#### 5.3 Base Models vs. Instruction-Tuned Models

Llama models are commonly available in two categories.

##### Base Models

Base models are primarily trained for next-token prediction.

They are designed to continue a sequence of text rather
than necessarily respond as a conversational assistant.

Example:

```text
Machine learning is a branch of artificial intelligence that
```

Possible output:

```text
enables computers to learn patterns from data and make
predictions without being explicitly programmed for every task.
```

Few-shot demonstrations can help base models perform
tasks by establishing a pattern to continue.

##### Instruction-Tuned Models

Instruction-tuned models undergo additional training
to improve instruction following and assistant-like behavior.

Example:

```text
Task:
Explain machine learning.

Requirements:
- Use simple vocabulary.
- Provide one practical example.
- Keep the explanation under 100 words.
```

Instruction-tuned models are generally more suitable
for chatbots, question answering, RAG, and AI agents.

##### Comparison

| Feature | Base Model | Instruction-Tuned Model |
|---------|------------|-------------------------|
| Primary behavior | Text completion | Instruction following |
| Chat template | Usually unnecessary | Recommended |
| System prompt | Not inherently supported as a role | Supported by compatible templates |
| Few-shot prompting | Useful | Useful |
| Conversational tasks | Less suitable | More suitable |
| Further fine-tuning | Supported | Supported |
| Common application | Language modeling | AI assistants and chatbots |


#### 5.4 General Prompt Engineering Template

The following natural-language prompt template can be used
with instruction-tuned Llama models.

```text
Role:
<professional role or assistant identity>

Task:
<clear task description>

Context:
<relevant background information>

Input:
<input data>

Instructions:
- <instruction 1>
- <instruction 2>

Constraints:
- <constraint 1>
- <constraint 2>

Output Format:
<expected response format>
```

This is a human-readable prompt template.

It should not be confused with the model's native chat template,
which uses model-specific control tokens.


#### 5.5 Llama 1 Prompting

##### Prompt Style

- Text-completion-oriented.
- Relies on patterns in the input.
- Benefits from few-shot demonstrations.
- Does not have a universal native assistant chat template.

##### Recommended Structure

```text
Question: <example question 1>
Answer: <example answer 1>

Question: <example question 2>
Answer: <example answer 2>

Question: <new question>
Answer:
```

##### Example

```text
English: Hello
French: Bonjour

English: Thank you
French: Merci

English: Good evening
French:
```

Expected output:

```text
Bonsoir
```

**Key concept:** The model learns the expected continuation
pattern from examples provided in its input context.


#### 5.6 Alpaca-Style Instruction Prompting

Alpaca is an example of an instruction-tuned model derived
from the original Llama family.

Its instruction format became widely used in early
open-weight LLM fine-tuning projects.

##### Recommended Structure

```text
### Instruction:
<task description>

### Input:
<input data>

### Response:
```

##### Example

```text
### Instruction:
Classify the sentiment of the following customer review
as Positive, Negative, or Neutral.

### Input:
The product quality is excellent and the delivery was fast.

### Response:
```

Expected output:

```text
Positive
```

**Important:** This format is appropriate for models trained
with Alpaca-style instructions. It is not the official chat
format for every Llama model.


#### 5.7 Llama 2 Chat Prompting

Llama 2 Chat uses instruction delimiters to distinguish
user instructions and system-level context.

##### Special Tokens and Markers

| Token or Marker | Purpose |
|-----------------|---------|
| `<s>` | Beginning of sequence |
| `</s>` | End of sequence |
| `[INST]` | Beginning of a user instruction |
| `[/INST]` | End of a user instruction |
| `<<SYS>>` | Beginning of system instructions |
| `<</SYS>>` | End of system instructions |

##### Native Chat Template

```text
<s>[INST] <<SYS>>
<system prompt>
<</SYS>>

<user prompt> [/INST]
```

##### Example

```text
<s>[INST] <<SYS>>
You are a senior Python software engineer.
Provide concise explanations and practical examples.
<</SYS>>

Explain the difference between a Python list and a tuple.
Include one code example for each. [/INST]
```

Expected output:

```text
A list is mutable, meaning its elements can be modified.

Example:
numbers = [1, 2, 3]
numbers.append(4)

A tuple is immutable, meaning its elements cannot be
modified after creation.

Example:
numbers = (1, 2, 3)
```

##### Multi-Turn Conversation

```text
<s>[INST] <<SYS>>
You are a Python programming tutor.
<</SYS>>

What is a Python list? [/INST]
A list is an ordered, mutable collection.</s>
<s>[INST] Can a list contain duplicate elements? [/INST]
```

Expected output:

```text
Yes. Python lists can contain duplicate elements.
```

**Key concept:** Llama 2 Chat uses instruction boundaries
to distinguish user instructions from assistant responses.


#### 5.8 Llama 3 Instruct Prompting

Llama 3 introduced a different chat format that uses
explicit message-role headers.

##### Special Tokens

| Token | Purpose |
|-------|---------|
| `<\|begin_of_text\|>` | Beginning of input |
| `<\|end_of_text\|>` | End of text sequence |
| `<\|start_header_id\|>` | Beginning of a message-role header |
| `<\|end_header_id\|>` | End of a message-role header |
| `<\|eot_id\|>` | End of a conversation turn |

The backslashes in the table are Markdown escaping,
not part of the actual special tokens.

##### Native Chat Template

```text
<|begin_of_text|><|start_header_id|>system<|end_header_id|>

<system prompt><|eot_id|><|start_header_id|>user<|end_header_id|>

<user prompt><|eot_id|><|start_header_id|>assistant<|end_header_id|>

```

##### Example

```text
<|begin_of_text|><|start_header_id|>system<|end_header_id|>

You are a senior machine learning engineer.
Explain technical concepts clearly and provide practical examples.<|eot_id|><|start_header_id|>user<|end_header_id|>

Explain the difference between supervised and unsupervised learning.<|eot_id|><|start_header_id|>assistant<|end_header_id|>

```

Expected output:

```text
Supervised learning uses labeled training data.

For example, an email classification model learns
from emails labeled as spam or not spam.

Unsupervised learning uses unlabeled data to discover
patterns or groups.

For example, clustering can group customers based
on similar purchasing behavior.
```

**Key concept:** Explicit role headers help the model
distinguish instructions, conversation turns, and generated
responses.


#### 5.9 Llama 3.1 / Llama 3.2 / Llama 3.3 Prompting

These model generations extend the capabilities of the
Llama 3 family.

They use related chat-template conventions, although
the exact templates and supported roles can vary by checkpoint.

##### Prompt Style

- Clear and structured instructions.
- Role-based prompting.
- Long-context analysis on supported models.
- Few-shot learning.
- Contextual grounding.
- Structured information extraction.
- Tool calling on compatible models.
- Image understanding on Llama 3.2 Vision models.

##### Example 1 — Role-Based Prompting

System prompt:

```text
You are a senior backend software engineer.

Focus on:
- System architecture
- Performance
- Scalability
- Maintainability

Provide practical technical recommendations.
```

User prompt:

```text
An e-commerce website takes eight seconds to return
product search results.

Identify possible performance bottlenecks and
recommend solutions.
```

Expected output:

```text
Potential bottlenecks:
1. Slow database queries.
2. Missing database indexes.
3. Inefficient search algorithms.
4. Lack of caching.

Recommendations:
1. Analyze database query execution plans.
2. Add appropriate indexes.
3. Consider a dedicated search engine.
4. Implement caching for frequent queries.
```

##### Example 2 — Contextual Prompting for RAG

System prompt:

```text
You are a company policy assistant.

Answer questions using only the provided documents.

Rules:
- Cite relevant document IDs.
- Do not invent information.
- If the documents do not contain the answer,
  return "Insufficient information."
```

User prompt:

```text
Documents:

[Document 1]
Employees may work remotely up to three days per week.

[Document 2]
International remote work requires HR approval.

Question:
Can employees work remotely from another country?
```

Expected output:

```text
Yes, subject to HR approval.

Source: Document 2.
```

##### Example 3 — Structured Output Prompting

System prompt:

```text
You are an information extraction assistant.

Return valid JSON only.
Use null for missing values.
Do not invent information.
```

User prompt:

```text
Extract employee information from the following text.

Input:
Alice is a 28-year-old software engineer at Google.
She specializes in Python and machine learning.

Required fields:
- name
- age
- company
- occupation
- skills
- years_of_experience
```

Expected output:

```json
{
    "name": "Alice",
    "age": 28,
    "company": "Google",
    "occupation": "Software Engineer",
    "skills": [
        "Python",
        "Machine Learning"
    ],
    "years_of_experience": null
}
```

##### Example 4 — Few-Shot Prompting

System prompt:

```text
You are a customer support ticket classifier.

Return exactly one of the following categories:
Billing, Technical, Account, Shipping, Other.
```

User prompt:

```text
Examples:

Input: I was charged twice.
Output: Billing

Input: My application keeps crashing.
Output: Technical

Input: I forgot my password.
Output: Account

Input: My package has not arrived.
Output: Shipping

Input: What are your business hours?
Output: Other

Now classify:

Input: I cannot change my account email address.
Output:
```

Expected output:

```text
Account
```

**Key concept:** Modern Llama instruction-tuned models
support many of the same prompt engineering techniques
used with GPT, Claude, and Gemini.


#### 5.10 Llama 4 Scout and Maverick Prompting

Llama 4 introduces a mixture-of-experts (MoE) architecture
and native processing of text and images.

##### Model Comparison

| Feature | Llama 4 Scout | Llama 4 Maverick |
|---------|---------------|------------------|
| Architecture | Mixture-of-Experts | Mixture-of-Experts |
| Active parameters | 17B | 17B |
| Total parameters | 109B | 400B |
| Number of experts | 16 | 128 |
| Published context window | 10M tokens | 1M tokens |
| Text input | Yes | Yes |
| Image input | Yes | Yes |
| Text output | Yes | Yes |

Actual usable context length depends on the inference
framework, hardware resources, and deployment configuration.

The active parameter count does not represent the full
memory requirement for storing all model weights.

##### Prompt Style

- Objective-oriented and instruction-driven.
- Multimodal prompting using text and images.
- Long-context document analysis.
- Structured information extraction.
- Multilingual prompting.
- Tool-assisted workflows when supported.

##### Native Chat Template

Llama 4 uses different message-header tokens from Llama 3.

```text
<|begin_of_text|><|header_start|>system<|header_end|>

<system prompt><|eot|><|header_start|>user<|header_end|>

<user prompt><|eot|><|header_start|>assistant<|header_end|>

```

##### Example 1 — Multimodal Image Understanding

System prompt:

```text
You are a senior software architect.

Analyze visual diagrams objectively.
Distinguish visible information from assumptions.
Do not invent components that are not shown.
```

User prompt:

```text
Task:
Analyze the attached system architecture diagram.

Input:
<attached architecture image>

Requirements:
- Identify the visible system components.
- Explain the connections between components.
- Describe the data flow.
- Identify potential performance bottlenecks.
- Recommend architectural improvements.

Output format:
1. System components
2. Data flow
3. Potential bottlenecks
4. Recommendations
```

The actual image must be passed as a multimodal input
through the inference framework.

Writing an image placeholder in a text prompt does not
automatically provide visual information.

##### Example 2 — Multimodal Information Extraction

System prompt:

```text
You are a product specification extraction assistant.

Extract only information visible in the supplied image.
Return valid JSON.
Use null for unavailable information.
```

User prompt:

```text
Extract product specifications from the attached image.

Required fields:
- product_name
- model_number
- operating_frequency
- power_consumption
- dimensions
- supported_networks
```

Illustrative output:

```json
{
    "product_name": "Wireless Router",
    "model_number": "AX3000",
    "operating_frequency": ["2.4 GHz", "5 GHz"],
    "power_consumption": "12 W",
    "dimensions": null,
    "supported_networks": ["Wi-Fi 6"]
}
```

##### Example 3 — Long-Context Document Analysis

System prompt:

```text
You are a software architecture reviewer.

Base your analysis on the supplied documents.

Distinguish documented requirements from assumptions
and recommendations.
```

User prompt:

```text
Task:
Analyze the provided software design documents.

Requirements:
- Identify functional requirements.
- Identify non-functional requirements.
- Identify architectural decisions.
- Detect contradictions between documents.
- Identify missing requirements.
- Reference relevant document sections.

Output format:
1. Executive summary
2. Requirements
3. Architecture
4. Inconsistencies
5. Recommendations

Documents:
<provided documents>
```

##### Example 4 — Multilingual Prompting

System prompt:

```text
You are a multilingual technical translator.

Preserve technical terminology, code, and Markdown.
Do not introduce information absent from the original text.
```

User prompt:

```text
Translate the following technical passage into Chinese:

Retrieval-Augmented Generation improves language model
responses by retrieving relevant external information
and incorporating it into the generation context.
```

Expected output:

```text
检索增强生成（RAG）通过检索相关的外部信息，
并将其加入生成上下文，从而改善语言模型的回答。
```

**Key concept:** Llama 4 extends traditional text-based
prompting to multimodal and long-context applications.


#### 5.11 Function Calling and ReAct Prompting

Supported Llama instruction-tuned models can participate
in tool-based workflows.

##### System Prompt

```text
You are a warehouse management agent.

Available tools:
- get_inventory(product)
- get_price(product)
- calculate_total(quantity, price)

Requirements:
- Check inventory before confirming availability.
- Obtain pricing using the price tool.
- Calculate the total using the calculation tool.
- Do not invent tool observations.
- Report unavailable tools or failed executions.
```

##### User Prompt

```text
Can I purchase 12 laptops from the warehouse?

If available, calculate the total price.
```

##### Expected Tool Execution

```text
Action: get_inventory("laptop")
Observation: 20

Action: get_price("laptop")
Observation: 899.99

Action: calculate_total(12, 899.99)
Observation: 10799.88
```

##### Expected Final Output

```text
Order Availability: Available
Requested Quantity: 12
Available Inventory: 20
Unit Price: $899.99
Total Price: $10,799.88
Projected Remaining Inventory: 8
```

##### Workflow

```mermaid
graph TD
    A[User Prompt] --> B[Llama Model]
    B --> C{Tool Required?}
    C -->|Yes| D[Generate Tool Call]
    D --> E[Execute Python Function]
    E --> F[Return Tool Observation]
    F --> B
    C -->|No| G[Final Response]
```

The application must register tools, execute the
selected functions, and return actual observations.

Providing a function description in the prompt does not
automatically enable function execution.


#### 5.12 Comparison of Native Chat Templates

| Model | Native Chat Format |
|-------|--------------------|
| Llama 1 Base | Text completion |
| Alpaca | Instruction / Input / Response |
| Llama 2 Chat | `[INST]` and `[/INST]` |
| Llama 3 Instruct | Role headers and end-of-turn tokens |
| Llama 3.1 Instruct | Llama 3-style headers with tool-related extensions |
| Llama 3.2 Instruct | Related Llama 3-style templates |
| Llama 3.3 Instruct | Related Llama 3-style templates |
| Llama 4 Instruct | Updated role headers and multimodal tokens |

Always inspect the chat template associated with
the exact checkpoint being deployed.


#### 5.13 Automatically Applying Chat Templates

Instead of manually constructing model-specific
special tokens, developers can use Hugging Face
Transformers to format messages automatically.

```python
from transformers import AutoTokenizer

model_name = "meta-llama/Llama-3.2-1B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_name)

messages = [
    {
        "role": "system",
        "content": "You are a senior Python software engineer."
    },
    {
        "role": "user",
        "content": "Explain how a hash table works."
    }
]

formatted_prompt = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)

print(formatted_prompt)
```

Possible formatted prompt:

```text
<|begin_of_text|><|start_header_id|>system<|end_header_id|>

You are a senior Python software engineer.<|eot_id|><|start_header_id|>user<|end_header_id|>

Explain how a hash table works.<|eot_id|><|start_header_id|>assistant<|end_header_id|>

```

The exact serialized output depends on the tokenizer's
chat template and may contain additional metadata.

Developers can inspect the original template using:

```python
print(tokenizer.chat_template)
```

##### Important Parameters

| Parameter | Purpose |
|-----------|---------|
| `messages` | List of conversation messages |
| `tokenize=False` | Return the formatted prompt as text |
| `tokenize=True` | Return tokenized model inputs |
| `add_generation_prompt=True` | Mark the start of the next assistant response when supported |
| `return_tensors="pt"` | Return PyTorch tensors |

When tokenizing a previously formatted prompt manually,
avoid adding duplicate special tokens.


#### 5.14 Local Inference Example

The following example demonstrates prompt engineering
using a locally loaded Llama instruction-tuned model.

```python
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

model_name = "meta-llama/Llama-3.2-1B-Instruct"

device = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = AutoTokenizer.from_pretrained(model_name)

model = AutoModelForCausalLM.from_pretrained(
    model_name
).to(device)

model.eval()

messages = [
    {
        "role": "system",
        "content": """
You are a senior machine learning engineer.

Requirements:
- Explain technical concepts clearly.
- Provide practical examples.
- Keep responses concise.
"""
    },
    {
        "role": "user",
        "content": """
Explain the difference between RAG and fine-tuning.
Compare their advantages and limitations.
"""
    }
]

inputs = tokenizer.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    return_dict=True,
    return_tensors="pt"
).to(device)

with torch.inference_mode():
    outputs = model.generate(
        **inputs,
        max_new_tokens=300,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id
    )

generated_tokens = outputs[
    0, inputs["input_ids"].shape[-1]:
]

response = tokenizer.decode(
    generated_tokens,
    skip_special_tokens=True
)

print(response)
```

##### Prerequisites

- A compatible version of PyTorch.
- A recent version of Hugging Face Transformers
  supporting the selected model and chat-template options.
- Sufficient system memory or GPU memory.
- Hugging Face account authentication when required.
- Accepted model license and approved access when required.

##### Important Parameters

| Parameter | Purpose |
|-----------|---------|
| `max_new_tokens` | Limits the number of newly generated tokens |
| `do_sample=False` | Uses greedy decoding rather than random sampling |
| `temperature` | Controls sampling randomness when sampling is enabled |
| `top_p` | Controls nucleus sampling |
| `top_k` | Restricts sampling to the most likely candidate tokens |
| `skip_special_tokens=True` | Removes special control tokens from decoded text |


#### 5.15 Prompt Engineering Pipeline

```mermaid
graph TD
    A[System Prompt] --> D[Message List]
    B[User Prompt] --> D
    C[Conversation History] --> D

    D --> E[Apply Model Chat Template]
    E --> F[Formatted Prompt]
    F --> G[Tokenizer]
    G --> H[Input Token IDs]

    H --> I[Llama Model]
    I --> J[Autoregressive Generation]
    J --> K[Generated Token IDs]
    K --> L[Decode Tokens]
    L --> M[Final Response]
```

This pipeline demonstrates three separate concepts:

1. Prompt Engineering defines the instructions, context,
   examples, and output requirements.

2. Chat Templating serializes conversational messages
   into the format expected by a specific model.

3. Tokenization converts the formatted input into
   token IDs that can be processed by the neural network.


#### 5.16 Best Practices for Llama Prompting

- Select an instruction-tuned model for conversational tasks.
- Use the official chat template of the selected checkpoint.
- Separate system instructions from user input.
- Provide clear and unambiguous requirements.
- Use few-shot examples when necessary.
- Provide relevant external context for factual tasks.
- Specify output formats explicitly.
- Validate JSON and other structured responses.
- Configure decoding parameters appropriately.
- Avoid duplicating special tokens.
- Use multimodal processors for image-based inputs.
- Register actual tools for function calling.
- Evaluate prompt performance using representative test cases.
- Keep track of the exact model version for reproducibility.


#### 5.17 Limitations

- Smaller models may struggle with complex instructions.
- Incorrect chat formatting can negatively affect output quality.
- Instruction following varies across different checkpoints.
- Long-context support does not guarantee accurate retrieval.
- Structured output prompting does not guarantee valid JSON.
- Local inference requires sufficient computational resources.
- Multimodal capabilities depend on the selected model.
- Model-generated tool calls require external execution.
- Prompt engineering cannot completely eliminate hallucinations.
- Model usage and redistribution are subject to license terms.

### 6. DeepSeek-V3 (DeepSeek)

#### Prompt style
- Direct and instruction-driven
- Clearly defined tasks and constraints
- Suitable for programming, mathematical tasks, and general Q&A
- Supports structured output and few-shot prompting

#### Recommended structure

```text
Role:
<role description>

Task:
<clear task description>

Input:
<input data>

Requirements:
- <requirement 1>
- <requirement 2>

Output format:
<expected output format>
```

#### Example

```text
Role:
You are an experienced C++ developer.

Task:
Optimize the provided algorithm.

Requirements:
- Minimize time complexity.
- Explain the algorithm.
- Analyze time and space complexity.

Input:
<source code>

Output:
Optimized C++ code and complexity analysis.
```


### 7. DeepSeek-R1 (DeepSeek)

#### Prompt style
- Reasoning-oriented
- Suitable for mathematics, coding, and logical problems
- Direct and unambiguous instructions
- Start with zero-shot prompting
- Clearly specify the expected final answer
- Avoid unnecessary instructions that prescribe every reasoning step

#### Recommended structure

```text
Problem:
<problem description>

Given:
<available information>

Constraints:
<problem constraints>

Goal:
<expected result>

Output:
<final answer and verifiable explanation>
```

#### Example

```text
Problem:
Find the longest increasing subsequence of an array.

Given:
[10, 9, 2, 5, 3, 7, 101, 18]

Constraints:
- Time complexity must be O(n log n).
- Use Python.

Output:
- Algorithm explanation
- Implementation
- Time and space complexity
- Final result
```


### 8. Mistral / Mixtral (Mistral AI)

#### Prompt style
- Concise and structured
- Instruction-oriented
- Clearly separates tasks from input data
- Benefits from explicit output requirements
- Chat formatting depends on the model version

#### Recommended structure

```text
Task:
<task description>

Input:
<input data>

Constraints:
- <constraint 1>
- <constraint 2>

Expected output:
<output format>
```

#### Native chat template (Mistral-7B-Instruct-v0.1)

```text
<s>[INST]
<instruction>

<input data>
[/INST]
```

#### Example

```text
<s>[INST]
Summarize the following article in three bullet points.

Requirements:
- Preserve factual information.
- Avoid personal opinions.
- Keep each bullet point under 30 words.

Article:
<article content>
[/INST]
```


### 9. Qwen / Qwen2.5 / Qwen3 (Alibaba)

#### Prompt style
- Structured instructions
- Suitable for multilingual tasks
- Supports coding and mathematical reasoning
- Supports few-shot examples
- Some variants provide dedicated thinking modes

#### Recommended structure

```text
Role:
<role description>

Objective:
<task objective>

Context:
<background information>

Input:
<input data>

Requirements:
- <requirement 1>
- <requirement 2>

Output format:
<format>

Language:
<target language>
```

#### Native chat template (Qwen2-Instruct)

```text
<|im_start|>system
<system instruction><|im_end|>
<|im_start|>user
<user instruction><|im_end|>
<|im_start|>assistant
```

#### Example

```text
Role:
You are a multilingual technical translator.

Task:
Translate the following software documentation into Chinese.

Requirements:
- Preserve technical terminology.
- Preserve Markdown formatting.
- Do not translate source code.
- Maintain the original meaning.

Input:
<documentation>
```


### 10. Gemma / Gemma-2 / Gemma-3 (Google)

#### Prompt style
- Clear and concise instructions
- Explicit task descriptions
- Clearly separated examples and input data
- Avoid unsupported assumptions
- Suitable for lightweight and locally deployed applications

#### Recommended structure

```text
Instruction:
<task description>

Context:
<background information>

Example:
<optional demonstration>

Input:
<input data>

Expected response:
<output requirements>
```

#### Native chat template (Gemma-2-IT)

```text
<start_of_turn>user
<instruction>

<input data><end_of_turn>
<start_of_turn>model
```

#### Example

```text
Instruction:
Classify the following customer feedback.

Categories:
- Positive
- Negative
- Neutral

Input:
"The delivery was fast, but the product was damaged."

Expected response:
Return exactly one category.
```


### 11. Phi-3 / Phi-4 (Microsoft)

#### Prompt style
- Direct and task-specific
- Suitable for small-model deployments
- Explicit constraints and well-defined instructions
- Benefits from carefully selected examples
- Avoid unnecessarily complicated prompts

#### Recommended structure

```text
Task:
<task description>

Input:
<input data>

Rules:
- <rule 1>
- <rule 2>

Example:
Input: <example input>
Output: <example output>

Response:
<expected output format>
```

#### Native chat template (Phi-3-Instruct)

```text
<|system|>
<system instruction><|end|>
<|user|>
<user instruction><|end|>
<|assistant|>
```

#### Example

```text
Task:
Extract information from a customer support ticket.

Required fields:
- Customer ID
- Product name
- Issue category

Input:
<customer support ticket>

Output:
Return valid JSON.
```


### 12. Grok (xAI)

#### Prompt style
- Direct and conversational
- Task-oriented instructions
- Explicit factual requirements
- Can use external tools when supported by the application

#### Recommended structure

```text
Task:
<task description>

Context:
<background information>

Requirements:
- <requirement 1>
- <requirement 2>

Tools:
<available tools, if any>

Output:
<expected response format>
```

#### Example

```text
Task:
Analyze recent developments in artificial intelligence.

Requirements:
- Separate established facts from opinions.
- Include publication dates.
- Cite reliable sources.
- Identify contradictory information.

Use web search if available.

Output:
Structured technical summary.
```


### 13. Command R / Command R+ (Cohere)

#### Prompt style
- Retrieval-oriented
- Suitable for enterprise RAG applications
- Document-grounded question answering
- Explicit citation requirements
- Supports tool-assisted workflows in compatible deployments

#### Recommended structure

```text
Task:
Answer the user's question using the provided documents.

Documents:
<retrieved documents>

Question:
<user question>

Requirements:
- Use only the supplied documents.
- Cite supporting document IDs.
- Do not invent missing information.
- State when evidence is insufficient.

Output:
Answer:
<answer>

Sources:
<document IDs>
```

#### Example

```text
Documents:

[Document 1]
The company offers a 30-day return policy.

[Document 2]
Opened products are eligible for a 50% refund.

Question:
Can an opened product be returned after 15 days?

Requirements:
Answer using only the supplied documents.
Cite the relevant document IDs.
```

#### Expected output

```text
Answer:
Yes. The product is within the 30-day return period
and is eligible for a 50% refund.

Sources:
Document 1, Document 2.
```


### 14. GPT-2 (OpenAI)

#### Prompt style
- Text-completion-oriented
- Base GPT-2 is not instruction-tuned
- Strongly dependent on demonstrated text patterns
- Few-shot examples can establish the desired format
- Prompts should encourage continuation of existing patterns

#### Recommended structure

```text
Q: <example question 1>
A: <example answer 1>

Q: <example question 2>
A: <example answer 2>

Q: <new question>
A:
```

#### Example

```text
English: Hello
French: Bonjour

English: Good morning
French: Bonjour

English: Thank you
French:
```

#### Explanation

Unlike modern instruction-tuned chat models, base GPT-2
primarily performs autoregressive text completion.

Instead of explicitly understanding an instruction such
as "Translate this sentence," demonstrations can establish
a text pattern that the model attempts to continue.

For fine-tuned GPT-2 models, inference prompts should
generally match the formatting used during fine-tuning.


### 15. Zephyr (Hugging Face H4)

#### Prompt style
- Conversational instructions
- Explicit separation of message roles
- Suitable for assistant-style tasks
- Uses model-specific chat control tokens

#### Recommended structure

```text
<|system|>
<system instruction></s>
<|user|>
<user instruction></s>
<|assistant|>
```

#### Example

```text
<|system|>
You are a computer science tutor.
Explain concepts using concise examples.</s>
<|user|>
What is the difference between a stack and a queue?</s>
<|assistant|>
```


### 16. T5 / FLAN-T5 (Google)

#### Prompt style
- Text-to-text transformation
- Task-specific prefixes for original T5
- Natural-language instructions for FLAN-T5
- Suitable for translation, summarization, and classification
- Does not require a conversational format

#### Recommended structure (T5)

```text
<task prefix>: <input text>
```

#### Summarization example

```text
summarize: <document content>
```

#### Translation example

```text
translate English to German: How are you?
```

#### Recommended structure (FLAN-T5)

```text
<instruction>

<input data>
```

#### Example

```text
Determine whether the following sentence expresses
positive or negative sentiment.

Sentence: The product works perfectly.

Answer:
```


### 17. BERT / RoBERTa (Encoder-Based Models)

#### Prompt style
- Not general-purpose generative chat models
- Suitable for masked language modeling
- Suitable for classification and information extraction
- Task-specific models typically require task-specific heads

#### Recommended structure (BERT masked language modeling)

```text
<sentence containing [MASK]>
```

#### Example

```text
The capital of France is [MASK].
```

#### Expected prediction

```text
Paris
```

#### Recommended structure (RoBERTa masked language modeling)

```text
The capital of France is <mask>.
```

#### Explanation

Unlike autoregressive models such as GPT, BERT uses
bidirectional context to predict masked tokens.

BERT and RoBERTa do not normally generate arbitrary
long-form responses from natural-language instructions.
Their input format depends on the specific task and
fine-tuned checkpoint.

## How Prompt Engineering Works
### 1. Create an Adequate Prompt
- This first step focuses on designing a clear, effective initial prompt — the foundation of all subsequent refinement.
- **Key Elements of a Good Prompt**:
    1. **Clarity Is Key**
        - A prompt must be clear, specific, and unambiguous.
        - Avoid vague instructions or industry jargon that the model may misinterpret.
        - Example:
            - ❌ “Tell me about marketing.”
            - ✅ “Explain three marketing strategies that increase customer engagement for online startups.”
    2. **Try Role-Playing**
        - Assigning the model a role gives it contextual grounding.
        - Example: 
            - You are a data analyst. Summarize the key insights from this dataset.
    3. **Use Constraints**
        - Adding boundaries (e.g., word count, tone, structure) helps the model stay focused.
        - Example:
            - Describe the Eiffel Tower in **three sentences** using a **neutral tone**.
        - Constraints prevent overly long or off-topic responses.
    4. **Avoid Leading Questions**
        - A leading question biases the AI’s answer.
        - Example:
            - ❌ “Why is renewable energy the best option for the planet?”
            - ✅ “Compare the pros and cons of renewable energy versus fossil fuels.”
        - Neutral phrasing ensures **balanced and objective outputs**.
- **Why This Step Matters**
    - Creating an adequate prompt sets the stage for controlled experimentation.
    - If your initial prompt is vague, every later step will produce inconsistent results.
    - Thus, clarity, constraints, and neutrality are foundational pillars of prompt design.

### 2. Iterate and Evaluate
- This is the **core process** of prompt engineering — an iterative loop where the engineer tests, analyzes, and adjusts prompts repeatedly until the model’s outputs are satisfactory.
- **Typical Workflow**
    1. **Draft the Initial Prompt**
        - Start with your best-guess version of the instruction.
        - Example:
            - Summarize the following article about AI in 100 words.
    2. **Test the Prompt**
        - Run it through the AI and observe how it responds.
        - Note whether it meets the task requirements.
    3. **Evaluate the Output**
        - Ask:
            - Is it accurate?
            - Does it capture all key points?
            - Is the tone appropriate?
            - Does it follow the requested structure?
    4. **Refine the Prompt**
        - Adjust based on the previous output’s weaknesses.
        - Example:
            - Add more context: “Focus on ethical implications.”
            - Add structure: “List the findings in bullet points.”
            - Add tone guidance: “Use a formal, academic tone.”
    5. **Repeat**
        - Keep refining → testing → evaluating until output quality stabilizes.

- **Example Iterative Cycle**

| **Iteration** | **Prompt Version**                                                         | **Key Improvement**                     |
| ------------- | -------------------------------------------------------------------------- | --------------------------------------- |
| 1             | “Summarize the article.”                                                   | Too general — AI gives long paragraph   |
| 2             | “Summarize in 3 bullet points.”                                            | More focused, still misses key insights |
| 3             | “Summarize in 3 bullet points focusing on causes, effects, and solutions.” | Balanced and accurate — final prompt ✅ |

### 3. Calibrate and Fine-Tune
- This step goes beyond prompt writing and enters the **advanced optimization** level.
    - **Calibration**
        - Calibrating involves tuning the model’s parameters (e.g., temperature, max tokens, or top-p sampling) to control output behavior:
            - **Temperature** = 0.2 → precise, deterministic responses.
            - **Temperature** = 1.0 → more creative, diverse responses.

### **Summary: The Lifecycle of Prompt Engineering**
| Phase                            | Focus                            | Goal                                     |
| -------------------------------- | -------------------------------- | ---------------------------------------- |
| **1. Create an Adequate Prompt** | Clarity, constraints, neutrality | Ensure precise, unbiased instruction     |
| **2. Iterate and Evaluate**      | Testing and refinement loop      | Improve prompt until desired quality     |
| **3. Calibrate and Fine-Tune**   | Model-level optimization         | Enhance model consistency and domain fit |

## Prompt Engineer Responsibilities
### **Craft Effective Prompts**
- Develop precise and contextually appropriate prompts to elicit the desired responses from AI models.
- This is the **primary role** of a prompt engineer — designing inputs (prompts) that guide an AI model to generate useful and accurate outputs.
    - The goal is to **translate human intent into clear, structured instructions** the AI can understand.
    - Effective prompts consider **context**, **tone**, **format**, and constraints (e.g., length limits or reasoning style).
    - A prompt engineer tests various phrasing patterns (“Explain simply” vs “Summarize concisely”) to find what works best for a given model.
- **Example:**
    - A vague prompt: “Tell me about AI.”
    - An effective prompt: “Explain artificial intelligence in 3 bullet points, focusing on its applications in healthcare.”

### Test AI Behavior
- Analyze how models respond to different prompts, identifying patterns, biases, or inconsistencies in the generated outputs.
- This involves **systematic experimentation**:
    - Testing how the AI reacts to changes in tone, context, or detail.
    - Detecting **biases** (e.g., gender, race, or cultural bias).
    - Observing when the model produces **inconsistent** or **incorrect** results.
### Refine and Optimize Prompts
- Continuously improve prompts through iterative testing to enhance the accuracy and reliability of model responses.
- Prompt engineering is an **iterative process** — similar to debugging code.
    - Refine wording and structure to remove ambiguity.
    - Add context or examples to improve consistency.
    - Use **quantitative metrics** (like accuracy or coherence) and **qualitative evaluation** (human review) to track improvements.
### Perform A/B Testing
- Compare the effectiveness of different prompts and refine them based on user feedback and performance metrics.
- A/B testing means **comparing multiple versions** of a prompt to see which one performs better.
    - Version A and Version B differ slightly (e.g., wording, format, examples).
    - Results are measured using metrics like response quality, factual accuracy, or user preference.
    - The prompt with the better outcome becomes the new baseline.
- **Example**:
    - Prompt A: “Summarize this article in 3 lines.”
    - Prompt B: “Summarize the key insights of this article briefly.”
    - Evaluate which one yields more relevant and precise summaries.
### **Document Prompt Frameworks**
- Create libraries of reusable, optimized prompts for specific use cases or industries.
- Prompt engineers build and maintain **prompt libraries** — repositories of well-tested templates for common tasks.
- These frameworks ensure **consistency** and **efficiency** across projects.
- **Example**:
    - A prompt library may include templates for:
            - Sentiment analysis
            - Code generation
            - Customer support replies
            - Marketing copy
    - This allows teams to reuse proven prompts rather than starting from scratch.
### **Collaborate with Stakeholders**
    - Work with developers, product teams, and clients to align AI-generated outputs with business or project objectives.
### **Fine-Tune AI Models**
- Adjust pre-trained AI models to improve their behavior for specific applications, using tailored prompts during the training process.
- This goes beyond prompt writing. Prompt engineers may also:
    - Work with **machine learning engineers** to fine-tune models using **domain-specific data**.
    - Use **prompt-based fine-tuning** — feeding the model optimized prompt-response pairs to improve its performance on particular tasks.
    - Adjust model parameters or training data to better align with organizational needs.
- **Example**
    - A financial company fine-tunes a model with finance-related prompts to make it better at analyzing stock trends.
### **Ensure Ethical AI Use**
    - Identify and mitigate biases in prompts and outputs to ensure fairness, inclusivity, and adherence to ethical guidelines.
    - Ethical responsibility is central to prompt engineering.
    - Prompt engineers:
        - Detect and correct **biased prompts or responses**
        - Avoid harmful outputs (e.g., hate speech, stereotypes)
        - Implement fairness constraints in prompts
        - Ensure model use complies with **ethical and legal guidelines**
    - **Example**
        - If a model gives discriminatory responses, the engineer adds ethical framing such as:
            - Respond objectively and inclusively, without assuming stereotypes. 
- **Train and Educate Users**
    - Help end-users and teams understand best practices for interacting with AI models effectively.
    - Prompt engineers also act as **educators and consultants**, teaching others how to:
        - Write better prompts
        - Interpret model responses
        - Avoid common pitfalls or misuses of generative AI

## Chain-of-Thought (CoT) Prompting
### Definition:
- **Chain-of-Thought (CoT) prompting** is a technique that improves the reasoning ability of Large Language Models (LLMs) by asking them to explain their reasoning steps before producing the final answer.
- Instead of directly predicting an answer, the model thinks step-by-step, mimicking how humans reason through complex problems.
### Why It Works
- **Human-like reasoning**: It encourages the model to reason explicitly (e.g., “First, compute this → Then that → So the answer is…”).
- **Decomposition**: Breaks complex tasks into smaller logical substeps, reducing errors in multi-step problems.
- **Interpretability**: You can see how the model reached its conclusion.
- **Improved accuracy**: Especially beneficial in arithmetic, logic, and commonsense reasoning tasks.
### 🧩 Example Comparison
- **Without CoT Prompting**
    ```pgsql
    Q: If a banana costs 2 dollars and an apple costs 3 dollars, how much do 3 bananas and 2 apples cost?

    A: 10

    ```
    - The model explicitly reasons through the problem and produces the correct answer.
- **With CoT Prompting**
    - 
```pgsql
Q: If a banana costs 2 dollars and an apple costs 3 dollars, how much do 3 bananas and 2 apples cost?
Let's think step by step.
A: A banana costs 2 dollars. 3 bananas = 3 × 2 = 6 dollars.
An apple costs 3 dollars. 2 apples = 2 × 3 = 6 dollars.
Total = 6 + 6 = 12 dollars.
Answer: 12

```
### Variants of CoT Prompting
1. **Zero-Shot CoT**
    - Add “Let’s think step by step” directly to the user prompt — no examples needed.
    ```python
    Q: Tom has twice as many apples as Sarah. Sarah has 3 apples. How many does Tom have?
    A: Let’s think step by step.

    ```
2. **Few-Shot CoT**
    - Provide **example reasoning traces** before asking the main question. This helps the model learn how to reason.
    ```python
    examples = """
    Q: If 2 + 2 = ?
    A: Let's think step by step. 2 + 2 = 4.

    Q: If a pen costs $3 and you buy 5 pens, how much total?
    A: Let's think step by step. 3 * 5 = 15. Answer: $15.
    """

    ```

## Interview Questions

### How do you evaluate the effectiveness of a prompt?
#### 1. Output Quality
- “Assessing the relevance, coherence, and accuracy of the model’s responses.”
- **What It Means**:
    - Output quality refers to the direct effectiveness of a prompt — does it generate a response that meets your goals?
    - When evaluating prompt quality, you look at:
        - **Relevance**: Does the output actually answer the question or solve the task?
        - **Coherence**: Is the response logically structured and easy to follow?
        - **Accuracy**: Are the facts correct, or is the model hallucinating (inventing details)?
    - Example:
        - Prompt A: “Summarize the following article.”
        - Prompt B: “Summarize the following article in three bullet points focusing on the causes, effects, and solutions.”
    - Prompt A may yield a vague summary.
    - Prompt B improves **relevance** (focusing on key aspects) and coherence (structured output).
    - **Goal**: Output should be precise, contextually correct, and readable.
#### 2. Consistency
- “Checking if the model consistently produces high-quality outputs across different inputs.”
- **What It Means**:
    - A good prompt should produce **reliable results** — not random or unstable answers — even if the inputs vary slightly.
- **Why It Matters**:
    - LLMs are **probabilistic** models — they can produce slightly different outputs even with similar queries.
    - A consistent prompt minimizes randomness and ensures **predictable output structure and quality**.
    
#### 3. Task-Specific Metrics
- “Using task-specific evaluation metrics, such as BLEU for translation or ROUGE for summarization, to measure performance.”
- What It Means:
    - For tasks like **translation**, **summarization**, or **classification**, researchers use **quantitative metrics** that compare AI output against a reference (gold-standard answer).
    
| **Task Type**                      | **Common Metric**                                         | What It Measures                                         |
| ---------------------------------- | --------------------------------------------------------- | -------------------------------------------------------- |
| **Translation**                    | BLEU (Bilingual Evaluation Understudy)                    | How closely the output matches a reference translation.  |
| **Summarization**                  | ROUGE (Recall-Oriented Understudy for Gisting Evaluation) | How many words/phrases overlap with a reference summary. |
| **Question Answering / Retrieval** | F1, Precision, Recall                                     | Accuracy of extracted or matched answers.                |
| **Text Generation**                | Perplexity                                                | How confident and fluent the model’s predictions are.    |

- Example:
    - If your prompt generates a summary, you can compare it to a human-written one using the ROUGE score — higher overlap = better prompt performance.

#### 4. Human Evaluation
- “Involving human reviewers to provide qualitative feedback on the model’s outputs.”
- **What It Means**:
    - Humans assess **subjective dimensions** like tone, readability, creativity, or persuasiveness — things metrics can’t fully capture.
- Human Evaluators Look For:
    - **Clarity**: Is it understandable and well-written?
    - **Usefulness**: Does it provide actionable or meaningful information?
    - **Bias / Fairness**: Is the answer neutral and ethical?
    - **Creativity / Engagement**: For creative tasks, does it feel original and natural?

#### 5. A/B Testing
- “Comparing different prompts to determine which one yields better performance.”
##### What this means
- A/B testing is **comparative evaluation**.
1. Create two (or more) prompt versions
2. Run them on the same inputs
3. Compare outputs using:
    - Quantitative metrics
    - Human ratings
    - Business KPIs (click-through, satisfaction, time saved)
##### Example
- Prompt A: “Summarize this article.”
- Prompt B: “Summarize this article in 3 concise bullet points focusing on key insights.”
- You evaluate:
    - Accuracy
    - Readability
    - User preference
    - Consistency
- The better-performing prompt becomes the new baseline.
#### Summary Table

| Evaluation Aspect    | Type         | What It Checks               | Example Metric         |
| -------------------- | ------------ | ---------------------------- | ---------------------- |
| **Output Quality**   | Qualitative  | Accuracy, relevance, fluency | Manual inspection      |
| **Consistency**      | Quantitative | Stability across variations  | Output variance        |
| **Task Metrics**     | Quantitative | Alignment to human benchmark | BLEU, ROUGE, F1        |
| **Human Evaluation** | Qualitative  | Clarity, usefulness, tone    | Rating scale           |
| **A/B Testing**      | Experimental | Comparative effectiveness    | Win rate, satisfaction |

### What are some strategies for avoiding common pitfalls in prompt design (e.g., leading questions, ambiguous instructions)?
#### 1. Avoid Leading Questions
- “Ensure that prompts do not imply a specific answer, which can bias the model’s response.”
- **What is a Leading Question?**
    - A leading question subtly **pushes the model toward a predetermined conclusion**.
- **Bad (Leading) Prompt**
    - “Why is renewable energy the best solution for climate change?”
- This prompt:
    - Assumes renewable energy is the best solution
    - Encourages one-sided reasoning
    - Biases the output
- **Good (Neutral) Prompt**
    - “What are the advantages and disadvantages of renewable energy compared to fossil fuels in addressing climate change?”
- **Why This Works**
    - Removes assumptions
    - Encourages balanced reasoning
    - Reduces ideological or confirmation bias
- **Key principle**:
    - If a prompt contains an opinion, rephrase it as a comparison or analysis question.

#### 2. Clear and Concise Instructions
- “Provide unambiguous and straightforward instructions to reduce confusion.”
##### The Pitfall
- Ambiguous prompts leave too much interpretation to the model:
    - Unclear task boundaries
    - Undefined output format
    - Vague expectations
- Bad Prompt
    - “Explain AI briefly.”
    - What does briefly mean?
    - Who is the audience?
    - What aspect of AI?
- Good Prompt:
    - “Explain artificial intelligence in **3 sentences**, suitable for a **high school student**, focusing on **real-world applications**.”
- Why This Works:
    - Specifies **length**
    - Specifies **audience**
    - Specifies **focus**
#### 3. Context Provision
- “Include relevant context to help the model understand the task without overloading it.”
- The Pitfall
    - Too little context → vague or incorrect answers
    - Too much context → confusion, dilution, or irrelevant output
- Too Little Context
    - “Summarize this.”
- **Too Much Context**
    - (Several paragraphs of background, unrelated details, multiple conflicting goals…)
    - This overwhelms the model.
- **Balanced Context**
    - “Summarize the following article for a **technical audience**, focusing on **methodology and key findings**.”

#### 4. Iterative Testing
- “Continuously test and refine prompts based on the model’s outputs and performance.”
- **The Pitfall**
    - Assuming the first version of a prompt is optimal.
    - Language models:
        - Respond probabilistically
        - Are sensitive to small wording changes
- **One-and-Done Prompting**
    - Write a prompt once → deploy it → never evaluate again.
- **Iterative Prompt Refinement**:
1. Write initial prompt
2. Test on multiple inputs
3. Evaluate output quality and consistency

### How do you approach iterative prompt refinement to improve LLM performance?
#### 1. Initial Design
- “Start with a basic prompt based on task requirements.”
- **What this means**
    - You begin with a **simple, clear prompt** that captures:
        - The core task
        - The desired output type
        - The minimum necessary constraints
    - At this stage, the goal is **not perfection**, but **clarity**.

#### 2. Testing and Evaluation
- “Assess the prompt's performance using various metrics and obtain feedback.”
- **What this means**
    - You run the prompt on:
        - Multiple inputs
        - Multiple runs (to observe variability)
        - Possibly multiple models
    - Then you evaluate the outputs using:
        - **Output quality** (accuracy, relevance, coherence)
        - **Consistency** (same structure across runs)
        - **Task-specific metrics** (ROUGE, BLEU, similarity scores)
#### 3. Analysis
- “Identify weaknesses or areas for improvement in the prompt.”
- **What this means**
    - You analyze why the prompt failed or underperformed.
    - Common issues include:
        - Ambiguous instructions
        - Missing constraints
        - Overly broad scope
        - Poor output structure
        - Unintended bias or hallucination
- **Example Analysis**:
    - From testing:
        - Output is verbose → needs length constraint
        - Output is unstructured → needs formatting instruction
        - Output misses focus → needs guidance on key points
- **Why this step matters**:
    - This is where prompt engineering becomes engineering, not trial-and-error.
#### 4. Refinement
- “Make adjustments to the prompt to address identified issues.”
- **What this means**
    - You update the prompt to correct the weaknesses you identified.
- **Example Refinement**
    - Original:
        ```text
        Summarize the article.
        ```
    - 
#### 5. Repeat
- “Repeat the testing and refinement process until the desired performance is achieved.”
- **What this means**
    - You loop back to:
        - Test the refined prompt
        - Re-evaluate outputs
        - Identify remaining weaknesses
        - Refine again
    - This continues until:
        - Output quality stabilizes
        - Consistency is acceptable
        - Performance meets production needs

### How does the choice of a tokenizer impact prompt engineering and model performance?
#### 1. First: What a Tokenizer Actually Does
- Before an LLM sees text, it does not read words.
- It sees:
```arduino
text → tokenizer → tokens → embeddings → model

```
#### 2. Why Tokenizers Matter for Prompt Engineering
- Prompt engineering assumes:
    - “The model understands my wording.”
- But in reality:
    - The model understands token sequences.
- So if your prompt is tokenized poorly:
    - Meaning can shift
    - Emphasis changes
    - Costs increase
    - Context window fills faster

#### 3. Types of Tokenizers (And Why They Matter)
- **Word-Based Tokenizers**
    - Example:
    ```arduino
    "transformers are powerful"
    → ["transformers", "are", "powerful"]

    ```
    - Problem:
        - Out-of-vocabulary (OOV) words become unknown
        - Technical terms may fail
    - Rare word:
        ```ardiono
        "electroencephalographically" 
        → [UNK]
        ```
    - That destroys semantic precision.
- **Subword Tokenizers (Most Modern LLMs)**
    - examples
        - BPE (Byte Pair Encoding)
        - SentencePiece
        - WordPiece

    - example
    ```arduino
    electroencephalographically
    → ["electro", "encephalo", "graphically"]

    ```
## What is zero-shot learning, and how does it apply to LLMs?
### 1. What Is Zero-Shot Learning?
- **General Definition**
    - **Zero-shot learning** is the ability of a model to perform a task it has **never been explicitly trained on**, without seeing labeled examples for that task.
- In traditional machine learning:
    - You train a model on **Task A**
    - To do Task B, you usually need:
        - New labeled data
        - Retraining or fine-tuning
- In zero-shot learning:
    - The model performs **Task B immediately**
    - It relies on **prior general knowledge**, not task-specific examples
- Key idea:
    - The model transfers general knowledge to a new task using instructions or context.
### 2. Why Zero-Shot Learning Works for LLMs
- LLMs (like GPT-style models) are trained on:
    - Massive amounts of **diverse text**
    - Many task patterns: explanations, classifications, summaries, translations, instructions
- Because of this, LLMs don’t just learn facts — they learn:
    - How tasks are described in language
    - How outputs are structured
    - How intent maps to responses
- So when you give a prompt like:
    - “Classify the following text as positive or negative”
- The model recognizes:
    - This is a **classification task**
    - What “positive” and “negative” usually mean
    - How to format an answer
### 3. Zero-Shot Learning in LLMs (Prompt-Based)
- In LLMs, **zero-shot learning happens through prompts**.
- Instead of:
    - Fine-tuning the model
    - Providing labeled examples
- You simply:
    - **Describe the task in natural language**
    - Provide the input
    - Let the model infer what to do
- This is why zero-shot learning and prompt engineering are tightly connected.
### 4. How Zero-Shot Learning Applies to LLMs (From the Image)
#### Example 1: Zero-Shot Text Classification
- **Task**
    - Classify text into categories **without training a classifier**.
- **Prompt (Zero-Shot)**
```text
Classify the following text as Positive, Neutral, or Negative:

"I love how easy this app is to use."

```
- **What the model does**
    - Recognizes this as a **sentiment classification task**
    - Uses its understanding of sentiment words (“love”, “easy”)

### 5. Zero-Shot vs Few-Shot vs Fine-Tuning
| **Approach**    | Examples Provided? | Model Retrained? | When Used                      |
| --------------- | ------------------ | ---------------- | ------------------------------ |
| **Zero-shot**   | ❌ None             | ❌ No             | Fast, flexible tasks           |
| **Few-shot**    | ✅ A few            | ❌ No             | Improve reliability            |
| **Fine-tuning** | ✅ Many             | ✅ Yes            | Specialized, high-stakes tasks |

### 6. Why Zero-Shot Learning Is Powerful
- No labeled data required
- No retraining cost
- Extremely flexible
- Rapid prototyping
- Works across many tasks

### 7. Limitations of Zero-Shot Learning
- Lower accuracy for domain-specific tasks
- Sensitive to prompt wording
- May struggle with subtle distinctions
- Less reliable than fine-tuned models for high-stakes use

### 8. How Prompt Engineering Improves Zero-Shot Performance
- Because zero-shot relies entirely on prompts, **prompt quality matters a lot**.


## Explain the concept of "few-shot learning" in LLMs and its advantages.
### 1. What is Few-Shot Learning in LLMs?
- **Definition**
    - **Few-shot learning** in large language models (LLMs) refers to the ability of a model to perform a new task after being shown only a small number of examples (shots) directly in the prompt.
- Instead of:
    - Training the model on thousands of labeled examples
    - Or relying purely on instructions (zero-shot)
### 2. How Few-Shot Learning Works in LLMs
- LLMs are pre-trained on massive corpora that include:
    - Question–answer patterns
    - Explanations
    - Lists
    - Translations
    - Classifications
- When you provide examples in a prompt, the model:
1. Recognizes the **task type**
2. Infers the **mapping between inputs and outputs**
3. Generalizes that pattern to the new input
- This is often called **in-context learning**.
- **Example: Few-Shot Sentiment Classification**
```text
Text: "I love this product!" → Sentiment: Positive
Text: "This was a waste of money." → Sentiment: Negative

Text: "The service was okay, nothing special." → Sentiment:

```
### 3. Few-Shot vs Zero-Shot vs Fine-Tuning
| **Approach**    |**Examples Given** | Model Retrained | Use Case                       |
| --------------- | ------------------| --------------- | ------------------------------ |
| **Zero-shot**   | ❌ None          | ❌ No            | Fast, general tasks            |
| **Few-shot**    | ✅ Few           | ❌ No            | Improve accuracy & consistency |
| **Fine-tuning** | ✅ Many          | ✅ Yes           | High-stakes or domain-specific |

- Few-shot learning sits in the **middle ground**:
    - More reliable than zero-shot
    - Much cheaper and faster than fine-tuning

### 4. Why Few-Shot Learning Is Effective for LLMs
- LLMs are especially good at few-shot learning because:
    - They have **strong pattern recognition**
    - They understand **natural language instructions**
    - They can extrapolate from limited context

### 5. Advantages of Few-Shot Learning (From the Question)
#### 1. Reduced Data Requirements
- Traditional ML models require:
    - Large labeled datasets
    - Costly data collection and annotation
- Few-shot learning:
    - Requires only a **handful of examples**
    - Works even when labeled data is scarce
- **📌 Why this matters**:
    - Many real-world problems don’t have large datasets — few-shot learning makes AI usable in those scenarios.

#### 2. Increased Flexibility
- Few-shot learning allows LLMs to:
    - Adapt to **new tasks on the fly**
    - Handle multiple task types with the same model
    - Avoid task-specific retraining
- Example:
    - One prompt → summarization
    - Another prompt → classification
    - Another prompt → formatting or transformation
#### 3. Cost Efficiency
- Few-shot learning avoids:
    - Model retraining
    - Long training times
    - Heavy computational costs
- This leads to:
    - Lower infrastructure costs
    - Faster deployment
    - Reduced engineering overhead
- 📌 Why this matters:
    - It’s cheaper and faster to iterate prompts than to fine-tune models.
### 6. When Few-Shot Learning Is Better Than Zero-Shot
- Zero-shot learning relies only on instructions, which can lead to:
    - Ambiguity
    - Inconsistent output formatting
    - Lower accuracy for complex tasks

- Few-shot learning helps when:
    - Output format matters
    - Task boundaries are subtle
    - You want consistent structure

- Example:
    - Zero-shot: “Classify this text”
    - Few-shot: Shows exactly how classification should look

### 7. Limitations of Few-Shot Learning
- Despite its strengths, few-shot learning has limitations:
    - Consumes **context window space**
    - Example quality strongly affects results
    - Still less reliable than fine-tuning for critical tasks
    - Not persistent (examples must be included every time)
- This is why prompt selection and ordering matter.

### 8. Best Practices for Few-Shot Prompting
- Use **clear, representative examples**
- Keep examples **consistent in format**
- Place examples **before** the query
- Avoid contradictory or noisy examples
- Use the minimum number of examples needed

### 9. Interview-Ready Summary
- Few-shot learning in LLMs refers to the model’s ability to perform new tasks by learning from a small number of examples provided directly in the prompt. By leveraging extensive pre-trained knowledge, the model generalizes task patterns without retraining. The main advantages include reduced data requirements, increased flexibility across tasks, and cost efficiency compared to fine-tuning, while offering better reliability than zero-shot learning.

## Some Common Examples of Prompt Engineering
### 1. Zero-Shot Prompting

#### Definition
**Zero-Shot Prompting** is a technique where the LLM is asked to perform a task without being provided with any examples or demonstrations.

The model relies entirely on the knowledge and capabilities acquired during pre-training and subsequent training.

#### How It Works
1. Provide a clear task description.
2. Specify any necessary instructions or constraints.
3. Let the model generate a response without examples.

#### Example

**Prompt:**

```text
Classify the sentiment of the following sentence as
Positive, Negative, or Neutral.

Sentence: "The product is amazing!"
```

**Output:**

```text
Positive
```

#### Advantages
- Simple and easy to implement.
- Requires no demonstration examples.
- Low input token consumption.
- Suitable for straightforward tasks.

#### Disadvantages
- May struggle with complex or unfamiliar tasks.
- Output format may be inconsistent.
- Performance depends heavily on instruction clarity.

#### Common Applications
- Text summarization.
- Translation.
- Sentiment classification.
- General question answering.


### 2. One-Shot Prompting

#### Definition
**One-Shot Prompting** is a technique where a single example is provided within the prompt to demonstrate the expected behavior, reasoning pattern, or output format.

#### How It Works
1. Define the task.
2. Provide one input-output example.
3. Provide a new input.
4. Let the model follow the demonstrated pattern.

#### Example

**Prompt:**

```text
Translate English into French.

English: Hello
French: Bonjour

English: Thank you
French:
```

**Output:**

```text
Merci
```

#### Advantages
- Provides more guidance than zero-shot prompting.
- Requires relatively few additional tokens.
- Can improve output format consistency.
- Easy to implement.

#### Disadvantages
- A single example may not represent all possible cases.
- Poorly selected examples may negatively affect performance.
- May not provide enough guidance for complex tasks.

#### Common Applications
- Translation.
- Text classification.
- Data extraction.
- Output formatting.


### 3. Few-Shot Prompting

#### Definition
**Few-Shot Prompting** is a technique where multiple examples are provided within the prompt to help the LLM recognize patterns and perform a specific task.

It is a common form of **In-Context Learning (ICL)**, where the model adapts its behavior based on the examples provided in its context without updating its parameters.

#### How It Works
1. Define the task.
2. Provide multiple input-output examples.
3. Provide a new input.
4. Let the model infer the pattern from the examples.
5. Generate an output following the demonstrated pattern.

#### Example

**Prompt:**

```text
Classify the sentiment of each sentence.

"I love this product." -> Positive
"This is terrible." -> Negative
"The package arrived today." -> Neutral

"The service was excellent." ->
```

**Output:**

```text
Positive
```

#### Workflow

```mermaid
graph TD
    A[Task Instructions] --> E[Construct Prompt]
    B[Example 1] --> E
    C[Example 2] --> E
    D[Example 3] --> E
    F[New Input] --> E
    E --> G[LLM]
    G --> H[Final Output]
```

#### Advantages
- Can improve task accuracy and consistency.
- Helps the model understand expected output patterns.
- Supports task adaptation without additional training.
- Useful for tasks requiring specialized formats.

#### Disadvantages
- Increases input token consumption.
- Examples must be carefully selected.
- Performance may be sensitive to example order.
- Too many examples may consume the available context window.
- Biased examples may introduce biased outputs.

#### Common Applications
- Sentiment classification.
- Named Entity Recognition (NER).
- Information extraction.
- Text generation.
- Domain-specific question answering.


### 4. Chain-of-Thought Prompting (CoT)

#### Definition
**Chain-of-Thought (CoT) Prompting** is a technique that encourages an LLM to solve a complex problem through intermediate reasoning steps rather than immediately generating a final answer.

It is particularly useful for tasks requiring mathematical, logical, or multi-step reasoning.

#### How It Works
1. Provide a problem to the LLM.
2. Encourage the model to break the problem into intermediate steps.
3. Generate intermediate calculations or reasoning.
4. Produce the final answer.

#### Example

**Prompt:**

```text
A store has 50 apples.
It sells 20 apples and receives 15 more.

How many apples remain?

Show the calculation step by step.
```

**Output:**

```text
Initial quantity: 50
After selling: 50 - 20 = 30
After receiving: 30 + 15 = 45

Final Answer: 45
```

#### Workflow

```mermaid
graph TD
    A[Input Question] --> B[Intermediate Step 1]
    B --> C[Intermediate Step 2]
    C --> D[Intermediate Step 3]
    D --> E[Final Answer]
```

#### Types of Chain-of-Thought Prompting

##### Zero-Shot CoT

Encourage step-by-step reasoning without providing examples.

```text
Solve the following problem step by step.
```

##### Few-Shot CoT

Provide multiple examples containing intermediate reasoning
steps and final answers.

```text
Question: John has 5 apples and buys 3 more.

Calculation: 5 + 3 = 8
Answer: 8

Question: Alice has 12 apples and gives away 4.

Calculation:
Answer:
```

#### Advantages
- Can improve performance on complex reasoning tasks.
- Breaks complicated problems into smaller steps.
- Makes intermediate calculations easier to verify.
- Can help identify logical errors.

#### Disadvantages
- May increase output token consumption.
- May increase inference time.
- Intermediate reasoning can still contain errors.
- Generated explanations do not necessarily reflect the
  model's actual internal reasoning.
- May be unnecessary for simple tasks.

#### Common Applications
- Mathematical problem-solving.
- Logical reasoning.
- Algorithm design.
- Multi-step question answering.
- Complex problem-solving.


### 5. Role-Based Prompting

#### Definition
**Role-Based Prompting** is a technique where the LLM is assigned a specific role, persona, or professional perspective to guide its response.

The assigned role influences the model's tone, vocabulary,
perspective, and level of technical detail.

#### How It Works
1. Assign a specific role to the LLM.
2. Define its responsibilities or expected behavior.
3. Provide the task or question.
4. Generate a response consistent with the assigned role.

#### Example

**Prompt:**

```text
You are a senior software engineer specializing in
Python and machine learning.

Review the following code and identify:

1. Potential performance issues.
2. Memory management problems.
3. Code readability issues.
4. Possible optimizations.

Provide explanations and improved code where necessary.
```

#### Implementation Example (LangChain)

```python
from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a senior software engineer."),
    ("human", "Review the following code:\n{code}")
])
```

#### Advantages
- Controls the tone and style of responses.
- Helps generate domain-specific explanations.
- Improves consistency across multiple interactions.
- Allows developers to define specialized assistant behavior.

#### Disadvantages
- Assigning a role does not grant actual professional expertise.
- The model may still generate incorrect information.
- Overly restrictive roles may reduce flexibility.
- Vague role descriptions may produce inconsistent results.

#### Common Applications
- AI tutors.
- Customer support assistants.
- Code review assistants.
- Technical documentation.
- Domain-specific chatbots.


### 6. Contextual Prompting

#### Definition
**Contextual Prompting** is a technique that provides relevant background information, external knowledge, or supporting documents within the prompt to help the LLM generate more accurate and context-aware responses.

Instead of relying entirely on its internal knowledge, the
model uses the information supplied in the prompt.

#### How It Works
1. Identify relevant background information.
2. Insert the information into the prompt.
3. Provide the user's question.
4. Instruct the model to answer based on the supplied context.

#### Example

**Prompt:**

```text
Context:
Our company offers a 30-day return policy.
Opened products are eligible for a 50% refund.

Question:
Can a customer return an opened product after 15 days?

Instructions:
Answer using only the provided context.
If the context does not contain sufficient information,
state that the answer is unknown.
```

**Output:**

```text
Yes. The customer is eligible for a 50% refund because
the product is within the 30-day return period.
```

#### Workflow

```mermaid
graph TD
    A[Background Information] --> C[Construct Prompt]
    B[User Question] --> C
    C --> D[LLM]
    D --> E[Context-Aware Answer]
```

#### Relationship with RAG

**Retrieval-Augmented Generation (RAG)** is a common application
of contextual prompting.

In a RAG system, relevant information is automatically
retrieved from an external knowledge source and inserted
into the prompt.

```mermaid
graph TD
    A[User Question] --> B[Retriever]
    C[External Knowledge Base] --> B
    B --> D[Retrieved Documents]
    D --> E[Augmented Prompt]
    A --> E
    E --> F[LLM]
    F --> G[Final Answer]
```

#### Advantages
- Can improve factual accuracy.
- Can reduce hallucinations by grounding responses in context.
- Allows the model to use private or domain-specific information.
- Supports updated information without retraining the model.
- Improves relevance to specific tasks.

#### Disadvantages
- Increases input token consumption.
- Performance depends on the quality of the supplied context.
- Irrelevant information may confuse the model.
- Limited by the model's context window.
- The model may still misinterpret or ignore supplied information.

#### Common Applications
- Retrieval-Augmented Generation (RAG).
- Enterprise knowledge bases.
- Document question answering.
- Customer support systems.
- Domain-specific AI assistants.


### 7. Structured Output Prompting

#### Definition
**Structured Output Prompting** is a technique that instructs an LLM to generate responses in a predefined format, such as JSON, XML, CSV, Markdown, or a specific schema.

This allows the generated output to be processed
programmatically by external applications.

#### How It Works
1. Define the task.
2. Specify the expected output format or schema.
3. Provide the input data.
4. Generate the structured output.
5. Parse and validate the output programmatically.

#### Example

**Prompt:**

```text
Extract the person's name, age, and occupation.

Return only valid JSON using the following structure:

{
    "name": "string",
    "age": "integer",
    "occupation": "string"
}

Text:
Alice is a 25-year-old software engineer.

Do not include additional explanations.
```

**Output:**

```json
{
    "name": "Alice",
    "age": 25,
    "occupation": "Software Engineer"
}
```

#### Workflow

```mermaid
graph TD
    A[Unstructured Input] --> C[Construct Prompt]
    B[Output Schema] --> C
    C --> D[LLM]
    D --> E[Structured Output]
    E --> F[Parser and Validator]
    F --> G{Valid Output?}
    G -->|Yes| H[Application or Database]
    G -->|No| I[Retry or Error Handling]
    I --> D
```

#### Implementation Example (LangChain + Pydantic)

```python
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI


class Person(BaseModel):
    name: str = Field(description="Person's name")
    age: int = Field(description="Person's age")
    occupation: str = Field(description="Person's occupation")


llm = ChatOpenAI(model="gpt-4o-mini")

structured_llm = llm.with_structured_output(Person)

result = structured_llm.invoke(
    "Extract the person's information: "
    "Alice is a 25-year-old software engineer."
)

print(result.name)
print(result.age)
print(result.occupation)
```

**Output:**

```text
Alice
25
Software Engineer
```

#### Prompt-Based vs. Schema-Enforced Structured Output

| Feature | Prompt-Based | Schema-Enforced |
|---------|--------------|-----------------|
| Format Control | Natural language instructions | Predefined schema |
| Reliability | Variable | Generally higher |
| Validation | External validation required | Schema validation supported |
| Flexibility | High | Restricted by schema |
| Implementation | Simple prompt | API or framework support |

#### Advantages
- Makes LLM outputs machine-readable.
- Simplifies integration with external applications.
- Improves output consistency.
- Reduces manual data processing.
- Supports automated workflows.

#### Disadvantages
- Prompt instructions alone do not guarantee valid output.
- Complex schemas may be difficult for some models to follow.
- Additional validation and error handling may be required.
- Schema compliance does not guarantee factual correctness.

#### Common Applications
- API integration.
- Database insertion.
- Information extraction.
- Automated data processing.
- Function calling.
- AI agent workflows.

### 8. Prompt Chaining

#### Definition
**Prompt Chaining** is a technique that breaks a complex task into multiple smaller prompts, where the output of one prompt becomes the input of the next.

#### How It Works
1. Break a complex task into smaller, manageable subtasks.
2. Execute each subtask using a separate LLM call.
3. Pass the output of each step to the next prompt.
4. Generate the final result.

#### Example

Suppose we want an LLM to analyze and summarize a document.

- **Prompt 1:** Extract the key information from the document.
- **Prompt 2:** Analyze the extracted information and identify important patterns.
- **Prompt 3:** Generate a concise summary based on the analysis.

```mermaid
graph TD
    A[Input Document] --> B[Prompt 1: Extract Information]
    B --> C[Prompt 2: Analyze Information]
    C --> D[Prompt 3: Generate Summary]
    D --> E[Final Output]
```

#### Advantages
- Simplifies complex tasks.
- Makes intermediate results easier to inspect and debug.
- Allows different prompts or models to specialize in different subtasks.
- Can improve output quality and consistency.

#### Disadvantages
- Requires multiple LLM calls.
- Increases latency and computational costs.
- Errors from earlier steps may propagate to later steps.

#### Common Applications
- Document analysis and summarization.
- Automated data processing.
- Multi-step question answering.
- Complex AI workflows.

Commonly implemented using frameworks such as **LangChain** and **LangGraph**.

### 9. Self-Consistency Prompting

#### Definition
**Self-Consistency Prompting** is a technique that generates multiple independent reasoning paths for the same problem and selects the most consistent final answer, typically through majority voting.

Instead of relying on a single response, the LLM generates multiple possible solutions.

#### How It Works
1. Provide the same question to the LLM.
2. Generate multiple independent reasoning paths using sampling.
3. Extract the final answer from each response.
4. Compare the answers using majority voting.
5. Return the most frequently occurring answer.

#### Example

Suppose an LLM generates five independent answers to a mathematical problem:

| Attempt | Answer |
|---------|--------|
| 1       | 42     |
| 2       | 38     |
| 3       | 42     |
| 4       | 42     |
| 5       | 40     |

**Final Answer:** 42 (3 out of 5 responses)

```mermaid
graph TD
    A[Input Question] --> B[Reasoning Path 1]
    A --> C[Reasoning Path 2]
    A --> D[Reasoning Path 3]
    B --> E[Answer: 42]
    C --> F[Answer: 38]
    D --> G[Answer: 42]
    E --> H[Majority Voting]
    F --> H
    G --> H
    H --> I[Final Answer: 42]
```

#### Advantages
- Can improve reasoning accuracy.
- Reduces dependence on a single generated response.
- Can reduce the impact of individual reasoning errors.
- Does not require additional model training.

#### Disadvantages
- Requires multiple LLM generations.
- Increases inference time and computational costs.
- Majority voting does not guarantee correctness.
- Difficult to apply to open-ended questions without clearly comparable answers.

#### Common Applications
- Mathematical problem-solving.
- Logical reasoning.
- Multiple-choice questions.
- Complex decision-making tasks.

### 10. ReAct Prompting (Reason + Act)

#### Definition
**ReAct (Reasoning and Acting)** is a prompting and agent framework that combines LLM reasoning with external tool execution.

Instead of generating an answer entirely from its internal knowledge, the LLM can interact with external tools, observe their results, and determine its next action.

#### Key Components

- **Reason:** Determine what information or action is needed.
- **Act:** Execute an external tool, such as a calculator, search engine, database, or API.
- **Observe:** Receive and process the result returned by the tool.
- **Repeat:** Continue the reasoning and action cycle until sufficient information is available.
- **Final Answer:** Generate a response based on the available information and tool results.

#### Example

**Prompt:**

```text
Answer the user's question.
Use the calculator tool when arithmetic is required.
Use the tool result to produce the final answer.

Question: What is 123 × 456?
```

**Execution Process:**

```text
Reason: A multiplication calculation is required.

Act: calculator(123 * 456)

Observation: 56088

Final Answer: 56,088
```

#### Workflow

```mermaid
graph TD
    A[User Question] --> B[LLM Reasoning]
    B --> C{Tool Required?}
    C -->|Yes| D[Execute Tool]
    D --> E[Observe Tool Result]
    E --> B
    C -->|No| F[Generate Final Answer]
```

#### Advantages
- Allows LLMs to access external knowledge.
- Can reduce hallucinations by grounding answers in tool results.
- Enables interaction with real-world systems.
- Supports dynamic, multi-step problem-solving.
- Allows the model to adapt its actions based on intermediate results.

#### Disadvantages
- Requires external tools and an execution environment.
- Increases system complexity.
- May introduce additional latency and computational costs.
- The model may select incorrect tools or enter unnecessary loops.
- Incorrect tool results may lead to incorrect answers.

#### Common Applications
- AI agents.
- Web search assistants.
- Database querying.
- Automated software engineering.
- API integration.
- Autonomous multi-step workflows.

Commonly implemented using **LangChain** and **LangGraph**.

### Comparison: Prompt Chaining vs. Self-Consistency vs. ReAct

| Feature | Prompt Chaining | Self-Consistency | ReAct |
|---------|-----------------|------------------|-------|
| Core Idea | Sequential subtasks | Multiple reasoning paths | Reasoning + Acting |
| Execution | Sequential | Independent generations | Iterative |
| External Tools | Optional | Not required | Typically required |
| Control Flow | Usually predefined | Multiple paths + voting | Dynamic |
| Multiple LLM Calls | Typically | Yes | Typically |
| Modifies Model Weights | No | No | No |
| Main Purpose | Task decomposition | Reasoning accuracy | Tool-based problem-solving |
| Common Application | Complex workflows | Math and logic | AI agents |

### Comparison: Common Prompt Engineering Techniques

| Technique | Core Idea | Examples Required | Common Application |
|-----------|-----------|-------------------|--------------------|
| Zero-Shot | Direct instructions | 0 | Simple tasks |
| One-Shot | Single demonstration | 1 | Pattern recognition |
| Few-Shot | Multiple demonstrations | Multiple | Classification |
| Chain-of-Thought | Intermediate reasoning | Optional | Complex reasoning |
| Role-Based | Assign a role | Optional | Specialized assistants |
| Contextual | Provide background knowledge | Optional | RAG |
| Structured Output | Define output format | Optional | API integration |
| Prompt Chaining | Sequential subtasks | Optional | Complex workflows |
| Self-Consistency | Multiple generations and voting | Optional | Reasoning accuracy |
| ReAct | Reasoning and tool execution | Optional | AI agents |


### Prompt Engineering vs. Fine-Tuning

| Feature | Prompt Engineering | Fine-Tuning |
|---------|--------------------|-------------|
| Modifies Model Weights | No | Yes |
| Requires Training | No | Yes |
| Adaptation Stage | Inference | Training |
| Computational Cost | Generally lower | Generally higher |
| Data Requirements | Instructions or examples | Training dataset |
| Flexibility | Easily modified | Requires further training |
| Implementation | Design input prompts | Update model parameters |
| Common Applications | Task guidance, RAG, agents | Domain and behavior adaptation |