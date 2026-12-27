# Model-by-Model Prompt Engineering
## Table of Contents
- [GPT Models(OpenAI)](#1-gpt-models-openai)
- [Claude Models(Anthropic)](#2-claude-models-anthropic)
- [Gemini(Google)](#3-gemini-google)
- [](#4-llama-models-meta-open-weight)
## 1. GPT Models (OpenAI)

GPT models have evolved from traditional autoregressive
text-completion models into instruction-following,
reasoning-capable, multimodal, and tool-enabled AI systems.

Different generations benefit from different prompting strategies.

### 1.1 GPT-3.5

#### Prompt style
- Explicit and detailed instructions.
- Benefits from few-shot examples.
- Clearly defined input and output formats.
- Requires more guidance for complex tasks.

#### Recommended structure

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

### 1.2 GPT-4 / GPT-4o / GPT-4.1

#### Prompt style of GPT-4 Series
- Strong instruction following.
- Supports complex contextual information.
- Role-based and structured prompting.
- Multimodal prompting on supported models.
- Explicit workflow instructions when necessary.

#### Recommended structure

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


#### 3.15 Agentic Software Engineering Prompting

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

### 4. Llama Models (Meta, Open-Weight)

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

