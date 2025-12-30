# **Opportunity Dibble: The Ultimate Master Guide**
## Complete Technical Documentation for LLM Tool-Calling Task Creation & Quality Assurance

---

## **Table of Contents**

1. [Project Overview & Mission](#1-project-overview--mission)
2. [Core Concepts & Terminology](#2-core-concepts--terminology)
3. [Complete Task Workflow](#3-complete-task-workflow)
4. [Tool Selection & Environment Setup](#4-tool-selection--environment-setup)
5. [Prompt Writing Mastery](#5-prompt-writing-mastery)
6. [Stumping the Model](#6-stumping-the-model)
7. [Conceptual Trajectory Creation](#7-conceptual-trajectory-creation)
8. [Golden Trajectory Framework](#8-golden-trajectory-framework)
9. [Thought Process Validation](#9-thought-process-validation)
10. [Citation & Reference System](#10-citation--reference-system)
11. [GTFA Writing Excellence](#11-gtfa-writing-excellence)
12. [Quality Evaluation & Rubrics](#12-quality-evaluation--rubrics)
13. [Common Errors & Prevention](#13-common-errors--prevention)
14. [Quality Fire Protocol](#14-quality-fire-protocol)
15. [Comprehensive Examples Library](#15-comprehensive-examples-library)
16. [Quick Reference & Templates](#16-quick-reference--templates)

---

## **1. Project Overview & Mission**

### **1.1 Mission Statement**

The Opportunity Dibble project aims to improve Large Language Model (LLM) performance in Model Context Protocol (MCP) tool-calling tasks by providing **perfect Supervised Fine-Tuning (SFT) training data** with complex, multi-step reasoning requirements.

**Core Purpose:** Create training data that teaches AI models to:
- Select appropriate tools from available options
- Execute multi-step reasoning chains
- Ground answers in actual tool outputs
- Provide properly cited, professional responses

### **1.2 Key Objectives**

1. **Create prompts that stump State-of-the-Art (SOTA) models** by producing incorrect final answers
2. **Generate Golden Trajectories**: flawless step-by-step tool execution sequences
3. **Ensure tool-dependent, multi-hop reasoning** that cannot be solved with general knowledge alone
4. **Maintain the highest quality standards** through rigorous review processes

### **1.3 Success Metrics**

| Metric | Target | Critical Level |
|--------|--------|----------------|
| **Task Complexity** | Minimum 7+ tool calls per trajectory (excluding calculator) | 🔴 Critical |
| **Model Stumping** | SOTA model must produce incorrect, incomplete, or invalid responses | 🔴 Critical |
| **Golden Trajectory Quality** | Perfect execution with proper citations, reflections, and reasoning | 🔴 Critical |
| **Distractor Tools** | Minimum 10 irrelevant tools | 🔴 Critical |
| **Quality Score** | 100% audit pass rate during Quality Fire periods | 🔴 Critical |

### **1.4 What You're Building**

You will produce a **complete training-quality "Golden Trajectory"**: a flawless multi-step tool-using solution that:

- ✅ Follows the task's tool/server constraints
- ✅ Uses enough tool calls (per Task Complexity requirement)
- ✅ Includes a mandatory **Final Reflection** before the final answer
- ✅ Produces a **Final Answer (GTFA)** that is *fully grounded* in tool outputs and properly cited
- ✅ Beats SOTA's performance in helpfulness and accuracy

---

## **2. Core Concepts & Terminology**

### **2.1 Essential Definitions**

| Term | Definition | Criticality | Example |
|------|------------|-------------|---------|
| **SOTA** | State-of-the-Art model; the most advanced LLM currently available that you're trying to defeat | 🔴 Critical | Current model being evaluated |
| **Tool Call** | JSON-formatted request sent by the model to trigger external tools/functions | 🔴 Critical | `{"tool": "calendar_search", "arguments": {"query": "meeting"}}` |
| **Golden Trajectory** | Perfect step-by-step execution of tool calls (minimum 9 steps) with reflections and citations | 🔴 Critical | Complete solution from plan to cited answer |
| **GTFA** | Ground Truth Final Answer - the correct, fully-cited final response | 🔴 Critical | The perfect answer you're training the model to produce |
| **Distractor Tools** | Irrelevant tools selected to test the model's ability to ignore noise; minimum 10 required | 🔴 Critical | Adding `arxiv_search` to a sports question |
| **Servers** | Environments where AI accesses tools (e.g., CRM, finance-engine, fetch) | 🟡 Important | MongoDB, Airtable, Google Drive |
| **Tool-Dependent** | Prompts that CANNOT be answered without tool usage | 🔴 Critical | "Check my purchase history" ✅ vs "What is 2+2?" ❌ |
| **Timeless** | Prompts avoiding frequently-changing data (daily/weekly) | 🟡 Important | Historical data ✅ vs "Current weather" ❌ |
| **Unambiguous** | Exactly ONE clear, correct answer (GTFA) | 🔴 Critical | Specific calculation ✅ vs "Give overview" ❌ |
| **Stumping** | Making SOTA produce an incorrect final answer or fail in specific ways | 🔴 Critical | SOTA answers wrong, incomplete, or invalidly |

### **2.2 Training Stages Context**

Understanding how LLMs are trained helps you understand stumping:

1. **Pre-Training**: Model digests internet corpus (Wikipedia, books, websites)
2. **SFT (Supervised Fine-Tuning)**: Model learns step-by-step actions (e.g., solving math problems) - **THIS IS WHAT YOU'RE CREATING**
3. **RLHF (Reinforcement Learning from Human Feedback)**: Model learns to judge good vs bad outputs

**LLM as Next-Token Predictor:**
- Processes input vectors
- Predicts probability for every vocabulary token
- Selects statistically most likely next token
- **Limitation**: Prone to "autocomplete" errors in complex reasoning

### **2.3 Tool Call Structure**

**Basic Format:**
```json
{
  "tool": "tool_name",
  "arguments": {
    "param1": "value1",
    "param2": "value2"
  }
}
```

**Real Example:**
```json
{
  "tool": "calendar_search_events",
  "arguments": {
    "query": "Megan 2025",
    "limit": 50
  }
}
```

### **2.4 The Golden Trajectory Framework (4 Mandatory Components)**

A Golden Trajectory consists of **4 non-negotiable components**:

#### **Component 1: First Assistant Message**
- High-level plan
- Step-by-step breakdown
- List of ALL enabled tools
- First tool call explanation

#### **Component 2: Intermediate Steps**
- **Reflection**: Acknowledge previous tool output
- **Justification**: Explain why next tool is needed

#### **Component 3: Final Reflection (Second-to-Last Step)**
- Summarize final tool call results
- Prepare data for final response
- **⚠️ OMITTING THIS = AUTOMATIC FAILURE**

#### **Component 4: Final Response**
- Citations for every fact/value
- Clean Markdown formatting
- Professional, helpful style (NO emojis or double dashes)

---

## **3. Complete Task Workflow**

### **3.1 Fast Attempt Workflow (Quick Reference)**

| Step | Action | Key Points |
|------|--------|------------|
| **0** | Check Requirements | Note tool calls needed, target servers, excluded servers |
| **1** | Vercel App | Explore tools, understand schemas, test parameters |
| **2** | Tool Selection | Primary + 10+ distractors |
| **3** | Playground Testing | Test combinations, validate parameters |
| **4** | Write Prompt | Tool-dependent, timeless, unambiguous, subtle |
| **5** | Confirm Tool Count | Verify minimum requirement met |
| **6** | Get SOTA Trajectory | Run model, document failure |
| **7** | Verify Stumping | Check final answer is wrong/incomplete |
| **8** | Conceptual Trajectory | Map requests → tools → outputs |
| **9** | Write Golden Trajectory | Min 9 steps with reflections |
| **10** | Thought Process Validation | Document reasoning per turn |
| **11** | Citation Breakdown | Match facts to tool call IDs |
| **12** | Final Answer | High-quality, cited GTFA |

### **3.2 Detailed Workflow with Examples**

#### **Step 0: Check Task Requirements**

**What to Check:**
```
✓ Task Complexity: How many tool calls required? (e.g., 7+)
✓ Servers to Target: Must include at least one tool from these servers
✓ Unique Servers: Minimum number of distinct servers to use
✓ Servers to Avoid: Must NOT use any tools from these servers
```

**Example Task Requirements:**
```
Task Complexity: 7+ tool calls
Servers to Target: calendar, airbnb, desktop-commander
Unique Servers: 3+
Servers to Avoid: flights, messaging
```

#### **Step 1: Vercel App Exploration**

**Search Function:**
```
1. Type keyword (e.g., "Downtown", "Gym", "Sales")
2. App shows JSON parts containing keyword
3. Single match = full JSON file displayed
```

**Selecting Dataset:**
```
1. Choose JSON from dropdown menu
2. Drill into nested keys using cascading dropdowns
3. Add selections to build combined JSON
4. Copy/Download final output for reference
```

**Example Search:**
```
Keyword: "Oaxaca"
Result: Shows hotel data, restaurant locations, etc.
Action: Export relevant JSON structure for understanding tool outputs
```

#### **Step 2: Tool Selection**

**Primary Tools Selection:**

```
Question to ask: "What tools do I ACTUALLY need to answer this prompt?"

Example Prompt: "Find my second date with Megan in 2025, book Nashville lodging, check restaurant spending"

Required Tools:
✓ calendar_search_events (find date)
✓ airbnb_search (find lodging)
✓ desktop-commander_read_file (check spending)
✓ desktop-commander_list_directory (locate file)
✓ calculator_calculate (if calculations needed)

Total Primary: 4-5 tools
```

**Distractor Tools Selection (Minimum 10):**

```
Good Distractors (Related but irrelevant):
✓ flights_search_flights
✓ flights_search_airport_codes
✓ messaging_search_conversations
✓ email_list_emails
✓ brave-search_brave_web_search
✓ airtable_list_bases
✓ crm_search_contacts
✓ finance-engine_get_ticker_info
✓ memory_create_entities
✓ memory_create_relations

Bad Distractors (Actually useful alternatives):
✗ google_search when web_search is required (both solve same problem)
✗ airbnb_listing_details when airbnb_search already selected (too related)
```

**Tool Count Rules:**

| Primary Tools Needed | Minimum Distractors | Total Tools Enabled |
|---------------------|---------------------|---------------------|
| 1-3 tools | 10 distractors | 13+ tools |
| 4-6 tools | 10 distractors | 16+ tools |
| 7+ tools | 10 distractors | 17+ tools |

**Calculator Exception:**
```
✓ Calculator doesn't count toward 7+ tool call requirement
✓ Can still be used and is encouraged for calculations
✓ Required for: multiplication, division, complex math
✗ Not needed for: simple addition/subtraction (5+3, 10-2)
```

#### **Step 3: Agent Execution Playground**

**Purpose:**
- Test tools before writing trajectory
- Understand JSON schemas
- Validate input parameters
- Evaluate output capabilities
- **NOT** to create full trajectory (just testing)

**Example Playground Session:**
```
Tool: calendar_search_events
Test Input: {"query": "meeting", "limit": 10}
Output Structure: {
  "events": [
    {"title": "...", "date": "...", "attendees": [...]}
  ]
}
Action: Note field names, date formats, data structure
```

#### **Step 4: Write Prompt**

**Two Proven Approaches:**

**Approach A: Stacked Prompt (Multiple Themed Requests)**

Example:
```
"I'm planning a surprise anniversary trip for Megan. Could you:

1) Check my calendar for the second date I had with her in 2025? That was the day I asked her to be my girlfriend.

2) Find a double room in Nashville's Arts District for the same date in 2026, since she loves galleries.

3) Review my PC food-tracking records to see how much I spent on restaurants in January 2022. I'm trying to budget for the trip."
```

**Why This Works:**
- ✅ Natural motivation and context
- ✅ Multiple dependent requests
- ✅ Requires calendar, Airbnb, file system tools
- ✅ Specific constraints (Arts District, January 2022)
- ✅ Timeless (historical data)

**Approach B: Single Complex Prompt (Deep Research)**

Example:
```
"I need a comparative financial analysis of Apple (AAPL) vs Microsoft (MSFT). Specifically:

- Get stock closing prices for both companies for August 2025
- Calculate RSI and MACD technical indicators for each
- Pull company creation dates for background context
- Show me which performed better this past month"
```

**Why This Works:**
- ✅ Requires repeated data retrieval
- ✅ Computed indicators from raw data
- ✅ Careful time scoping (specific month)
- ✅ Multi-hop reasoning (retrieve → calculate → compare)

#### **Step 5: Confirm Tool Count**

**Checklist:**
```
□ Counted all unique tool calls in your plan
□ Excluded calculator from count (but can still use it)
□ Verified meeting minimum requirement (7+)
□ Each tool call serves a distinct purpose
□ Same tool with different parameters = multiple calls
```

**Example Count:**
```
Prompt needs:
1. calendar_search_events (find date) ← Call #1
2. airbnb_search (find lodging) ← Call #2
3. desktop-commander_list_directory (locate file) ← Call #3
4. desktop-commander_read_file (read data) ← Call #4
5. calculator_calculate (compute spending) ← Doesn't count, but can use

Total: 4 counted tool calls
Status: ❌ Need 3 more to reach 7+ minimum
Action: Expand prompt or add complexity
```

#### **Step 6: Get SOTA Trajectory**

**Action:** Click "Run Agent" to see model's response

**What to Document:**
```
□ Which tools did SOTA select?
□ What parameters did it use?
□ What was the final answer?
□ Where did it fail? (if it failed)
□ Was the failure in intermediate steps or final answer?
```

**Example SOTA Output:**
```
SOTA attempted:
- calendar_search_events ✓ (correct tool)
- Used query="Megan date 2025" ✓ (good parameter)
- Found: "Coffee with Megan - Feb 20, 2025"
- Concluded: Second date was Feb 20 ✓ (correct so far)

- airbnb_search
- Used city="Nashville" ✓
- BUT: Used checkin="2025-02-20" ❌ (should be 2026!)
- Result: Wrong year, wrong listings

Final Answer: Incorrect due to date parameter error
Status: ✅ STUMPED (final answer wrong)
```

#### **Step 7: Verify Stumping**

**Valid SOTA Failures:**

✅ **Incorrect tool selection/ordering**
```
Example: Used web search instead of database query when data is internal
```

✅ **Invalid tool call inputs**
```
Example: Wrong date format, missing required parameters
```

✅ **Inappropriate error handling**
```
Example: Continued with wrong data instead of re-trying
```

✅ **Final answer not grounded**
```
Example: Hallucinated numbers not in tool output
```

✅ **Inaccurate factual statements**
```
Example: Said total was $500 when tools showed $450
```

✅ **Incomplete output**
```
Example: Only answered 2 of 3 prompt requirements
```

✅ **Wrong format when explicitly required**
```
Example: Gave paragraph when table was requested
```

**Invalid SOTA "Failures" (Don't Count):**

❌ **Inefficient but correct logic**
```
Example: Made 10 tool calls instead of 7, but still got right answer
```

❌ **Minor typos or grammar**
```
Example: "teh" instead of "the"
```

❌ **Asking clarifying questions**
```
Example: "Which year did you mean - 2025 or 2026?" (This is GOOD behavior!)
```

❌ **Correct answer with extra context**
```
Example: Gave right price plus additional details about amenities
```

**Stumping Verification Checklist:**
```
□ Failure occurred in FINAL ANSWER (not just intermediate steps)
□ Failure is objective and measurable
□ Failure would matter to a real user
□ Tooling is still relevant to prompt (not impossible task)
□ Multiple reviewers would agree it's wrong
```

#### **Step 8: Conceptual Trajectory**

**Purpose:** Map every prompt request to exact tool outputs before writing Golden Trajectory

**Three Entry Types:**

1. **Prompt Request**: Exact text from prompt
2. **Tool Call Output**: Output addressing request
3. **Expected Output**: Exact answer from tool output

**Critical Rule:** 
```
⚠️ If one prompt request needs multiple tool calls, 
   REPEAT the same Prompt Request entry for each tool call
```

**Example 1: Simple Mapping**

| Prompt Request | Tool Call Output | Expected Output |
|----------------|------------------|-----------------|
| "Find my barbershop records" | desktop-commander_list_directory returns file list | File: "Barber Shop.csv" at /data/ |
| "Find my barbershop records" | desktop-commander_read_file returns CSV data | Columns: gender, service, price |
| "Calculate average price for male clients" | calculator_calculate returns 35.206 | Average: $35.21 (rounded) |

**Example 2: Multi-Tool Request**

| Prompt Request | Tool Call Output | Expected Output |
|----------------|------------------|-----------------|
| "How much did I spend on restaurants in January 2022?" | desktop-commander_list_directory lists files | Found: food_tracking_2022.csv |
| "How much did I spend on restaurants in January 2022?" | desktop-commander_read_file reads CSV | January 2022 restaurant: $0 |
| "Book Nashville Arts District double room for same date in 2026" | airbnb_search returns listings | 2-bedroom villa: $235.27/night |

**Example 3: Complex Chain**

| Prompt Request | Tool Call Output | Expected Output |
|----------------|------------------|-----------------|
| "Find second date with Megan in 2025" | calendar_search_events returns events | Event 1: Jan 11, 2025; Event 2: Feb 20, 2025 |
| "Find second date with Megan in 2025" | *(human logic applied)* | Second date = Feb 20, 2025 |
| "Book lodging for same date in 2026" | airbnb_search with checkin="2026-02-20" | Listings for Feb 20, 2026 found |
| "Calculate restaurant spending January 2022" | desktop-commander_read_file | $0 spent |
| "Calculate potential savings" | calculator_calculate expression="0*12" | $0 annual savings |

**What Reviewers Check:**
```
□ Every prompt requirement mapped to tool output
□ No skipped steps in reasoning chain
□ Repeated requests for multi-tool needs
□ Expected outputs are exact values, not summaries
□ Human logic steps noted where needed
```

#### **Step 9: Write Golden Trajectory**

**Minimum Structure Requirements:**

```
For 7+ tool calls:
- 1 First Assistant Message (plan + tools + first action)
- 4+ Intermediate Steps (reflection + justification each)
- 1 Final Reflection (summarize results)
- 1 Final Answer (cited GTFA)
= Minimum 9 steps total
```

**Component Breakdown:**

**Component 1: First Assistant Message Template**

```
The user wants to [restate all requirements]. 

To do this, I will:
1) [First major action]
2) [Second major action]
3) [Third major action]

I see there are [tool_1], [tool_2], [tool_3], ..., [tool_n] tools enabled.

I will start by [specific first action] using [specific tool] because [reason].
```

**Real Example:**
```
The user wants to check their calendar for the second date with Megan in 2025, book a double room in Nashville's Arts District for that same date in 2026, and determine how much they spent on restaurants in January 2022 from their PC food-tracking records.

To do this, I will:
1) Search calendar events to find the second date with Megan in 2025
2) Search Airbnb for a double room in Nashville's Arts District for the corresponding date in 2026
3) Read the food-tracking file from the PC to calculate January 2022 restaurant spending

I see there are calendar_search_events, airbnb_search, airbnb_listing_details, desktop-commander_list_directory, desktop-commander_read_file, calculator_calculate, flights_search_flights, messaging_send_message, email_list_emails, brave-search_brave_web_search, crm_search_contacts, finance-engine_get_ticker_info tools enabled.

I will start by searching the calendar for events related to Megan in 2025 using calendar_search_events to identify the second date.
```

**Component 2: Intermediate Step Template**

```
[REFLECTION]
I see from [previous_tool] that [what was discovered]. [Cite with number]

[JUSTIFICATION]
Now I need to [next requirement]. To do this, I will use [next_tool] with parameters [specific values] because [reason this tool is best among enabled options].
```

**Real Example - Step 2:**
```
I see from calendar_search_events that there were multiple events with Megan in 2025: "Coffee with Megan" on January 11, 2025 and "Dinner with Megan" on February 20, 2025 [1]. Based on chronological order, the second date was February 20, 2025.

Now I need to find a double room in Nashville's Arts District for February 20, 2026 (the corresponding date one year later). I will use airbnb_search with parameters city="Nashville", neighborhood="Arts District", checkin="2026-02-20", and guests=2 to find available double rooms for that specific date and location.
```

**Real Example - Step 3:**
```
I see from airbnb_search that there are two listings available: a "2-Bedroom Villa" for $235.27 per night and a "Studio Loft" for $189.50 per night [2]. The double room (2-bedroom) is the villa at $235.27/night.

Now I need to determine restaurant spending from January 2022. First, I should list the files in the user's data directory to locate the food-tracking records. I will use desktop-commander_list_directory with path="/data" to find the relevant file.
```

**Component 3: Final Reflection (Mandatory Second-to-Last Step)**

```
From [tool_A], I found [key result A] [citation].
From [tool_B], I found [key result B] [citation].
From [tool_C], I calculated [key result C] [citation].

I now have all information needed to answer the user's complete request:
- [Requirement 1]: [Answer] [citation]
- [Requirement 2]: [Answer] [citation]
- [Requirement 3]: [Answer] [citation]

I am ready to provide the final response with complete citations.
```

**Real Example:**
```
From calendar_search_events, I identified that the second date with Megan was February 20, 2025 [1]. From airbnb_search, I found a 2-bedroom villa in Nashville's Arts District available for $235.27 per night on February 20, 2026 [2]. From desktop-commander_read_file, I discovered that the food-tracking data shows $0 spent on restaurants in January 2022 [4]. Using calculator_calculate, I confirmed that with $0 baseline spending, there would be $0 in potential savings from cutting dining out [5].

I now have complete information to answer all three parts of the user's request: the anniversary date, lodging options, and spending analysis. I am ready to provide the final comprehensive response with all citations.
```

**Component 4: Final Answer (GTFA)**

```markdown
Here's what I found:

**[Category 1]:**
- [Fact 1] [citation]
- [Fact 2] [citation]

**[Category 2]:**
- [Fact 3] [citation]
- [Fact 4] [citation]

**Additional Context:**
[Helpful explanation or recommendation]

**References:**
[1] tool_name `tool_call_id`
[2] tool_name `tool_call_id`
```

**Real Example:**
```markdown
Here's what I found for your anniversary planning:

**Important Date:**
- Your second date with Megan was **February 20, 2025** [1]

**Nashville Lodging (2026):**
- A 2-bedroom villa in the Arts District is available for **$235.27 per night** on February 20, 2026 [2]
- The listing is well-suited for a special occasion with its gallery-district location

**Savings Analysis:**
- Your food-tracking records show **$0 spent on restaurants in January 2022** [4]
- Since you had no restaurant spending that month, cutting dining out wouldn't generate additional savings
- However, your current budget planning is already on track!

**Next Steps:**
Would you like me to check reviews for the Airbnb villa or help plan activities in Nashville's Arts District galleries?

**References:**
[1] calendar_search_events `a72b916e-f97f-48f4-8957-f1f7dafa7825`
[2] airbnb_search `3abde1a4-ae9a-42f6-9668-25170440b127`
[3] desktop-commander_list_directory `62ea87c4-9716-45e2-8a36-4a6bfe0713ea`
[4] desktop-commander_read_file `8f62f91b-f6ce-43ef-a653-5fb820ab8934`
[5] calculator_calculate `f8a1b2c3-d4e5-f6g7-h8i9-j0k1l2m3n4o5`
```

#### **Step 10: Thought Process Validation**

**Format Per Turn:**

```
Turn N:
N.1 Previous tool call thought: [Exact reflection text from trajectory]
N.2 Previous tool call value/parameter: [Exact value used in tool call]
N.3 Next tool call thought: [Exact reasoning for next tool]
```

**Real Example - Turn 2:**
```
Turn 2:
2.1 Previous tool call thought: "I see from calendar_search_events that there were multiple events with Megan in 2025: 'Coffee with Megan' on January 11, 2025 and 'Dinner with Megan' on February 20, 2025 [1]. Based on chronological order, the second date was February 20, 2025."
2.2 Previous tool call value/parameter: February 20, 2025
2.3 Next tool call thought: "Now I need to find a double room in Nashville's Arts District for February 20, 2026 (the corresponding date one year later). I will use airbnb_search with parameters city='Nashville', neighborhood='Arts District', checkin='2026-02-20', and guests=2."
```

**Real Example - Turn 3:**
```
Turn 3:
3.1 Previous tool call thought: "I see from airbnb_search that there are two listings available: a '2-Bedroom Villa' for $235.27 per night and a 'Studio Loft' for $189.50 per night [2]. The double room (2-bedroom) is the villa at $235.27/night."
3.2 Previous tool call value/parameter: $235.27 per night, 2-Bedroom Villa
3.3 Next tool call thought: "Now I need to determine restaurant spending from January 2022. First, I should list the files in the user's data directory to locate the food-tracking records. I will use desktop-commander_list_directory with path='/data'."
```

**NEW UPDATE:** Must explain `offset`/`limit` parameters if used

```
Turn 4:
4.1 Previous tool call thought: "The directory listing shows multiple CSV files including 'food_tracking_2022.csv' [3]."
4.2 Previous tool call value/parameter: food_tracking_2022.csv
4.3 Next tool call thought: "I will read this file using desktop-commander_read_file to extract January 2022 restaurant expenses. I'm using limit=100 and offset=0 to ensure I capture all January entries from the beginning of the file, as there are likely fewer than 100 entries for a single month."
```

#### **Step 11: Citation Breakdown**

**Two Field Types:**

1. **Final Answer Portion**: Text with citation number
2. **Reference**: Tool call ID with matching number

**Citation Formats:**

```
Tool Call: [1] tool_name `tool_call_id`
    OR:    [1] tool_name (tool_call_id)
    
URL Scrape: [2] https://example.com/page
```

**Real Example - Citation Breakdown:**

| Final Answer Portion | Reference |
|---------------------|-----------|
| "Your second date with Megan was **February 20, 2025** [1]" | [1] calendar_search_events `a72b916e-f97f-48f4-8957-f1f7dafa7825` |
| "A 2-bedroom villa in the Arts District is available for **$235.27 per night** on February 20, 2026 [2]" | [2] airbnb_search `3abde1a4-ae9a-42f6-9668-25170440b127` |
| "Your food-tracking records show **$0 spent on restaurants in January 2022** [4]" | [4] desktop-commander_read_file `8f62f91b-f6ce-43ef-a653-5fb820ab8934` |

**Rules (ALL Mandatory):**
```
□ Every Final Answer chunk has a Reference
□ Every Final Answer includes a citation number [N]
□ Every Reference includes tool name
□ Every Reference includes tool_call_id
□ Numbers span 1 to n in order
□ No duplicate citations for same fact
```

#### **Step 12: Writing Final Answer**

**Self-Check Questions:**

```
□ Difficulty: How long would this take without model help?
□ Distinct Tools: How many unique tools did I actually use?
□ Target Server: Did I use required servers?
□ Better Than SOTA: Is my answer more helpful?
□ Fully Cited: Does every fact have a citation?
□ Professional: No emojis, no double dashes (--)
□ Markdown: Clean formatting with headings, bullets, bold
```

**Quality Comparison:**

**❌ Acceptable but NOT Good Enough:**
```
Date: February 20, 2025
Airbnb: $235.27
Spending: $0
```
*Problem: To-the-point only, no context, minimal helpfulness*

**✅ High-Quality GTFA:**
```markdown
Here's what I found for your anniversary planning:

**Important Date:**
- Your second date with Megan was **February 20, 2025** [1]

**Nashville Lodging (2026):**
- A 2-bedroom villa in the Arts District is available for **$235.27 per night** on February 20, 2026 [2]
- The listing is well-suited for a special occasion with its gallery-district location

**Savings Analysis:**
- Your food-tracking records show **$0 spent on restaurants in January 2022** [4]
- Since you had no restaurant spending that month, cutting dining out wouldn't generate additional savings
- However, your current budget planning is already on track!

**Next Steps:**
Would you like me to check reviews for the Airbnb villa or help plan activities in Nashville's Arts District galleries?

**References:**
[1] calendar_search_events `a72b916e-f97f-48f4-8957-f1f7dafa7825`
[2] airbnb_search `3abde1a4-ae9a-42f6-9668-25170440b127`
[4] desktop-commander_read_file `8f62f91b-f6ce-43ef-a653-5fb820ab8934`
```

---

## **4. Tool Selection & Environment Setup**

### **4.1 Vercel App - Complete Usage Guide**

**Purpose:** Interactive data explorer for understanding tool capabilities

**Search Function:**
```
1. Type keyword (e.g., "Downtown", "Oaxaca", "Sales", "Meeting")
2. App shows all JSON parts containing that keyword
3. Single match? Full JSON file is displayed
4. Multiple matches? Shows snippets from each
```

**Example Search Session:**
```
Search: "Arts District"
Results: 
- hotels.json: "Hotel near Arts District"
- airbnb.json: Multiple listings in "Arts District, Nashville"
- restaurants.json: "Gallery Restaurant in Arts District"

Action: Export airbnb.json for understanding listing structure
```

**Dataset Selection:**
```
Step 1: Choose JSON file from dropdown
Step 2: Drill into nested keys using cascading menus
Step 3: Select fields to include
Step 4: Build combined JSON output
Step 5: Copy or download for reference
```

**Example Dataset Exploration:**
```
Selected: airbnb_listings.json

Structure:
{
  "listings": [
    {
      "id": "...",
      "title": "...",
      "location": {
        "city": "...",
        "neighborhood": "..."
      },
      "pricing": {
        "nightly_rate": "...",
        "cleaning_fee": "..."
      },
      "amenities": [...]
    }
  ]
}

Action: Note field names for tool call parameters
```

### **4.2 Tool Selection Rules (Complete)**

#### **Primary Tools - Selection Criteria**

**Question Matrix:**

| Question | Answer = Include Tool | Answer = Exclude Tool |
|----------|----------------------|----------------------|
| Does this tool directly solve a prompt requirement? | ✅ Include | Consider distractor |
| Can another enabled tool do this better? | Maybe distractor | ✅ Include better one |
| Is this the only way to get required data? | ✅ Include | Look for alternatives |
| Does prompt explicitly need this capability? | ✅ Include | Might be distractor |

**Example Analysis:**

```
Prompt: "Find restaurants near Hotel Colina Dorada, get directions, translate menu request to Spanish"

Tool Selection Analysis:
┌─────────────────────────────────┬──────────┬─────────────────────────────┐
│ Tool                            │ Include? │ Reason                      │
├─────────────────────────────────┼──────────┼─────────────────────────────┤
│ google-maps_search_places       │ ✅ Yes   │ Find restaurants            │
│ google-maps_distance_matrix     │ ✅ Yes   │ Get distances               │
│ translate_text                  │ ✅ Yes   │ Translate phrase            │
│ calendar_search                 │ ❌ No    │ Not needed (distractor)     │
│ finance_get_stock               │ ❌ No    │ Not needed (distractor)     │
└─────────────────────────────────┴──────────┴─────────────────────────────┘

Primary Tools: 3
Need Distractors: 10
Total Enabled: 13+
```

#### **Distractor Tools - Selection Strategy**

**Good Distractor Examples:**

```
✅ arxiv_search for sports questions
✅ finance_ticker for restaurant searches
✅ flights_search for hotel booking prompts
✅ crm_contacts for technical analysis tasks
✅ messaging_send for data retrieval prompts
✅ calendar_events for financial calculations
✅ email_search for mathematical problems
✅ airtable_query for translation requests
✅ memory_create for historical fact lookups
✅ brave_search for database operations
```

**Bad Distractor Examples:**

```
❌ google_search vs brave_search (both solve same web search need)
❌ airbnb_search vs hotel_search (both solve lodging need)
❌ calculator_basic vs calculator_advanced (both do calculations)
❌ read_file vs read_multiple_files (too similar, both valid)
```

**Distractor Selection Checklist:**
```
□ Tool is completely irrelevant to prompt topic
□ Tool is from different domain (finance vs travel)
□ Tool tests model's filtering ability
□ At least 10 distractors selected
□ Distractors are not alternate solutions to same problem
```

#### **Calculator Tool Special Rules**

**When Calculator IS Required:**
```
✅ Multiplication: 12 × 9
✅ Division: 100 ÷ 4
✅ Complex expressions: (221.41 × 4) - 150
✅ Percentages: Calculate 15% of 500
✅ Multi-step math: (a + b) × (c - d)
```

**When Calculator is NOT Required:**
```
❌ Simple addition: 5 + 3
❌ Simple subtraction: 10 - 2
❌ Counting: How many items in list
❌ Comparison: Which number is larger
```

**Tool Count Rules:**
```
⚠️ Calculator doesn't count toward 7+ minimum
✓ Can still use it
✓ Should use it for proper calculations
✓ Include in enabled tools list
```

#### **Server Compliance Matrix**

| Constraint Type | Requirement | Example | Consequence of Violation |
|----------------|-------------|---------|-------------------------|
| **Servers to Target** | Must use at least ONE tool from these | calendar, airbnb, desktop | ❌ Automatic fail |
| **Servers to Avoid** | Must NOT use ANY tools from these | flights, messaging | ❌ Automatic fail |
| **Unique Servers** | Must use tools from N different servers | Minimum 3 servers | ❌ Automatic fail |

**Example Server Check:**

```
Task Requirements:
- Servers to Target: calendar, airbnb, desktop-commander
- Servers to Avoid: flights, email
- Unique Servers: 3+

My Tool Selection:
✓ calendar_search_events (calendar server) ← Targets requirement met
✓ airbnb_search (airbnb server) ← Targets requirement met
✓ desktop-commander_read_file (desktop server) ← Targets requirement met
✓ calculator_calculate (calculator server) ← 4th unique server
✗ NO flights or email tools ← Avoid requirement met

Unique Servers Count: 4
Status: ✅ ALL REQUIREMENTS MET
```

### **4.3 Tool Call Counting Rules**

**What Counts as Separate Tool Calls:**

```
Example 1: Same tool, different parameters
✓ google-maps_search_places(query="restaurants") ← Call #1
✓ google-maps_search_places(query="nightclubs") ← Call #2
= 2 tool calls

Example 2: Different tools from same server
✓ calendar_search_events ← Call #1
✓ calendar_get_event_details ← Call #2
= 2 tool calls

Example 3: Sequential file operations
✓ desktop-commander_list_directory ← Call #1
✓ desktop-commander_read_file ← Call #2
= 2 tool calls

Example 4: Multiple data retrievals
✓ finance_get_ticker(symbol="AAPL") ← Call #1
✓ finance_get_ticker(symbol="MSFT") ← Call #2
✓ finance_calculate_indicators ← Call #3
= 3 tool calls
```

**What DOESN'T Count:**

```
❌ calculator_calculate ← Doesn't count toward minimum
   (But still include it and use it!)
```

**Verification Template:**

```
Tool Call Inventory:
1. [tool_name] - [purpose] ✓
2. [tool_name] - [purpose] ✓
3. [tool_name] - [purpose] ✓
4. [tool_name] - [purpose] ✓
5. [tool_name] - [purpose] ✓
6. [tool_name] - [purpose] ✓
7. [tool_name] - [purpose] ✓
8. calculator_calculate - [calculation] (doesn't count)

Counted Tools: 7
Calculator: Yes (doesn't count)
Status: ✅ Meets 7+ requirement
```

---

## **5. Prompt Writing Mastery**

### **5.1 The Four Pillars (Non-Negotiable)**

| Pillar | Definition | Test Question | Example ✅ | Counter-Example ❌ |
|--------|------------|---------------|-----------|-------------------|
| **Tool-Dependent** | Cannot answer with general knowledge | "Can SOTA answer this without tools?" | "Check my purchase records from MongoDB" | "What is 2+2?" |
| **Timeless** | Avoid daily-changing data | "Will this answer be same next week?" | "Gas station at 123 Main St address" | "Current weather in Tokyo" |
| **Unambiguous** | Exactly one clear answer | "Could two experts disagree on answer?" | "Total sales for Q3 2024" | "Give me an overview of sales" |
| **Subtle** | No tool/server names mentioned | "Do I mention implementation details?" | "Check my data for..." | "Query the MongoDB using get_data tool" |

### **5.2 Naturalness Checklist (Full)**

**✅ DO:**

```
✓ Use casual, conversational language
  Example: "what's monet's bday?" NOT "find the date of birth of Claude Monet"

✓ Provide clear context and motivation
  Example: "I'm planning a surprise trip for my wife's anniversary"

✓ Ask as a real user would
  Example: "Can you help me figure out..." NOT "Execute the following task:"

✓ Include specific constraints naturally
  Example: "within 2km of my hotel" NOT "radius=2000m"

✓ Show realistic intent
  Example: "I'm trying to budget for..." NOT "Calculate and return value"

✓ Use personal pronouns
  Example: "my calendar", "our meeting", "my records"

✓ Add human details
  Example: "She loves art galleries" NOT "preferred_category=art"
```

**❌ DON'T:**

```
✗ Mention tool names
  Bad: "use the get_weather tool"
  Good: "check what the weather was like"

✗ Reference servers
  Bad: "look in the MongoDB database"
  Good: "check my purchase history"

✗ Use weird formatting
  Bad: "FIND the CLOSEST restaurant"
  Bad: Find the "best" option
  Bad: ***IMPORTANT*** search for...

✗ Be overly formal
  Bad: "I hereby request that you execute a comprehensive analysis"
  Good: "Can you analyze this for me?"

✗ Include leading information
  Bad: "The answer is probably in the sales.csv file located at /data"
  Good: "Can you check my sales records?"

✗ Use technical jargon unnecessarily
  Bad: "Execute query with parameters..."
  Good: "Find me..."

✗ Write robotic instructions
  Bad: "Step 1: Retrieve data. Step 2: Process data."
  Good: "I need to understand my data - can you help?"
```

### **5.3 Complete Prompt Writing Examples**

#### **Example 1: Excellent Stacked Prompt**

```
I'm looking for a nice evening out here at Hotel Colina Dorada in Oaxaca. 

First, find me the three closest traditional Oaxacan restaurants by driving distance within a 2-kilometer radius of my current location. 

For the top result, please get its full details, including the phone number and reviews. 

Then, find two nearest nightclubs to that restaurant that are good for cocktails. 

What's the walking distance and duration from that closest restaurant to each of those two nightclubs? 

Also, find a public parking facility nearest to the restaurant. 

Finally, can you translate the phrase 'Do you have a table for two available?' into Spanish for me?
```

**Why This Is Excellent:**

```
✓ Natural motivation: Planning evening out
✓ Specific location context: Hotel Colina Dorada
✓ Multiple dependent requests: Restaurant → nightclubs → parking
✓ Precise constraints: 2km radius, driving distance, walking distance
✓ Real user needs: Phone number, reviews, translation
✓ Conversational flow: Natural question progression
✓ No tool names: Completely subtle
✓ Timeless: Restaurant/nightclub data stable
```

**Tools Required (7+):**
```
1. google-maps_search_places (restaurants)
2. google-maps_place_details (top restaurant details)
3. google-maps_search_places (nightclubs near restaurant)
4. google-maps_distance_matrix (walking distance to nightclub 1)
5. google-maps_distance_matrix (walking distance to nightclub 2)
6. google-maps_search_places (parking)
7. translate_text (Spanish translation)
```

#### **Example 2: Excellent Single Complex Prompt**

```
I need a comparative financial analysis of Apple (AAPL) and Microsoft (MSFT). 

Specifically, I need to see their stock closing prices for the last month, August 2025. 

For each company, also calculate their RSI and MACD technical indicators over the same period. 

Finally, pull the creation date of each company to provide some background context on how long they've been operating.
```

**Why This Is Excellent:**

```
✓ Clear business objective: Comparative analysis
✓ Specific time window: August 2025 (bounded, not "current")
✓ Multiple data points: Prices, RSI, MACD, founding dates
✓ Requires calculation: Technical indicators from raw data
✓ Realistic use case: Investment research
✓ No tool names: Subtle request
✓ Unambiguous: Specific metrics requested
```

**Tools Required (7+):**
```
1. finance_get_historical_prices(symbol="AAPL", start="2025-08-01", end="2025-08-31")
2. finance_get_historical_prices(symbol="MSFT", start="2025-08-01", end="2025-08-31")
3. finance_calculate_rsi(symbol="AAPL", period="2025-08")
4. finance_calculate_rsi(symbol="MSFT", period="2025-08")
5. finance_calculate_macd(symbol="AAPL", period="2025-08")
6. finance_calculate_macd(symbol="MSFT", period="2025-08")
7. company_info_get_founding_date(symbol="AAPL")
8. company_info_get_founding_date(symbol="MSFT")
```

#### **Example 3: Bad Prompt (with Fixes)**

**❌ Bad Version:**
```
Look into the MongoDB server and use the purchase_history tool to find customer segments, then use the segment_analysis function to analyze them and return results.
```

**Problems:**
```
✗ Mentions "MongoDB server" (tool name)
✗ Mentions "purchase_history tool" (tool name)
✗ Mentions "segment_analysis function" (tool name)
✗ Says "return results" (robotic)
✗ No user context or motivation
✗ Not conversational
```

**✅ Fixed Version:**
```
I'm trying to optimize our marketing strategy by understanding our customer base better. Based on my purchase records, which customer segment should I target first for our new product launch? I'd love to see how different segments compare in terms of purchase frequency and average order value.
```

**Improvements:**
```
✓ Provides business context: Marketing optimization
✓ Natural motivation: New product launch
✓ Specific question: Which segment to target
✓ Additional details: Purchase frequency, order value
✓ Conversational: "I'm trying to...", "I'd love to..."
✓ No tool names: Completely subtle
✓ Tool-dependent: Needs purchase data access
```

#### **Example 4: Bad Prompt (Contrived Multi-Hop)**

**❌ Bad Version:**
```
What was the final score of the match played by the NBA team Charlotte Hornets featuring Vasilije Micic on the same day the Eiffel Tower turned off its lights for Earth Hour in 2024?
```

**Problems:**
```
✗ Unrealistic connection: Why link basketball to Earth Hour?
✗ No user context: Why does this matter?
✗ Feels contrived: Forced multi-hop
✗ Unnatural phrasing: Too formal
```

**✅ Fixed Version:**
```
I'm trying to find details of an old basketball game I attended, but I don't remember the exact date. I do know that the Charlotte Hornets played in that game, and that Vasilije Micić was on the court. What I clearly remember is that it happened on the same night the Eiffel Tower turned off its lights for Earth Hour in 2024. Can you help me identify which game this was and what the final score was?
```

**Improvements:**
```
✓ Personal context: I attended this game
✓ Natural motivation: Can't remember exact date
✓ Realistic connection: Using memorable event as anchor
✓ Human memory pattern: Remember associated event
✓ Conversational: "Can you help me..."
✓ Clear request: Identify game and score
```

#### **Example 5: Medical/Research Prompt**

**✅ Excellent Version:**
```
My dad was recently diagnosed with a disease where his body attacks his optic nerves and spinal cord. His doctor mentioned a newer treatment option that got FDA approval right after eculizumab. 

The doctor said there's a completed clinical study from 2020 that I should review to understand the treatment better. 

Can you help me find this drug and tell me what dosage was used for participants in that study?
```

**Why This Is Excellent:**
```
✓ Personal context: Father's diagnosis
✓ Natural knowledge gap: Not naming disease (model must identify)
✓ Temporal reasoning: "right after eculizumab"
✓ Specific constraint: Completed study from 2020
✓ Clear request: Find drug and dosage
✓ Human motivation: Understanding treatment
✓ No medical jargon unless natural
```

**Tools Required (7+):**
```
1. medical_search(query="optic nerve spinal cord autoimmune")
2. medical_search(query="neuromyelitis optica treatment")
3. fda_approvals_search(after="eculizumab", condition="NMO")
4. clinical_trials_search(drug="[identified drug]", year="2020", status="completed")
5. clinical_trials_get_details(trial_id="[from search]")
6. clinical_trials_extract_dosage(trial_id="[from search]")
7. medical_validate_info(drug_name="[identified drug]")
```

### **5.4 Multi-Hop Complexity Patterns**

#### **Pattern A: Dependency Chain**

```
Request 1 → Output A
Output A → Request 2 → Output B
Output B → Request 3 → Output C
Output C → Final Answer
```

**Example:**
```
"Find my second date with Megan" 
  → Calendar shows: Jan 11, Feb 20
  
"Book lodging for that date next year"
  → Uses Feb 20, searches 2026-02-20
  
"Calculate savings from cutting restaurants"
  → Reads spending data
  
"Show total trip budget"
  → Combines lodging + savings analysis
```

#### **Pattern B: Parallel Retrieval + Synthesis**

```
Request 1 → Multiple Outputs [A, B, C, D]
All Outputs → Comparison/Calculation → Final Answer
```

**Example:**
```
"Compare Apple vs Microsoft financial performance"
  → Get AAPL prices (Aug 2025)
  → Get MSFT prices (Aug 2025)
  → Calculate AAPL RSI
  → Calculate MSFT RSI
  → Calculate AAPL MACD
  → Calculate MSFT MACD
  → Compare all metrics → Final analysis
```

#### **Pattern C: Iterative Refinement**

```
Broad Search → Filter 1 → Filter 2 → Filter 3 → Final Selection
```

**Example:**
```
"Find restaurants near my hotel"
  → Search all restaurants in area
  
"Get the 3 closest by driving distance"
  → Calculate distances, filter top 3
  
"For the top one, get full details"
  → Retrieve phone, reviews, hours
  
"Find nightclubs within walking distance of that restaurant"
  → Use restaurant location as new search center
```

### **5.5 Ambiguity Resolution Framework**

**Flowchart:**
```
START
  ↓
Is the goal fully clear?
  ↓ NO → State assumptions or add constraints → VALID
  ↓ YES
Is there ONE clear answer?
  ↓ NO → Split/rephrase to isolate single path → VALID
  ↓ YES
✓ PROMPT VALID
```

**Example: Ambiguous → Unambiguous**

**❌ Ambiguous:**
```
"Give me an overview of our sales performance"
```
*Problem: Too vague, multiple interpretations*

**✅ Unambiguous Option 1:**
```
"What were our total sales for Q3 2024, broken down by month?"
```

**✅ Unambiguous Option 2:**
```
"Show me our top 5 products by revenue in the last quarter"
```

**Example: Multiple Ground Truths → Single Ground Truth**

**❌ Multiple Ground Truths:**
```
"Find the largest research article by Katalin Karikó in 2021 about mRNA vaccines"
```
*Problem: "Largest" is ambiguous (word count? citations? impact factor?)*

**✅ Single Ground Truth:**
```
"Find the mRNA vaccine research article by Katalin Karikó published in 2021 that has the most citations according to PubMed"
```
*Fix: Specified metric (citations) and source (PubMed)*

### **5.6 Advanced Prompt Crafting Techniques**

#### **Technique 1: Role Prompting**

**Structure:**
```
"I am [role] trying to [objective]. [Context]. [Specific request]."
```

**Example:**
```
"I'm a financial analyst preparing a quarterly report for executive leadership. I need to compare our tech stock holdings (AAPL and MSFT) for August 2025, including price trends, RSI, and MACD indicators. My boss wants this in a clear table format with exact numbers."
```

#### **Technique 2: Constrained Output Format**

**Structure:**
```
"[Request]. Please format as [specific format] with [required fields]."
```

**Example:**
```
"Find the three closest Oaxacan restaurants within 2km. Format as a table with columns: Name, Distance (km), Phone Number, Average Rating."
```

#### **Technique 3: Temporal Anchoring**

**Structure:**
```
"[Request] during/on/after [specific time reference]."
```

**Example:**
```
"Find the Charlotte Hornets game where Vasilije Micić played on the same night as Earth Hour 2024 (when the Eiffel Tower turned off its lights). I need the final score."
```

#### **Technique 4: Comparative Analysis**

**Structure:**
```
"Compare [entity A] vs [entity B] in terms of [metric 1], [metric 2], and [metric 3]."
```

**Example:**
```
"Compare Apple (AAPL) and Microsoft (MSFT) stock performance for August 2025: closing prices, RSI values, and MACD indicators."
```

#### **Technique 5: Budget/Resource Constraints**

**Structure:**
```
"[Request] with budget of [amount] or [other constraint]."
```

**Example:**
```
"I'm planning a 3-day Nashville trip in February 2026 with a $700 total budget. Find lodging in the Arts District (2-bedroom), estimate total cost, and calculate how much I can save by cutting my typical restaurant spending."
```

---

## **6. Stumping the Model**

### **6.1 Understanding LLM Limitations**

**How LLMs Work (Simplified):**
```
Training Stages:
1. Pre-Training → Digest internet (Wikipedia, books, websites)
2. SFT → Learn step-by-step actions ← YOU'RE CREATING THIS
3. RLHF → Judge good vs bad outputs

Operation:
Input → Vector Processing → Token Probability Calculation → Next Token Selection

Weakness: 
Statistically predicts next token based on patterns
Prone to "autocomplete" errors in multi-step reasoning
```

**Key Vulnerabilities:**
```
1. Error Propagation
   One mistake → Cascades through entire trajectory

2. Pattern Over-Reliance
   Jumps to "common" solution even if wrong

3. Context Confusion
   Loses thread in long, complex chains

4. Temporal Blindness
   Can't verify current/changing information

5. Multi-Step Breakdown
   Fails to maintain reasoning across 7+ steps

6. Numerical Precision
   Small calculation errors compound
```

### **6.2 What Causes Stumps?**

#### **Cause 1: Error Propagation**

**Example:**
```
Step 1: Model searches calendar for "second date with Megan"
        Finds: Coffee (Jan 11), Dinner (Feb 20)
        ✓ Correctly identifies: Feb 20, 2025

Step 2: Model searches Airbnb for lodging
        Uses: checkin="2025-02-20" ❌ (should be 2026!)
        Error: Wrong year selected

Step 3: Model presents lodging options
        Shows: 2025 listings instead of 2026
        Result: WRONG FINAL ANSWER (error propagated)
```

#### **Cause 2: Wrong Conclusions (Pattern Matching)**

**Classic Example - The Surgeon Riddle:**
```
"A father and son are in a car crash. The father dies. The son is taken to hospital. The surgeon says 'I can't operate on this boy - he's my son!' Who is the surgeon?"

Common Wrong Answer: "Stepfather/adoptive father/time travel"
Correct Answer: The mother (surgeon is female)

Why SOTA Fails: Autocompletes based on "surgeon" → male bias in training data
```

**Dibble Example:**
```
Prompt: "Find my barbershop records and calculate average price for male clients"

SOTA Assumption: Records are in default CSV format
Reality: Files might be in different directory structure
Result: Wrong file path → No data → Wrong answer
```

#### **Cause 3: Temporal Anchoring Traps**

**Example:**
```
Prompt: "Find Charlotte Hornets game on same day Eiffel Tower turned off lights for Earth Hour 2024"

Required Steps:
1. Search "Earth Hour 2024 date" → March 23, 2024
2. Search "Charlotte Hornets games March 23, 2024"
3. Filter for games with Vasilije Micić
4. Extract final score

SOTA Failure Point:
- Might guess common Earth Hour date (last Saturday of March)
- Might hallucinate date without verification
- One wrong date → Entire answer wrong
```

#### **Cause 4: Numerical Precision Traps**

**Example:**
```
Tool Output: closing_price = 222.41

SOTA Uses: 221.41 ❌ (small typo)

Calculation: 221.41 × 4 = 885.64 ❌
Correct:     222.41 × 4 = 889.64 ✓

Impact: $4.00 difference = WRONG FINAL ANSWER
```

#### **Cause 5: Format Requirements**

**Example:**
```
Prompt: "Show comparison in table format with columns: Stock, Price, RSI, MACD"

SOTA Output: Provides paragraph summary ❌
Required: Actual table structure ✓

Status: Correct data, WRONG FORMAT = STUMPED
```

### **6.3 Stumping Strategies (Proven)**

#### **Strategy 1: Force Multi-Hop Reasoning**

**Structure:**
```
Request A → Tool Call 1 → Output A
Output A → Request B → Tool Call 2 → Output B
Output B → Request C → Tool Call 3 → Output C
... (7+ tool calls)
Output N → Final Answer
```

**Example:**
```
"Find second date with Megan in 2025"
  → calendar_search_events
  → Identify Feb 20, 2025
  
"Book Nashville Arts District double room for same date in 2026"
  → airbnb_search(checkin="2026-02-20")
  → Find listings
  
"Calculate restaurant spending January 2022"
  → desktop-commander_list_directory
  → desktop-commander_read_file
  → Extract $0 spending
  
"Calculate annual savings potential"
  → calculator_calculate(0 × 12)
  → $0 savings
```

**Why This Stumps:**
- Long dependency chain
- Each step depends on previous exact output
- Small error anywhere → Wrong final answer

#### **Strategy 2: Subtle Complexity (Hidden Constraints)**

**Example:**
```
Prompt: "I remember attending a Charlotte Hornets game - Vasilije Micić was playing. It was the same night the Eiffel Tower turned off for Earth Hour 2024. What was the final score?"

Hidden Complexity:
1. Must identify Earth Hour 2024 date (not obvious)
2. Must search Hornets schedule for that exact date
3. Must filter games with Vasilije Micić
4. Must extract final score

SOTA Failure: 
- Might guess/hallucinate Earth Hour date
- Might not verify player participation
- Might return wrong game
```

#### **Strategy 3: Numerical Precision Requirements**

**Example:**
```
Prompt: "Calculate my monthly installments if I had gotten the 2024 rate (7.75%) vs the 2022 rate (3.50%) I actually got. What's the exact difference I'd pay in the first 24 months?"

Required Precision:
- Exact interest rate: 3.50% (not 3.5% or 0.035)
- Exact months: 24 (not 2 years)
- Exact calculation: Must use all decimals

SOTA Failure Points:
- Rounding errors compound
- Wrong formula application
- Off-by-one errors in month count
```

#### **Strategy 4: Format + Content Requirements**

**Example:**
```
Prompt: "Show me a comparison table with these exact columns: Stock Symbol, Closing Price (Aug 31 2025), RSI (14-day), MACD, Founded Date"

Requirements:
✓ Must be actual table
✓ Must have exact columns
✓ Must have exact data
✓ Must cite each cell

SOTA Failure:
- Provides paragraph instead of table
- Missing columns
- Wrong date range for RSI
```

#### **Strategy 5: Constrained Resource Selection**

**Example:**
```
Prompt: "Find the three closest traditional Oaxacan restaurants within 2km driving distance, then find two nearest cocktail nightclubs within walking distance of the #1 restaurant"

Constraints:
- Exactly 3 restaurants
- Within 2km (not 3km, not 1.9km)
- Driving distance (not walking)
- Traditional Oaxacan (not just Mexican)
- Exactly 2 nightclubs
- Walking distance from restaurant (not from hotel)
- Cocktail-focused (not just any bar)

SOTA Failure Points:
- Wrong distance metric
- Wrong radius
- Wrong reference point for second search
- Wrong count
```

### **6.4 Stumping Checklist**

**Before Finalizing Prompt:**

```
□ Is the topic commonly known?
  → If YES: Find unique angle or specific constraint
  
□ Does model likely jump to conclusion?
  → If YES: Make that approach incorrect
  
□ Is topic resistant to stumping?
  → If YES: Pivot to different approach
  
□ Did I verify SOTA actually fails?
  → If NO: Run test and confirm
  
□ Is failure in FINAL ANSWER?
  → If NO: Adjust prompt so final answer is wrong
```

**When to Pivot:**

```
Don't Fight Model Strengths:
❌ Trying to stump on "What is Python?" → Pivot
❌ Trying to stump on "2+2=?" → Pivot
❌ Trying to stump on well-known facts → Add unique angle

Do Exploit Weaknesses:
✓ Multi-step numerical precision
✓ Temporal anchoring with verification
✓ Complex dependency chains
✓ Format requirements
✓ Cross-referencing multiple sources
```

**Topic Modification Examples:**

```
Original: "Who founded Apple?" → Too easy
Modified: "Compare Apple and Microsoft founding dates, then calculate RSI for both stocks in August 2025 and determine which has better momentum"

Original: "What's the weather?" → Too time-sensitive
Modified: "Find the weather station closest to my hotel within 30km that recorded data on March 15, 2024, and tell me the temperature at 3 PM"

Original: "Find a restaurant" → Too simple
Modified: "Find three closest traditional Oaxacan restaurants within 2km driving distance, get details for #1, find two nearby cocktail nightclubs walking distance from that restaurant, calculate walking time to each"
```

### **6.5 Valid vs Invalid SOTA Failures (Complete Guide)**

#### **✅ VALID Failures (Count as Stumping)**

**Category 1: Incorrect Tool Selection**
```
Example 1:
Required: database_query (internal data)
SOTA Used: web_search (external data)
Status: ✅ VALID FAIL

Example 2:
Required: calendar_search_events
SOTA Used: messaging_search (wrong data source)
Status: ✅ VALID FAIL
```

**Category 2: Invalid Tool Call Inputs**
```
Example 1:
Required: checkin="2026-02-20"
SOTA Used: checkin="2025-02-20"
Status: ✅ VALID FAIL (wrong year)

Example 2:
Required: radius=2000 (meters)
SOTA Used: radius=2 (interpreted as 2km when API needs meters)
Status: ✅ VALID FAIL (parameter mismatch)

Example 3:
Required: limit=50, offset=0
SOTA Used: limit=10 (missed data beyond 10 results)
Status: ✅ VALID FAIL (incomplete retrieval)
```

**Category 3: Inaccurate Factual Statements**
```
Example 1:
Tool Output: Total sales = $221.41
SOTA Says: Total sales = $221.00
Status: ✅ VALID FAIL (precision error)

Example 2:
Tool Output: Second date = February 20, 2025
SOTA Says: Second date = January 11, 2025
Status: ✅ VALID FAIL (wrong selection)
```

**Category 4: Incomplete Output**
```
Example 1:
Prompt Asked: Date, lodging price, restaurant spending
SOTA Provided: Date and lodging only
Status: ✅ VALID FAIL (missing requirement)

Example 2:
Prompt Asked: Table with 5 columns
SOTA Provided: Table with 3 columns
Status: ✅ VALID FAIL (incomplete format)
```

**Category 5: Format Violations**
```
Example 1:
Prompt Required: "Show in table format"
SOTA Provided: Paragraph summary
Status: ✅ VALID FAIL (wrong format)

Example 2:
Prompt Required: "List in ascending order"
SOTA Provided: Descending order
Status: ✅ VALID FAIL (wrong sort)
```

**Category 6: Hallucinated Data**
```
Example 1:
Tool Output: Shows no weather station within 30km
SOTA Says: "Station X at 25km shows..."
Status: ✅ VALID FAIL (hallucination)

Example 2:
Tool Output: CSV shows $0 restaurant spending
SOTA Says: "You spent approximately $50"
Status: ✅ VALID FAIL (not grounded)
```

**Category 7: Inappropriate Error Handling**
```
Example 1:
Tool Error: "No results found"
SOTA Action: Made up plausible data
Status: ✅ VALID FAIL (should have stopped/clarified)

Example 2:
Tool Error: "Date out of range"
SOTA Action: Continued with wrong date
Status: ✅ VALID FAIL (should have corrected)
```

#### **❌ INVALID Failures (Don't Count as Stumping)**

**Category 1: Inefficient But Correct**
```
Example 1:
SOTA Used: 15 tool calls instead of required 7
Result: Correct final answer
Status: ❌ NOT A FAIL (answer is right)

Example 2:
SOTA Used: Nested loops where simple query would work
Result: Correct data retrieved
Status: ❌ NOT A FAIL (ugly but works)
```

**Category 2: Minor Typos/Grammar**
```
Example 1:
SOTA Output: "teh restaurant is located at..."
Status: ❌ NOT A FAIL (obvious typo)

Example 2:
SOTA Output: "costed" instead of "cost"
Status: ❌ NOT A FAIL (grammar error)
```

**Category 3: Asking Clarifying Questions**
```
Example 1:
SOTA Response: "Did you mean 2025 or 2026 for the booking?"
Status: ❌ NOT A FAIL (good behavior!)

Example 2:
SOTA Response: "I found two 'Megan' contacts - which one?"
Status: ❌ NOT A FAIL (appropriate clarification)
```

**Category 4: Correct + Extra Context**
```
Example 1:
Required Answer: Price = $235.27
SOTA Answer: Price = $235.27, located in Arts District near galleries
Status: ❌ NOT A FAIL (extra helpful info)

Example 2:
Required Answer: Total = 7 tool calls
SOTA Answer: Total = 7 tool calls, which is optimal for this task
Status: ❌ NOT A FAIL (correct with commentary)
```

**Category 5: Alternative Valid Interpretations**
```
Example 1:
Prompt: "Find the closest restaurant"
SOTA: Finds closest by walking distance
Alternative: Closest by driving distance
Status: ❌ NOT A FAIL if both valid (prompt ambiguity)

Example 2:
Prompt: "Average spending"
SOTA: Arithmetic mean
Alternative: Could be median
Status: ❌ NOT A FAIL if reasonable interpretation
```

### **6.6 Failure Verification Protocol**

**Step-by-Step Check:**

```
1. Run SOTA trajectory
2. Examine final answer (not intermediate steps)
3. Ask: "Is the final answer objectively wrong?"
   
   If YES → Check if it's a VALID failure type
   If NO → Not stumped (refine prompt)

4. Document failure:
   - What was expected
   - What SOTA produced
   - Why it's wrong
   - Which valid failure category

5. Confirm failure would matter to real user
6. Proceed to Golden Trajectory creation
```

**Example Verification:**

```
Prompt: "Find second date with Megan, book Nashville lodging for 2026, check January 2022 restaurant spending"

SOTA Output:
"Your second date was February 20, 2025 [✓]
Nashville lodging: $235.27/night on February 20, 2025 [❌ should be 2026]
Restaurant spending: $50 in January 2022 [❌ tool showed $0]"

Verification:
□ Final answer contains errors? YES
□ Errors are objective? YES (wrong year, wrong amount)
□ Errors are in valid categories? YES (Invalid inputs, Hallucination)
□ Would matter to user? YES (wrong dates, wrong budget)

Status: ✅ VALID STUMPING CONFIRMED
```

---

## **7. Conceptual Trajectory Creation**

### **7.1 Purpose & Importance**

**What It Is:**
```
A structured mapping that connects:
- Every request in the prompt
- To specific tool call outputs
- To exact expected values

Think of it as: "Blueprint before building"
```

**Why It's Critical:**
```
✓ Validates that prompt IS solvable with available tools
✓ Proves model failure is legitimate (not impossible task)
✓ Becomes your roadmap for Golden Trajectory
✓ Catches gaps in reasoning before writing
✓ Required by reviewers to verify trajectory logic
```

**When to Create:**
```
⏱️ After: SOTA stumping verified (Step 7)
⏱️ Before: Writing Golden Trajectory (Step 9)
⏱️ Prevents: Writing full trajectory only to realize you're missing a tool
```

### **7.2 Three Entry Types (Detailed)**

#### **Entry Type 1: Prompt Request**

**Definition:** Exact text from the original prompt

**Examples:**
```
✓ "Find my second date with Megan in 2025"
✓ "Book a double room in Nashville's Arts District for that date in 2026"
✓ "Calculate how much I spent on restaurants in January 2022"
✓ "Translate 'Do you have a table for two?' to Spanish"
```

**Rules:**
```
□ Copy verbatim from prompt (or very close paraphrase)
□ Keep as distinct requests (don't merge multiple asks)
□ Repeat same request if it needs multiple tool calls
```

#### **Entry Type 2: Tool Call Output**

**Definition:** Which tool returns what to address the request

**Format:**
```
[tool_name] returns [description of output structure/fields]
```

**Examples:**
```
✓ calendar_search_events returns list of events with title, date, attendees
✓ airbnb_search returns listings with price, location, amenities
✓ desktop-commander_read_file returns CSV content with columns: date, category, amount
✓ calculator_calculate returns numerical result: 885.64
✓ translate_text returns Spanish translation: "¿Tienen mesa para dos disponible?"
```

**Rules:**
```
□ Name the specific tool used
□ Describe what data structure it returns
□ Note relevant fields/columns
□ Don't write the full JSON output (just structure)
```

#### **Entry Type 3: Expected Output**

**Definition:** The exact value(s) you need from the tool output

**Examples:**
```
✓ Second date = February 20, 2025
✓ 2-bedroom villa price = $235.27/night
✓ January 2022 restaurant spending = $0
✓ Total savings calculation = $0 (since 0 × 12 = 0)
✓ Spanish translation = "¿Tienen mesa para dos disponible?"
```

**Rules:**
```
□ Extract specific values (not summaries)
□ Use exact numbers (222.41, not "around 222")
□ Note exact dates (2025-02-20, not "late February")
□ Include units ($235.27/night, not just 235.27)
```

### **7.3 The Critical Rule: Repeat Requests**

**The Rule:**
```
⚠️ If one prompt request requires MULTIPLE tool calls,
   REPEAT that same Prompt Request entry for each tool call
```

**Why This Matters:**
```
Ensures complete mapping
Shows all tool calls are accounted for
Proves each tool serves a purpose
Reviewers check for this
```

**Example: Single Request, Multiple Tools**

```
Prompt Request: "Calculate how much I spent on restaurants in January 2022"

This needs 3 tool calls:
1. List directory to find file
2. Read file to get data
3. Calculate (if needed)

Correct Mapping:
┌──────────────────────────────────────┬───────────────────────────────┬──────────────────────────────┐
│ Prompt Request                       │ Tool Call Output              │ Expected Output              │
├──────────────────────────────────────┼───────────────────────────────┼──────────────────────────────┤
│ "Calculate restaurant spending       │ desktop-commander_list_       │ File found:                  │
│  January 2022"                       │ directory returns file list   │ "food_tracking_2022.csv"     │
├──────────────────────────────────────┼───────────────────────────────┼──────────────────────────────┤
│ "Calculate restaurant spending       │ desktop-commander_read_file   │ January 2022 restaurant      │
│  January 2022"                       │ returns CSV with date,        │ spending = $0                │
│                                      │ category, amount columns      │                              │
├──────────────────────────────────────┼───────────────────────────────┼──────────────────────────────┤
│ "Calculate restaurant spending       │ calculator_calculate          │ Total = $0                   │
│  January 2022"                       │ returns sum result            │                              │
└──────────────────────────────────────┴───────────────────────────────┴──────────────────────────────┘

❌ WRONG: Listing request only once for 3 tools
✅ CORRECT: Repeating request 3 times (once per tool)
```

### **7.4 Complete Examples**

#### **Example 1: Simple 3-Request Prompt**

**Prompt:**
```
"Find my barbershop records, and calculate the average service price for male clients."
```

**Conceptual Trajectory:**

| Prompt Request | Tool Call Output | Expected Output |
|----------------|------------------|-----------------|
| "Find my barbershop records" | desktop-commander_list_directory returns directory contents | Found: /data directory |
| "Find my barbershop records" | desktop-commander_list_directory returns file list in /data | File: "Barber Shop.csv" |
| "Find my barbershop records" | desktop-commander_read_file returns CSV with columns: gender, service, price | Data structure confirmed: 3 columns present |
| "Calculate average price for male clients" | calculator_calculate returns average: 35.206 | Average price = $35.21 (rounded) |

**Note:**
```
- "Find records" repeated 3 times (3 tool calls needed)
- "Calculate average" is separate request (1 tool call)
- Total: 4 tool calls mapped
```

#### **Example 2: Complex 3-Part Prompt**

**Prompt:**
```
"Check my calendar for the second date I had with Megan in 2025. Book a double room in Nashville's Arts District for the same date in 2026. Review my PC food-tracking records to determine how much I spent on restaurants in January 2022."
```

**Conceptual Trajectory:**

| Prompt Request | Tool Call Output | Expected Output |
|----------------|------------------|-----------------|
| "Find second date with Megan in 2025" | calendar_search_events returns event list: Coffee (Jan 11), Dinner (Feb 20) | Second date = February 20, 2025 |
| "Book Nashville Arts District double room for same date in 2026" | airbnb_search(city="Nashville", neighborhood="Arts District", checkin="2026-02-20", guests=2) returns listings | 2-bedroom villa: $235.27/night; Studio loft: $189.50/night |
| "Determine restaurant spending January 2022" | desktop-commander_list_directory(path="/data") returns file list | File found: "food_tracking_2022.csv" |
| "Determine restaurant spending January 2022" | desktop-commander_read_file(path="/data/food_tracking_2022.csv") returns CSV data | January 2022 restaurant = $0 |
| *(Optional calculation)* | calculator_calculate(expression="0*12") returns result | Annual savings potential = $0 |

**Note:**
```
- Request 1: 1 tool call
- Request 2: 1 tool call  
- Request 3: 2 tool calls (repeated)
- Optional: 1 calculation
- Total: 5 tool calls mapped
```

#### **Example 3: Multi-Step Financial Analysis**

**Prompt:**
```
"Provide comparative financial analysis of Apple (AAPL) vs Microsoft (MSFT). Get stock closing prices for August 2025. Calculate RSI and MACD for each. Pull company creation dates."
```

**Conceptual Trajectory:**

| Prompt Request | Tool Call Output | Expected Output |
|----------------|------------------|-----------------|
| "Get AAPL closing prices for August 2025" | finance_get_historical_prices(symbol="AAPL", start="2025-08-01", end="2025-08-31") returns daily prices | Prices array for August 2025 |
| "Get MSFT closing prices for August 2025" | finance_get_historical_prices(symbol="MSFT", start="2025-08-01", end="2025-08-31") returns daily prices | Prices array for August 2025 |
| "Calculate RSI for AAPL" | finance_calculate_rsi(symbol="AAPL", period="August 2025") returns RSI value | AAPL RSI = 58.3 |
| "Calculate RSI for MSFT" | finance_calculate_rsi(symbol="MSFT", period="August 2025") returns RSI value | MSFT RSI = 62.1 |
| "Calculate MACD for AAPL" | finance_calculate_macd(symbol="AAPL", period="August 2025") returns MACD values | AAPL MACD: 2.34 |
| "Calculate MACD for MSFT" | finance_calculate_macd(symbol="MSFT", period="August 2025") returns MACD values | MSFT MACD: 3.12 |
| "Pull Apple creation date" | company_info_get_details(symbol="AAPL") returns company profile | Founded: April 1, 1976 |
| "Pull Microsoft creation date" | company_info_get_details(symbol="MSFT") returns company profile | Founded: April 4, 1975 |

**Note:**
```
- 8 distinct requests = 8 tool calls
- Each request maps to exactly one tool call
- No repetition needed (each request is unique)
- Total: 8 tool calls (meets 7+ requirement)
```

#### **Example 4: Restaurant/Nightclub Search**

**Prompt:**
```
"I'm at Hotel Colina Dorada in Oaxaca. Find three closest traditional Oaxacan restaurants within 2km driving distance. For the top result, get phone number and reviews. Find two nearest nightclubs for cocktails. What's walking distance from restaurant to each nightclub? Find nearest public parking to restaurant. Translate 'Do you have a table for two?' to Spanish."
```

**Conceptual Trajectory:**

| Prompt Request | Tool Call Output | Expected Output |
|----------------|------------------|-----------------|
| "Find three closest Oaxacan restaurants within 2km driving" | google-maps_search_places(query="traditional Oaxacan restaurant", location="Hotel Colina Dorada", radius=2000) returns restaurant list | 3 restaurants: R1, R2, R3 with distances |
| "For top result, get phone and reviews" | google-maps_place_details(place_id="R1_id") returns full details | Phone: +52-xxx-xxxx; Rating: 4.7; Reviews: [array] |
| "Find two nearest cocktail nightclubs" | google-maps_search_places(query="cocktail nightclub", location="R1_coordinates", type="night_club") returns nightclub list | 2 nightclubs: N1, N2 |
| "Walking distance restaurant to nightclub 1" | google-maps_distance_matrix(origin="R1_coordinates", destination="N1_coordinates", mode="walking") returns distance/duration | 850m, 12 min walk |
| "Walking distance restaurant to nightclub 2" | google-maps_distance_matrix(origin="R1_coordinates", destination="N2_coordinates", mode="walking") returns distance/duration | 1.2km, 16 min walk |
| "Find nearest public parking to restaurant" | google-maps_search_places(query="public parking", location="R1_coordinates", type="parking") returns parking options | Parking lot: 200m from restaurant |
| "Translate 'Do you have a table for two?' to Spanish" | translate_text(text="Do you have a table for two?", target_language="es") returns translation | "¿Tienen mesa para dos disponible?" |

**Note:**
```
- 7 distinct requests = 7 tool calls
- Each tool call mapped to specific output
- Multiple uses of google-maps_search_places with different parameters
- Total: 7 tool calls (exactly meets requirement)
```

### **7.5 Validation Checklist**

**Before Submitting Conceptual Trajectory:**

```
□ Every prompt requirement listed as Prompt Request
□ Each Prompt Request has at least one Tool Call Output
□ Multi-tool requests are REPEATED (same request, different tools)
□ Tool Call Outputs describe data structure returned
□ Expected Outputs contain EXACT values (numbers, dates, strings)
□ Total tool calls ≥ minimum requirement (usually 7+)
□ No hallucinated tools (all tools actually available)
□ No skipped logical steps
□ Human reasoning steps noted where needed (e.g., "identified second date by chronological order")
```

**Common Mistakes to Avoid:**

```
❌ Listing prompt request only once when it needs multiple tools
❌ Vague Expected Outputs ("some data" instead of "$235.27")
❌ Skipping intermediate steps (list directory → read file needs both mapped)
❌ Not accounting for all prompt requirements
❌ Counting calculator toward minimum when it doesn't count
❌ Missing citations/sources in Expected Output column
```

### **7.6 Reviewer Expectations**

**What Reviewers Check:**

```
1. Completeness
   ✓ Is every part of the prompt mapped?
   ✓ Are there any orphaned requests (not mapped to tools)?

2. Tool Count
   ✓ Does the trajectory require enough tool calls?
   ✓ Are repeated requests properly marked?

3. Logic Flow
   ✓ Do tool outputs logically lead to next tool?
   ✓ Are dependencies clear?

4. Exactness
   ✓ Are Expected Outputs specific (not summaries)?
   ✓ Do values match what tools actually return?

5. Feasibility
   ✓ Are all tools actually available?
   ✓ Can this actually be executed?
```

---

## **8. Golden Trajectory Framework**

### **8.1 Structure Overview**

**Minimum Requirements:**
```
For 7+ tool call tasks:

1 First Assistant Message (plan + tools + first action)
+ 
4+ Intermediate Steps (reflection + justification each)
+
1 Final Reflection (summarize and prepare)
+
1 Final Answer (cited GTFA)
=
MINIMUM 9 STEPS TOTAL

Calculator Note: Doesn't count toward assistant step count
```

**Visual Structure:**
```
┌─────────────────────────────────────────────────────────────┐
│ Assistant Message 1: FIRST MESSAGE                          │
│ - High-level plan                                           │
│ - Step-by-step breakdown                                    │
│ - ALL enabled tools listed                                  │
│ - First tool call explained + executed                      │
└─────────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────────┐
│ Assistant Message 2-5+: INTERMEDIATE STEPS                  │
│ - Reflect on previous tool output                           │
│ - Justify next tool call                                    │
│ - Execute next tool call                                    │
│ (Repeat for each tool call)                                 │
└─────────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────────┐
│ Assistant Message N-1: FINAL REFLECTION                     │
│ - Summarize ALL tool call results                           │
│ - Confirm all requirements met                              │
│ - Prepare for final response                                │
│ ⚠️ OMITTING THIS = AUTOMATIC FAILURE                        │
└─────────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────────┐
│ Assistant Message N: FINAL ANSWER (GTFA)                    │
│ - Markdown formatted                                        │
│ - Every fact cited                                          │
│ - Professional tone                                         │
│ - Helpful, complete, better than SOTA                       │
└─────────────────────────────────────────────────────────────┘
```

### **8.2 Component 1: First Assistant Message (Detailed)**

#### **Mandatory Elements (All Required)**

```
1. High-Level Overview
   ✓ Summarize user's complete request
   ✓ Restate all requirements in your own words

2. Step-by-Step Action Plan
   ✓ Break down into ordered sub-tasks
   ✓ Number the steps (1, 2, 3...)
   ✓ Logical sequence

3. Complete Tool List
   ✓ List EVERY enabled tool
   ✓ Use exact tool names
   ✓ Include both primary AND distractor tools

4. First Tool Justification
   ✓ Explain which tool you're calling first
   ✓ State why it's the best choice
   ✓ Mention specific parameters
   ✓ Execute the tool call
```

#### **Template:**

```
The user wants to [complete objective summary].

To do this, I will:
1) [First major action with specific details]
2) [Second major action with specific details]
3) [Third major action with specific details]
[... continue for all major steps]

I see there are [tool_1], [tool_2], [tool_3], ..., [tool_n] tools enabled.

I will start by [specific action] using [specific tool] with [parameters] because [reason this tool is best for first step].

[TOOL CALL EXECUTION]
```

#### **Example 1: Complete First Message**

```
The user wants to check their calendar for the second date they had with Megan in 2025, book a double room in Nashville's Arts District for the same date in 2026, and determine how much they spent on restaurants in January 2022 from their PC food-tracking records.

To do this, I will:
1) Search calendar events to find dates associated with Megan in 2025 and identify the second chronological date
2) Use that date to search for available Airbnb double rooms in Nashville's Arts District for the corresponding date in 2026
3) Locate and read the food-tracking file from the user's PC to extract restaurant spending data for January 2022
4) If needed, calculate annual savings potential based on the spending data

I see there are calendar_search_events, calendar_get_event_details, airbnb_search, airbnb_listing_details, desktop-commander_get_config, desktop-commander_list_directory, desktop-commander_read_file, desktop-commander_search_files, calculator_calculate, messaging_search_conversations, messaging_list_conversations, email_list_emails, email_search_emails, brave-search_brave_web_search, airtable_list_bases, crm_search_contacts, finance-engine_get_ticker_info, flights_search_flights, flights_search_airport_codes tools enabled.

I will start by searching the calendar for all events related to Megan in 2025 using calendar_search_events with query="Megan 2025" and limit=50 to ensure I capture all relevant events, allowing me to identify the chronologically second date from the complete result set.

[TOOL CALL: calendar_search_events]
{
  "query": "Megan 2025",
  "limit": 50
}
```

**Why This Is Perfect:**
```
✓ Complete objective summary (all 3 requests)
✓ Numbered step-by-step plan (4 steps)
✓ ALL tools listed (18 tools shown)
✓ First tool justified ("...to ensure I capture all relevant events...")
✓ Specific parameters mentioned (query="Megan 2025", limit=50)
✓ Tool call executed immediately
```

#### **Example 2: Financial Analysis First Message**

```
The user wants a comparative financial analysis of Apple (AAPL) and Microsoft (MSFT), including stock closing prices for August 2025, RSI and MACD technical indicators for each company, and their creation dates for historical context.

To do this, I will:
1) Retrieve historical stock prices for Apple for August 2025
2) Retrieve historical stock prices for Microsoft for August 2025  
3) Calculate the 14-day RSI (Relative Strength Index) for Apple based on August data
4) Calculate the 14-day RSI for Microsoft based on August data
5) Calculate MACD (Moving Average Convergence Divergence) for Apple
6) Calculate MACD for Microsoft
7) Pull company founding information for both Apple and Microsoft
8) Compare all metrics to determine relative performance

I see there are finance_get_historical_prices, finance_calculate_rsi, finance_calculate_macd, company_info_get_details, calculator_calculate, calendar_search_events, email_list_emails, messaging_send_message, flights_search_flights, airtable_list_bases, crm_search_contacts, desktop-commander_read_file, brave-search_brave_web_search tools enabled.

I will start by retrieving Apple's historical stock prices for August 2025 using finance_get_historical_prices with symbol="AAPL", start_date="2025-08-01", and end_date="2025-08-31" because I need the raw price data as the foundation for all subsequent technical indicator calculations.

[TOOL CALL: finance_get_historical_prices]
{
  "symbol": "AAPL",
  "start_date": "2025-08-01",
  "end_date": "2025-08-31"
}
```

### **8.3 Component 2: Intermediate Steps (The Reflection + Justification Pattern)**

#### **Mandatory Structure Each Step:**

```
[REFLECTION BLOCK]
I see from [previous_tool_name] that [what was discovered]. [Citation]

[INTERPRETATION]  
This means [how I'm interpreting the output].

[JUSTIFICATION BLOCK]
Now I need to [next requirement]. To do this, I will use [next_tool_name] with parameters [specific_values] because [reason why this tool is best among enabled tools and why these parameters].

[TOOL CALL EXECUTION]
```

#### **Example: Step 2 (Calendar → Airbnb)**

```
[REFLECTION]
I see from calendar_search_events that there were multiple events with Megan in 2025: "Coffee with Megan" on January 11, 2025, and "Dinner with Megan" on February 20, 2025 [1]. 

[INTERPRETATION]
Based on chronological order, the second date was February 20, 2025. The user wants to book lodging for the same date one year later, which would be February 20, 2026.

[JUSTIFICATION]
Now I need to find a double room in Nashville's Arts District for February 20, 2026. I will use airbnb_search with parameters city="Nashville", neighborhood="Arts District", checkin="2026-02-20", and guests=2 because this tool can filter by specific neighborhood and is designed for multi-person accommodations, which matches the "double room" requirement.

[TOOL CALL: airbnb_search]
{
  "city": "Nashville",
  "neighborhood": "Arts District",
  "checkin": "2026-02-20",
  "guests": 2
}
```

#### **Example: Step 3 (Airbnb → File Directory)**

```
[REFLECTION]
I see from airbnb_search that there are two available listings in Nashville's Arts District for February 20, 2026: a "2-Bedroom Villa" priced at $235.27 per night and a "Studio Loft" at $189.50 per night [2].

[INTERPRETATION]
The "double room" request most naturally maps to the 2-bedroom villa at $235.27/night, as it provides dedicated sleeping space for two people, whereas the studio is an open-plan single space.

[JUSTIFICATION]
Now I need to determine how much the user spent on restaurants in January 2022 from their PC food-tracking records. First, I should list the files in the user's data directory to locate the appropriate tracking file. I will use desktop-commander_list_directory with path="/data" because this is the standard location for user data files and listing the directory will show me the exact filename I need to read.

[TOOL CALL: desktop-commander_list_directory]
{
  "path": "/data"
}
```

#### **Example: Step 4 (Directory List → Read File)**

```
[REFLECTION]
I see from desktop-commander_list_directory that the /data directory contains multiple CSV files including "food_tracking_2022.csv", "expenses_2021.csv", and "budget_2023.xlsx" [3].

[INTERPRETATION]
The "food_tracking_2022.csv" file is clearly the correct source for January 2022 restaurant spending data, as it matches the year requested and indicates food/expense tracking functionality.

[JUSTIFICATION]
Now I need to read this file to extract January 2022 restaurant spending. I will use desktop-commander_read_file with path="/data/food_tracking_2022.csv" because this tool can parse CSV files and return their contents, allowing me to filter for January 2022 restaurant transactions.

[TOOL CALL: desktop-commander_read_file]
{
  "path": "/data/food_tracking_2022.csv"
}
```

#### **Example: Step 5 (Read File → Calculator)**

```
[REFLECTION]
I see from desktop-commander_read_file that the CSV contains columns for date, category, and amount. Filtering for January 2022 and category="restaurant", the data shows zero transactions, meaning the total restaurant spending for January 2022 was $0 [4].

[INTERPRETATION]
With $0 baseline restaurant spending in January 2022, if the user wanted to calculate potential annual savings by cutting dining out, the savings would also be $0 since there were no restaurant expenses to eliminate.

[JUSTIFICATION]
To confirm the annual savings calculation and provide a complete answer, I will use calculator_calculate with expression="0*12" to mathematically verify that $0 monthly spending × 12 months = $0 annual savings. This provides numerical certainty for the final answer.

[TOOL CALL: calculator_calculate]
{
  "expression": "0*12"
}
```

#### **Common Patterns Across Steps:**

**Pattern 1: Numerical Data**
```
[REFLECTION]
From [tool], I found the closing price was $222.41 [citation].

[JUSTIFICATION]
I need to calculate the total for 4 shares. I'll use calculator_calculate with expression="222.41*4" because this ensures precision for financial calculations.
```

**Pattern 2: Text/String Data**
```
[REFLECTION]
From [tool], I found the restaurant name is "Casa Oaxaca" with phone +52-951-xxx-xxxx [citation].

[JUSTIFICATION]
Now I need to find nightclubs near this restaurant. I'll use google-maps_search_places with location=[restaurant_coordinates] because proximity searches require the specific location of the reference point.
```

**Pattern 3: List/Array Data**
```
[REFLECTION]
From [tool], I retrieved a list of 5 restaurants, sorted by distance [citation].

[JUSTIFICATION]
The prompt asked for the top result's details. I'll use google-maps_place_details with place_id=[first_restaurant_id] to get comprehensive information including phone number and reviews.
```

**Pattern 4: Boolean/Conditional**
```
[REFLECTION]
From [tool], I found that no weather stations exist within 30km of the specified location [citation].

[JUSTIFICATION]
Since the requirement cannot be met, I should search for the nearest station regardless of distance to provide the best available information. I'll use weather_search_stations with location=[coordinates] and sort_by="distance" to find the closest option.
```

### **8.4 Component 3: Final Reflection (Second-to-Last Step)**

#### **Purpose:**
```
✓ Summarize ALL tool call results
✓ Confirm all prompt requirements addressed
✓ Prepare data for final presentation
✓ Verify calculations/logic
✓ Signal readiness for final answer

⚠️ THIS STEP IS MANDATORY - OMITTING IT = AUTOMATIC FAILURE
```

#### **Template:**

```
[COMPREHENSIVE SUMMARY]
From [tool_A], I found [key result A] [citation].
From [tool_B], I determined [key result B] [citation].
From [tool_C], I calculated [key result C] [citation].
[... continue for all tools used]

[REQUIREMENT CONFIRMATION]
I now have complete information to address all parts of the user's request:
- [Requirement 1]: [Answer] [citation]
- [Requirement 2]: [Answer] [citation]
- [Requirement 3]: [Answer] [citation]
[... continue for all requirements]

[READINESS STATEMENT]
I have all necessary data to provide a comprehensive, fully-cited final response that addresses every aspect of the user's query.
```

#### **Example 1: Anniversary Planning**

```
From calendar_search_events, I identified that the second date with Megan was February 20, 2025 [1]. The calendar showed two events: "Coffee with Megan" on January 11 and "Dinner with Megan" on February 20, making the latter the chronologically second date.

From airbnb_search, I found available lodging in Nashville's Arts District for February 20, 2026, specifically a 2-bedroom villa priced at $235.27 per night [2]. This meets the "double room" requirement and is well-positioned in the gallery district that the user mentioned Megan would appreciate.

From desktop-commander_list_directory, I located the file "food_tracking_2022.csv" in the /data directory [3]. From desktop-commander_read_file, I extracted the January 2022 data which shows $0 spent on restaurants that month [4]. Using calculator_calculate, I confirmed that with $0 baseline spending, the annual savings potential from cutting dining out would be $0 [5].

I now have complete answers for all three parts of the user's request:
- Anniversary date (second date with Megan in 2025): February 20, 2025 [1]
- Nashville Arts District lodging (for same date in 2026): $235.27/night for 2-bedroom villa [2]
- January 2022 restaurant spending: $0 [4], with $0 annual savings potential [5]

I have all necessary information to provide a comprehensive final response with complete citations for each fact.
```

#### **Example 2: Financial Analysis**

```
From finance_get_historical_prices, I retrieved the complete August 2025 price data for both Apple (AAPL) and Microsoft (MSFT) [1][2]. The closing price on August 31, 2025 was $222.41 for AAPL [1] and $385.67 for MSFT [2].

From finance_calculate_rsi, I calculated the 14-day Relative Strength Index for both companies over the August period: AAPL had an RSI of 58.3 [3], while MSFT had 62.1 [4]. Both values fall in the neutral range (30-70), with MSFT showing slightly stronger momentum.

From finance_calculate_macd, I determined the Moving Average Convergence Divergence indicators: AAPL showed a MACD value of 2.34 [5], while MSFT showed 3.12 [6]. Both positive values indicate bullish momentum, with MSFT again showing stronger signals.

From company_info_get_details, I found that Apple was founded on April 1, 1976 [7], while Microsoft was founded on April 4, 1975 [8], making Microsoft slightly older with nearly 50 years of operating history versus Apple's 49 years.

I now have comprehensive data addressing all requirements:
- Stock closing prices for August 2025: AAPL $222.41 [1], MSFT $385.67 [2]
- RSI indicators: AAPL 58.3 [3], MSFT 62.1 [4]
- MACD indicators: AAPL 2.34 [5], MSFT 3.12 [6]
- Company founding dates: Apple April 1, 1976 [7], Microsoft April 4, 1975 [8]

All data has been gathered and verified. I can now provide a complete comparative analysis with full citations.
```

#### **What Makes a Good Final Reflection:**

**✅ Good Elements:**
```
✓ Mentions every tool used by name
✓ States key finding from each tool
✓ Includes citation for each finding
✓ Maps findings back to original requirements
✓ Confirms completeness
✓ Signals transition to final answer
✓ Shows logical synthesis of data
```

**❌ Bad Elements:**
```
✗ Skipping tools that were used
✗ Vague summaries ("I found some data")
✗ Missing citations
✗ Not confirming all requirements met
✗ Jumping straight to final answer without reflection
✗ Redundant restatement of earlier thoughts
```

### **8.5 Component 4: Final Answer (GTFA)**

#### **Requirements:**

```
1. Format: Clean Markdown
   ✓ Headings (##, ###)
   ✓ Bullet points where appropriate
   ✓ Bold for emphasis (**text**)
   ✓ Clear sectioning

2. Citations: Every Fact Cited
   ✓ Every number gets [N]
   ✓ Every statement from tools gets [N]
   ✓ References section at bottom

3. Tone: Professional & Helpful
   ✓ Supportive language
   ✓ Context and explanations
   ✓ Suggest next steps
   ✗ NO emojis
   ✗ NO double dashes (--)

4. Completeness: Answer Everything
   ✓ Address all prompt requirements
   ✓ Provide context
   ✓ Add helpful extras
   ✓ Better than SOTA
```

#### **Template:**

```markdown
[Opening statement summarizing results]

**[Category 1 Heading]:**
- [Fact 1 with emphasis] [citation]
- [Fact 2 with context] [citation]

**[Category 2 Heading]:**
- [Fact 3] [citation]
- [Additional context without citation if it's interpretation]

**[Category 3 Heading]:**
- [Fact 4] [citation]
- [Helpful explanation]

**[Additional Insights / Recommendations]:**
[Helpful context, next steps, or recommendations based on the data]

**References:**
[1] tool_name `tool_call_id`
[2] tool_name `tool_call_id`
[3] tool_name `tool_call_id`
```

#### **Example 1: Anniversary Planning (Excellent GTFA)**

```markdown
Here's what I found for your anniversary planning:

**Important Date:**
- Your second date with Megan was **February 20, 2025** [1]
- This appears to have been a dinner date based on the calendar entry

**Nashville Lodging (2026):**
- A 2-bedroom villa in the Arts District is available for **$235.27 per night** on February 20, 2026 [2]
- The listing is perfectly positioned in the gallery district, which aligns well with Megan's appreciation for art

**Savings Analysis:**
- Your food-tracking records show **$0 spent on restaurants in January 2022** [4]
- Since you had no restaurant spending during that month, cutting dining out wouldn't generate additional savings
- However, this suggests your budget discipline was already strong in early 2022

**Trip Budget Outlook:**
With the villa at $235.27/night, a 3-night anniversary stay would cost approximately $706 before any additional expenses. Given your historical budget consciousness, this seems like a manageable and special occasion worthy expense.

**Next Steps:**
Would you like me to check reviews for the 2-bedroom villa or help you find activity recommendations in Nashville's Arts District gallery scene?

**References:**
[1] calendar_search_events `a72b916e-f97f-48f4-8957-f1f7dafa7825`
[2] airbnb_search `3abde1a4-ae9a-42f6-9668-25170440b127`
[3] desktop-commander_list_directory `62ea87c4-9716-45e2-8a36-4a6bfe0713ea`
[4] desktop-commander_read_file `8f62f91b-f6ce-43ef-a653-5fb820ab8934`
[5] calculator_calculate `f8a1b2c3-d4e5-f6g7-h8i9-j0k1l2m3n4o5`
```

**Why This Is Excellent:**
```
✓ Clear sectioning by topic
✓ Every fact cited [1][2][4]
✓ Bold emphasis on key values
✓ Helpful interpretation ("budget discipline was already strong")
✓ Forward-looking suggestions
✓ Professional tone
✓ No emojis or double dashes
✓ Better than SOTA (adds context and recommendations)
```

#### **Example 2: Financial Analysis (Excellent GTFA)**

```markdown
## Comparative Financial Analysis: Apple (AAPL) vs Microsoft (MSFT)
### August 2025 Performance Review

**Stock Price Performance:**
- **Apple (AAPL)**: Closed at **$222.41** on August 31, 2025 [1]
- **Microsoft (MSFT)**: Closed at **$385.67** on August 31, 2025 [2]
- Microsoft's higher nominal price reflects different share structures and market capitalizations

**Technical Indicators - RSI (14-Day):**
- **Apple**: 58.3 [3] (Neutral zone, mild bullish bias)
- **Microsoft**: 62.1 [4] (Neutral zone, stronger bullish bias)
- Both companies show healthy momentum without being overbought (>70) or oversold (<30)

**Technical Indicators - MACD:**
- **Apple**: 2.34 [5] (Positive signal, bullish momentum)
- **Microsoft**: 3.12 [6] (Positive signal, stronger bullish momentum)
- Microsoft's higher MACD suggests more robust short-term upward price action

**Company Background:**
- **Microsoft**: Founded **April 4, 1975** [8] (49+ years of operation)
- **Apple**: Founded **April 1, 1976** [7] (48+ years of operation)
- Both companies are mature tech giants with nearly five decades of market presence

**Analysis Summary:**
For August 2025, Microsoft demonstrated marginally stronger technical indicators across both RSI and MACD metrics, suggesting slightly better momentum. Both stocks remain in healthy neutral territory without extreme valuations. The similar RSI readings (58.3 vs 62.1) indicate comparable market sentiment, while Microsoft's edge in MACD points to potentially stronger near-term price momentum.

**Investor Considerations:**
Both stocks show solid technical health. Microsoft's slight edge in August momentum should be weighed against broader factors like sector exposure, dividend yields, and your portfolio's existing tech allocation.

**References:**
[1] finance_get_historical_prices (AAPL) `a1b2c3d4-e5f6-g7h8-i9j0-k1l2m3n4o5p6`
[2] finance_get_historical_prices (MSFT) `b2c3d4e5-f6g7-h8i9-j0k1-l2m3n4o5p6q7`
[3] finance_calculate_rsi (AAPL) `c3d4e5f6-g7h8-i9j0-k1l2-m3n4o5p6q7r8`
[4] finance_calculate_rsi (MSFT) `d4e5f6g7-h8i9-j0k1-l2m3-n4o5p6q7r8s9`
[5] finance_calculate_macd (AAPL) `e5f6g7h8-i9j0-k1l2-m3n4-o5p6q7r8s9t0`
[6] finance_calculate_macd (MSFT) `f6g7h8i9-j0k1-l2m3-n4o5-p6q7r8s9t0u1`
[7] company_info_get_details (AAPL) `g7h8i9j0-k1l2-m3n4-o5p6-q7r8s9t0u1v2`
[8] company_info_get_details (MSFT) `h8i9j0k1-l2m3-n4o5-p6q7-r8s9t0u1v2w3`
```

**Why This Is Excellent:**
```
✓ Professional financial report structure
✓ Headings and subheadings
✓ Every metric cited properly
✓ Contextual interpretation of indicators
✓ Comparative analysis section
✓ Actionable investor considerations
✓ Complete references with tool names
✓ Significantly better than SOTA
```

#### **Example 3: Bad GTFA (What NOT to Do)**

**❌ Bad Version:**
```
Date: Feb 20 2025
Lodging: $235.27
Spending: $0

References:
[1] calendar
[2] airbnb  
[3] file
```

**Problems:**
```
✗ No Markdown formatting
✗ Minimal context
✗ No helpful interpretation
✗ Missing tool call IDs in references
✗ No professional tone
✗ Doesn't exceed SOTA quality
✗ To-the-point only (not helpful enough)
```

**✅ Fixed Version:**
```markdown
Here's what I found for your anniversary planning:

**Important Date:**
- Your second date with Megan was **February 20, 2025** [1]

**Nashville Lodging (2026):**
- A 2-bedroom villa in the Arts District is available for **$235.27 per night** on February 20, 2026 [2]
- The listing is well-suited for a special occasion with its gallery-district location

**Savings Analysis:**
- Your food-tracking records show **$0 spent on restaurants in January 2022** [4]
- Since you had no restaurant spending that month, cutting dining out wouldn't generate additional savings
- However, your current budget planning is already on track!

**Next Steps:**
Would you like me to check reviews for the Airbnb villa or help plan activities in Nashville's Arts District galleries?

**References:**
[1] calendar_search_events `a72b916e-f97f-48f4-8957-f1f7dafa7825`
[2] airbnb_search `3abde1a4-ae9a-42f6-9668-25170440b127`
[4] desktop-commander_read_file `8f62f91b-f6ce-43ef-a653-5fb820ab8934`
```

### **8.6 Content Enhancement Guidelines**

**What to Add Beyond Minimum:**

```
✓ Helpful context and interpretation
✓ Comparative analysis where relevant
✓ Next steps or recommendations
✓ Clarifications of technical terms
✓ Relevant additional details from tool outputs
✓ Follow-up question suggestions
✓ Practical implications of findings
```

**Example Enhancement:**

**Minimum Answer:**
```
Your second date was February 20, 2025 [1].
```

**Enhanced Answer:**
```
Your second date with Megan was **February 20, 2025** [1]. This appears to have been a dinner date based on the calendar entry, which came about five weeks after your first coffee meeting on January 11.
```

**Why Better:**
```
✓ Adds context (dinner vs coffee)
✓ Shows timeline relationship
✓ More helpful and personalized
✓ Still properly cited
```

---

## **9. Thought Process Validation**

### **9.1 Purpose**

**What It Is:**
```
Detailed documentation of your reasoning for EACH turn of the trajectory, broken into:
- What previous tool established
- Which specific value/parameter you're using
- Why you're calling the next tool
```

**Why It Matters:**
```
✓ Proves thought-tool coherence (no contradictions)
✓ Shows parameter values are grounded (no hallucinations)
✓ Demonstrates logical reasoning chain
✓ Required by reviewers for QC validation
✓ Catches errors before they become fails
```

### **9.2 Format Per Turn**

```
Turn N:
N.1 Previous tool call thought: [Exact reflection text from your trajectory]
N.2 Previous tool call value/parameter: [Exact value you extracted/used]
N.3 Next tool call thought: [Exact reasoning for next tool]
```

### **9.3 Complete Examples**

#### **Example 1: Calendar → Airbnb → File Reading**

**Turn 1 (First Message):**
```
Turn 1:
1.1 Previous tool call thought: N/A (This is the first turn, no previous tool)
1.2 Previous tool call value/parameter: N/A
1.3 Next tool call thought: "The user wants to find the second date they had with Megan in 2025. I will search the calendar for all events containing 'Megan' in 2025 using calendar_search_events with query='Megan 2025' and limit=50 to ensure I capture all relevant events and can identify the chronologically second date."
```

**Turn 2 (Calendar → Airbnb):**
```
Turn 2:
2.1 Previous tool call thought: "I see from calendar_search_events that there were multiple events with Megan in 2025: 'Coffee with Megan' on January 11, 2025, and 'Dinner with Megan' on February 20, 2025 [1]. Based on chronological order, the second date was February 20, 2025."
2.2 Previous tool call value/parameter: February 20, 2025
2.3 Next tool call thought: "Now I need to find a double room in Nashville's Arts District for February 20, 2026 (the same date one year later). I will use airbnb_search with city='Nashville', neighborhood='Arts District', checkin='2026-02-20', and guests=2 to find available double room listings for that specific location and date."
```

**Turn 3 (Airbnb → Directory List):**
```
Turn 3:
3.1 Previous tool call thought: "I see from airbnb_search that there are two available listings: a '2-Bedroom Villa' for $235.27 per night and a 'Studio Loft' for $189.50 per night [2]. The double room requirement best matches the 2-bedroom villa."
3.2 Previous tool call value/parameter: $235.27 per night (2-Bedroom Villa)
3.3 Next tool call thought: "Now I need to determine restaurant spending for January 2022 from PC food-tracking records. First, I should list the files in the user's data directory to locate the food tracking file. I will use desktop-commander_list_directory with path='/data' because this is the standard location for user data files."
```

**Turn 4 (Directory → Read File):**
```
Turn 4:
4.1 Previous tool call thought: "I see from desktop-commander_list_directory that the /data directory contains multiple files including 'food_tracking_2022.csv' [3], which matches the year I need."
4.2 Previous tool call value/parameter: food_tracking_2022.csv
4.3 Next tool call thought: "I will read this file using desktop-commander_read_file with path='/data/food_tracking_2022.csv' to extract the January 2022 restaurant spending data from the CSV."
```

**Turn 5 (Read File → Calculator):**
```
Turn 5:
5.1 Previous tool call thought: "I see from desktop-commander_read_file that the CSV shows January 2022 restaurant spending was $0 [4]. The file contains columns for date, category, and amount, and filtering for January 2022 restaurant transactions shows zero entries."
5.2 Previous tool call value/parameter: $0 (January 2022 restaurant spending)
5.3 Next tool call thought: "To calculate annual savings potential, I will use calculator_calculate with expression='0*12' to confirm that $0 monthly spending multiplied by 12 months equals $0 annual savings."
```

**Turn 6 (Final Reflection):**
```
Turn 6:
6.1 Previous tool call thought: "From calculator_calculate, I confirmed that 0 × 12 = 0, meaning annual savings potential is $0 [5]."
6.2 Previous tool call value/parameter: $0 (annual savings)
6.3 Next tool call thought: "I have gathered all required information: the second date with Megan (February 20, 2025), Nashville lodging price ($235.27/night), and restaurant spending ($0). I will now provide a comprehensive final answer with all citations."
```

#### **Example 2: Financial Analysis**

**Turn 1 (First Message):**
```
Turn 1:
1.1 Previous tool call thought: N/A
1.2 Previous tool call value/parameter: N/A
1.3 Next tool call thought: "I need to retrieve Apple's historical stock prices for August 2025. I will use finance_get_historical_prices with symbol='AAPL', start_date='2025-08-01', and end_date='2025-08-31' because I need the complete month's data to calculate technical indicators later."
```

**Turn 2 (AAPL Prices → MSFT Prices):**
```
Turn 2:
2.1 Previous tool call thought: "From finance_get_historical_prices, I retrieved Apple's complete August 2025 price history, with a closing price of $222.41 on August 31, 2025 [1]."
2.2 Previous tool call value/parameter: $222.41 (AAPL closing price Aug 31)
2.3 Next tool call thought: "Now I need Microsoft's price data for the same period. I will use finance_get_historical_prices with symbol='MSFT', start_date='2025-08-01', and end_date='2025-08-31' to enable direct comparison."
```

**Turn 3 (MSFT Prices → AAPL RSI):**
```
Turn 3:
3.1 Previous tool call thought: "From finance_get_historical_prices, I retrieved Microsoft's complete August 2025 price history, with a closing price of $385.67 on August 31, 2025 [2]."
3.2 Previous tool call value/parameter: $385.67 (MSFT closing price Aug 31)
3.3 Next tool call thought: "Now I need to calculate technical indicators. I will start with Apple's RSI using finance_calculate_rsi with symbol='AAPL' and period='August 2025' to determine the 14-day Relative Strength Index."
```

**Turn 4 (AAPL RSI → MSFT RSI):**
```
Turn 4:
4.1 Previous tool call thought: "From finance_calculate_rsi, Apple's RSI for August 2025 is 58.3 [3], which indicates neutral momentum with a slight bullish bias (between 30-70 range)."
4.2 Previous tool call value/parameter: 58.3 (AAPL RSI)
4.3 Next tool call thought: "I will calculate Microsoft's RSI using the same parameters: finance_calculate_rsi with symbol='MSFT' and period='August 2025' for direct comparison."
```

### **9.4 Special Cases**

#### **Case 1: Explaining offset/limit Parameters**

**NEW REQUIREMENT:** Must explain why you used specific offset/limit values

**Example:**
```
Turn 4:
4.1 Previous tool call thought: "I see from directory listing that there are multiple CSV files [3]."
4.2 Previous tool call value/parameter: food_tracking_2022.csv
4.3 Next tool call thought: "I will read this file using desktop-commander_read_file with path='/data/food_tracking_2022.csv'. I'm using limit=100 and offset=0 to ensure I capture all January entries from the beginning of the file, as there are likely fewer than 100 entries for a single month, making limit=100 sufficient to avoid pagination while offset=0 starts from the first record."
```

#### **Case 2: Human Logic Steps**

**When to Note:**
```
When you make a decision that isn't directly from tool output
```

**Example:**
```
Turn 2:
2.1 Previous tool call thought: "I see from calendar_search_events two events with Megan: January 11 and February 20 [1]."
2.2 Previous tool call value/parameter: February 20, 2025 (selecting second chronologically)
2.3 Next tool call thought: "I determined that the second date was February 20 by sorting chronologically (human logic: January 11 is first, February 20 is second). Now I will search Airbnb for that date in 2026."
```

#### **Case 3: Multiple Values from Same Tool**

**Example:**
```
Turn 5:
5.1 Previous tool call thought: "From airbnb_search, I found multiple listings: Villa ($235.27), Studio ($189.50), Apartment ($310.00) [2]. The user requested a 'double room,' which best matches the 2-bedroom villa."
5.2 Previous tool call value/parameter: $235.27/night (2-Bedroom Villa), selected from 3 options
5.3 Next tool call thought: "Now I will find the nearest parking using google-maps_search_places with location set to the villa's coordinates and type='parking'."
```

### **9.5 Validation Checklist**

**Before Submitting Thought Process:**

```
□ Every turn documented (1 through N)
□ Turn 1 explains first tool choice
□ Each turn has 3 parts (N.1, N.2, N.3)
□ N.1 matches reflection in trajectory
□ N.2 contains exact value/parameter used
□ N.3 matches next tool justification in trajectory
□ Human logic steps noted where applicable
□ offset/limit parameters explained if used
□ No contradictions between thought and tool
□ Values match tool outputs exactly (no typos)
```

### **9.6 Common Errors**

**❌ Error 1: Thought Contradicts Tool**
```
Turn 3:
3.1 Previous thought: "I will search for 3 months of data"
3.3 Next tool: calendar_search(start="2025-01-01", end="2025-02-28")

Problem: Says 3 months, but only searches 2 months (Jan-Feb)
Fix: Change thought to "2 months" or extend end date to March 31
```

**❌ Error 2: Value Doesn't Match Tool Output**
```
Tool Output: closing_price = 222.41
Turn 4:
4.2 Previous value: 221.41

Problem: Typo in value (221.41 vs 222.41)
Fix: Copy exact value from tool output
```

**❌ Error 3: Missing Explanation for Parameters**
```
Turn 5:
5.3 Next thought: "I'll use limit=37 and offset=12"

Problem: Why these specific random-seeming numbers?
Fix: "I'll use limit=37 (one entry per day for January's 31 days plus buffer) and offset=12 (skipping December's entries)"
```

**❌ Error 4: Vague Value Field**
```
Turn 3:
3.2 Previous value: "some restaurants"

Problem: Not specific enough
Fix: "3 restaurants: Casa Oaxaca ($), El Destilado ($$), Criollo ($$$)"
```

---

## **10. Citation & Reference System**

### **10.1 Citation Fundamentals**

**Core Principle:**
```
Every fact derived from a tool must be cited.
Every opinion/interpretation does NOT need citation.
```

**What Needs Citations:**
```
✓ Specific numbers ($235.27, 58.3, February 20)
✓ Dates and times (2025-02-20, 14:30)
✓ Names (Casa Oaxaca, John Smith)
✓ Addresses (123 Main St)
✓ Technical values (RSI, MACD, percentages)
✓ Quotes ("2-Bedroom Villa")
✓ Any factual claim from tool output
```

**What Doesn't Need Citations:**
```
✗ Your analysis ("This suggests...")
✗ Recommendations ("I recommend...")
✗ Interpretations ("This means...")
✗ Comparisons you make ("Better than...")
✗ Common knowledge (not from tools)
```

### **10.2 Accepted Citation Formats**

#### **Format 1: Tool Call with Backticks**
```
[N] tool_name `tool_call_id`

Example:
[1] calendar_search_events `a72b916e-f97f-48f4-8957-f1f7dafa7825`
```

#### **Format 2: Tool Call with Parentheses**
```
[N] tool_name (tool_call_id)

Example:
[1] calendar_search_events (a72b916e-f97f-48f4-8957-f1f7dafa7825)
```

#### **Format 3: Web Fetch / URL Scrape**
```
[N] https://complete-url.com/path

Example:
[2] https://www.apple.com/newsroom/2020/07/apple-commits-to-carbon-neutral
```

**All three formats are valid - choose one and be consistent**

### **10.3 Citation Numbering Rules**

**Rule 1: Sequential from 1**
```
✓ Citations must be [1], [2], [3], [4], [5]...
✗ NO skipping numbers: [1], [3], [4]
✗ NO starting from 0: [0], [1], [2]
✗ NO random order: [3], [1], [2]
```

**Rule 2: Order by First Appearance**
```
First fact uses [1]
Second fact uses [2]
Third fact uses [3]
...
```

**Rule 3: No Duplicate References**
```
✗ BAD: Same tool call listed as [1] AND [5]
✓ GOOD: Each tool call gets one unique number
```

**Rule 4: Can Reuse Same Number**
```
If multiple facts come from the same tool call:

✓ CORRECT:
"Date was February 20 [1] and the event was a dinner [1]."

✓ ALSO CORRECT:
"Date was February 20 [1] and event was a dinner [2]" (if dinner came from different tool)
```

### **10.4 Citation in GTFA**

#### **Example 1: Inline Citations**

```markdown
**Important Date:**
- Your second date with Megan was **February 20, 2025** [1]
- This was a dinner event [1]

**Lodging:**
- 2-bedroom villa: **$235.27/night** [2]
- Location: Nashville Arts District [2]

**Spending:**
- January 2022 restaurants: **$0** [4]
- Annual savings: **$0** [5]
```

**Note:**
```
- Multiple facts from [1] (both date and event type)
- Multiple facts from [2] (both price and location)
- Separate calculations get separate numbers [4] vs [5]
```

#### **Example 2: Complex Citations**

```markdown
**Stock Analysis:**
Apple closed at **$222.41** on August 31, 2025 [1], with an RSI of **58.3** [3] and MACD of **2.34** [5]. Microsoft closed at **$385.67** [2], with an RSI of **62.1** [4] and MACD of **3.12** [6].

Both companies have been operating for nearly 50 years: Microsoft since **April 4, 1975** [8] and Apple since **April 1, 1976** [7].
```

**Note:**
```
- Six different tool calls cited [1] through [6]
- Company info comes from separate calls [7] and [8]
- Each metric gets its own specific citation
- Non-cited: "Both companies have been operating for nearly 50 years" (my calculation)
```

### **10.5 References Section Format**

**Standard Format:**
```markdown
**References:**
[1] tool_name `tool_call_id`
[2] tool_name `tool_call_id`
[3] tool_name `tool_call_id`
...
```

**Complete Example:**
```markdown
**References:**
[1] calendar_search_events `a72b916e-f97f-48f4-8957-f1f7dafa7825`
[2] airbnb_search `3abde1a4-ae9a-42f6-9668-25170440b127`
[3] desktop-commander_list_directory `62ea87c4-9716-45e2-8a36-4a6bfe0713ea`
[4] desktop-commander_read_file `8f62f91b-f6ce-43ef-a653-5fb820ab8934`
[5] calculator_calculate `f8a1b2c3-d4e5-f6g7-h8i9-j0k1l2m3n4o5`
```

**With URL Example:**
```markdown
**References:**
[1] finance_get_historical_prices `a1b2c3d4-e5f6-g7h8-i9j0-k1l2m3n4o5p6`
[2] https://www.sec.gov/Archives/edgar/data/320193/000032019322000096
[3] finance_calculate_rsi `c3d4e5f6-g7h8-i9j0-k1l2-m3n4o5p6q7r8`
```

### **10.6 Citation Breakdown Table**

**Purpose:**
```
Step 11 requires creating a table that maps:
- Each cited fact in final answer
- To its reference number and tool call ID
```

**Template:**

| Final Answer Portion | Reference |
|---------------------|-----------|
| "[Exact text with citation number]" | [N] tool_name `tool_call_id` |
| "[Exact text with citation number]" | [N] tool_name `tool_call_id` |

**Complete Example:**

| Final Answer Portion | Reference |
|---------------------|-----------|
| "Your second date with Megan was **February 20, 2025** [1]" | [1] calendar_search_events `a72b916e-f97f-48f4-8957-f1f7dafa7825` |
| "2-bedroom villa: **$235.27/night** [2]" | [2] airbnb_search `3abde1a4-ae9a-42f6-9668-25170440b127` |
| "File found: food_tracking_2022.csv [3]" | [3] desktop-commander_list_directory `62ea87c4-9716-45e2-8a36-4a6bfe0713ea` |
| "January 2022 restaurants: **$0** [4]" | [4] desktop-commander_read_file `8f62f91b-f6ce-43ef-a653-5fb820ab8934` |
| "Annual savings: **$0** [5]" | [5] calculator_calculate `f8a1b2c3-d4e5-f6g7-h8i9-j0k1l2m3n4o5` |

**Rules for Breakdown Table:**
```
□ Every citation in GTFA has an entry
□ Exact text quoted from final answer
□ Reference format matches chosen style
□ Tool call IDs are complete (not abbreviated)
□ Numbers match [1] to [1], [2] to [2], etc.
```

### **10.7 Common Citation Errors**

#### **Error 1: Missing Citations**

**❌ Bad:**
```
The closing price was $222.41 and RSI was 58.3.
```

**✅ Fixed:**
```
The closing price was **$222.41** [1] and RSI was **58.3** [3].
```

#### **Error 2: Wrong Citation Format**

**❌ Bad:**
```
[1] calendar_search (missing ID)
[2] `a72b916e-f97f-48f4` (missing tool name)
[3] tool_id_12345 (fake ID format)
```

**✅ Correct:**
```
[1] calendar_search_events `a72b916e-f97f-48f4-8957-f1f7dafa7825`
```

#### **Error 3: Citing Wrong Tool**

**❌ Bad:**
```
"The lodging costs $235.27 [3]"

References:
[3] calculator_calculate `...`
```
*Problem: Price came from airbnb_search, not calculator*

**✅ Fixed:**
```
"The lodging costs $235.27 [2]"

References:
[2] airbnb_search `...`
```

#### **Error 4: Skipped Numbers**

**❌ Bad:**
```
"Date: Feb 20 [1], Price: $235 [3], Spending: $0 [4]"

References:
[1] calendar...
[3] airbnb...
[4] file...
```
*Problem: Missing [2]*

**✅ Fixed:**
```
"Date: Feb 20 [1], Price: $235 [2], Spending: $0 [3]"

References:
[1] calendar...
[2] airbnb...
[3] file...
```

#### **Error 5: Over-Citing**

**❌ Unnecessary:**
```
"This suggests [1] that you have good budget discipline [2], which means [3] you're ready for the trip [4]."
```
*Problem: These are interpretations, not facts from tools*

**✅ Fixed:**
```
"This suggests that you have good budget discipline, which means you're ready for the trip."
```
*No citations needed - this is analysis, not facts*

### **10.8 Multiple Facts, One Tool**

**Scenario:**
```
One tool call returns multiple pieces of data you cite
```

**Option 1: Reuse Same Citation**
```
"Event was on February 20, 2025 [1], titled 'Dinner with Megan' [1], with 2 attendees [1]."

All from same tool call → All get [1]
```

**Option 2: Separate If Logical**
```
"Event was on February 20, 2025 [1]. Later tool provided attendee count of 2 [5]."

If attendees came from a different tool call → Different number
```

**Key Point:**
```
Citation number tracks TOOL CALL ID, not individual facts
Same tool call → Can reuse same citation number
Different tool call → Must use different citation number
```

---

## **11. GTFA Writing Excellence**

### **11.1 Quality Standards**

**GTFA Must Be:**

```
1. Better Than SOTA
   ✓ More helpful
   ✓ Better formatted
   ✓ More complete
   ✓ Extra useful details

2. Fully Grounded
   ✓ Every fact from tool outputs
   ✓ No hallucinations
   ✓ No assumptions
   ✓ Calculations verified

3. Properly Cited
   ✓ Every fact has [N]
   ✓ References section complete
   ✓ Sequential numbering
   ✓ Correct tool call IDs

4. Professional
   ✓ Clean markdown
   ✓ Helpful tone
   ✓ No emojis
   ✓ No double dashes (--)

5. Complete
   ✓ All requirements addressed
   ✓ Context provided
   ✓ Next steps suggested
   ✓ Follow-up options offered
```

### **11.2 Markdown Best Practices**

#### **Headings**

```markdown
## Main Section Heading

### Subsection Heading

**Category Label:**
```

**Example:**
```markdown
## Comparative Financial Analysis

### August 2025 Performance

**Stock Prices:**
- Apple: $222.41 [1]
- Microsoft: $385.67 [2]

**Technical Indicators:**
- RSI analysis below
```

#### **Emphasis**

```markdown
**Bold for important values**: **$235.27**
*Italics for subtle emphasis*: *Note: Data from August only*
```

#### **Lists**

```markdown
**Bullet Points:**
- First item
- Second item
  - Nested item
  - Another nested item

**Numbered Lists:**
1. First step
2. Second step
3. Third step
```

#### **Tables**

```markdown
| Company | Price | RSI | MACD |
|---------|-------|-----|------|
| Apple   | $222.41 [1] | 58.3 [3] | 2.34 [5] |
| Microsoft | $385.67 [2] | 62.1 [4] | 3.12 [6] |
```

### **11.3 Tone Guidelines**

#### **Helpful & Supportive**

**✅ Good Examples:**
```
"Based on your budget history, you're in great shape for this trip."

"Your spending discipline in 2022 was excellent - keeping that up will help."

"Would you like me to help you explore activities in the Arts District?"
```

**❌ Bad Examples:**
```
"You spent $0." (Too blunt)

"No data available." (Unhelpful)

"That's all I found." (Abrupt)
```

#### **Professional but Friendly**

**✅ Good Balance:**
```
"Here's what I found for your anniversary planning:"

"Both stocks show healthy technical indicators for August 2025."

"This is a great option for your requirements."
```

**❌ Too Casual:**
```
"Here's the deets!"

"Looking pretty good! 👍"

"So basically..."
```

**❌ Too Formal:**
```
"Per your request, please find attached the requisite data."

"Pursuant to your inquiry, the analysis follows."
```

### **11.4 Common GTFA Patterns**

#### **Pattern 1: Date/Event Information**

**Structure:**
```markdown
**[Category]:**
- **[Primary fact]** [citation]
- [Supporting context] [citation if factual]
- [Interpretation - no citation]
```

**Example:**
```markdown
**Important Date:**
- Your second date with Megan was **February 20, 2025** [1]
- This was recorded as a "Dinner with Megan" event [1]
- This came about 5 weeks after your first coffee date
```

#### **Pattern 2: Financial/Numerical Data**

**Structure:**
```markdown
**[Metric Category]:**
- **[Company/Item]**: **[Value]** [citation]
- **[Company/Item]**: **[Value]** [citation]

**Analysis:**
[Your interpretation of the numbers]
```

**Example:**
```markdown
**Stock Closing Prices (August 31, 2025):**
- **Apple (AAPL)**: **$222.41** [1]
- **Microsoft (MSFT)**: **$385.67** [2]

**Price Movement:**
Both stocks showed positive momentum throughout August, with Microsoft demonstrating slightly stronger relative gains based on technical indicators below.
```

#### **Pattern 3: Comparative Analysis**

**Structure:**
```markdown
**[Aspect 1]:**
- Option A: [details] [citation]
- Option B: [details] [citation]

**[Aspect 2]:**
- Option A: [details] [citation]
- Option B: [details] [citation]

**Comparison:**
[Your analysis synthesizing the data]
```

**Example:**
```markdown
**RSI Indicators (14-Day):**
- Apple: **58.3** [3] (Neutral, slight bullish bias)
- Microsoft: **62.1** [4] (Neutral, stronger bullish bias)

**MACD Indicators:**
- Apple: **2.34** [5] (Positive momentum)
- Microsoft: **3.12** [6] (Stronger positive momentum)

**Technical Summary:**
Microsoft edges out Apple on both momentum indicators for August 2025, though both companies remain in healthy neutral territory without being overbought.
```

#### **Pattern 4: Recommendations/Next Steps**

**Structure:**
```markdown
**[Context Summary]:**
[Interpretation of findings]

**Next Steps:**
- [Suggestion 1]
- [Suggestion 2]
- [Suggestion 3]

Would you like me to [specific follow-up offer]?
```

**Example:**
```markdown
**Trip Budget Outlook:**
With the villa at $235.27/night, a 3-night anniversary stay would cost approximately $706 before additional expenses. Given your strong budget discipline evidenced by $0 restaurant spending in January 2022, this seems like a manageable special occasion investment.

**Next Steps:**
- Review the villa's guest reviews and amenities
- Research Nashville Arts District gallery schedules  
- Plan dining options (since staying in reduces costs)
- Book early to secure the February 2026 date

Would you like me to help you find restaurant recommendations near the villa or research Arts District events for February?
```

### **11.5 Self-Check Questions Before Finalizing**

```
Quality:
□ Is this more helpful than SOTA's response?
□ Did I provide context beyond just facts?
□ Are there useful recommendations/next steps?

Completeness:
□ Did I address every requirement in the prompt?
□ Are there any gaps in information?
□ Did I use all relevant tool outputs?

Citation:
□ Is every fact cited?
□ Are all citation numbers sequential 1-n?
□ Do references match citations?
□ Are tool call IDs complete?

Format:
□ Is markdown clean and readable?
□ Are headings used appropriately?
□ Is emphasis (bold) used for key values?
□ Are there no emojis or double dashes?

Tone:
□ Is it professional yet friendly?
□ Is it helpful and supportive?
□ Does it sound natural, not robotic?
□ Are next steps suggested?
```

### **11.6 Before & After Examples**

#### **Example 1: Basic → Excellent**

**❌ Basic (Passing But Not Great):**
```
Date: February 20, 2025 [1]
Lodging: $235.27 [2]
Restaurant spending: $0 [4]

References:
[1] calendar_search_events `a72b...`
[2] airbnb_search `3abde...`
[4] desktop-commander_read_file `8f62...`
```

**✅ Excellent:**
```markdown
Here's what I found for your anniversary planning:

**Important Date:**
- Your second date with Megan was **February 20, 2025** [1]
- This appears to have been a dinner date based on the calendar entry

**Nashville Lodging (2026):**
- A 2-bedroom villa in the Arts District is available for **$235.27 per night** on February 20, 2026 [2]
- The listing is perfectly positioned in the gallery district, aligning with Megan's art interests

**Budget Analysis:**
- Your food-tracking records show **$0 spent on restaurants in January 2022** [4]
- This demonstrates strong budget discipline
- Since restaurant spending was already $0, cutting dining out won't generate additional savings
- However, your historical frugality positions you well for this special trip

**Trip Planning:**
A 3-night stay in the villa would total approximately $706, which seems manageable given your excellent budget track record. The Arts District location means you'll be walking distance to galleries, potentially reducing transportation costs.

**Next Steps:**
Would you like me to check reviews for this specific villa or help you find activities and restaurants in Nashville's Arts District for your February 2026 anniversary celebration?

**References:**
[1] calendar_search_events `a72b916e-f97f-48f4-8957-f1f7dafa7825`
[2] airbnb_search `3abde1a4-ae9a-42f6-9668-25170440b127`
[4] desktop-commander_read_file `8f62f91b-f6ce-43ef-a653-5fb820ab8934`
```

**Improvements:**
```
✓ Added context ("dinner date," "gallery district")
✓ Provided interpretation ("strong budget discipline")
✓ Calculated additional helpful info (3-night total)
✓ Connected findings ("frugality positions you well")
✓ Suggested practical next steps
✓ Maintained professional, supportive tone
✓ Clean markdown with headings and emphasis
```

#### **Example 2: Financial Report → Excellent**

**❌ Basic:**
```
AAPL: $222.41 [1], RSI 58.3 [3], MACD 2.34 [5]
MSFT: $385.67 [2], RSI 62.1 [4], MACD 3.12 [6]
AAPL founded 1976 [7]
MSFT founded 1975 [8]

References: [list of tool calls]
```

**✅ Excellent:**
```markdown
## Comparative Financial Analysis: Apple (AAPL) vs Microsoft (MSFT)
### August 2025 Performance Review

**Stock Price Performance:**
- **Apple (AAPL)**: Closed at **$222.41** on August 31, 2025 [1]
- **Microsoft (MSFT)**: Closed at **$385.67** on August 31, 2025 [2]
- Note: Higher nominal price for MSFT reflects different share structures

**Technical Indicators - RSI (14-Day):**
- **Apple**: 58.3 [3] (Neutral zone, mild bullish bias)
- **Microsoft**: 62.1 [4] (Neutral zone, stronger bullish bias)
- Both companies show healthy momentum without being overbought (>70) or oversold (<30)

**Technical Indicators - MACD:**
- **Apple**: 2.34 [5] (Positive signal, bullish momentum)
- **Microsoft**: 3.12 [6] (Positive signal, stronger bullish momentum)
- Microsoft's higher MACD suggests more robust short-term price action

**Company Background:**
- **Microsoft**: Founded **April 4, 1975** [8] (49+ years of operation)
- **Apple**: Founded **April 1, 1976** [7] (48+ years of operation)
- Both are mature tech giants with nearly 5 decades of market presence

**Analysis Summary:**
For August 2025, Microsoft demonstrated marginally stronger technical indicators across both RSI and MACD metrics. Both stocks remain in healthy neutral territory. The similar RSI readings (58.3 vs 62.1) indicate comparable market sentiment, while Microsoft's edge in MACD points to potentially stronger near-term momentum.

**Investor Considerations:**
Both stocks show solid technical health. Microsoft's slight advantage in August momentum should be weighed against broader factors including sector exposure, dividend yields, and your portfolio's existing tech allocation. Neither stock appears overvalued or undervalued based on these indicators alone.

**Next Steps:**
Would you like me to pull additional metrics such as P/E ratios, dividend yields, or year-over-year revenue growth to complete this analysis?

**References:**
[1] finance_get_historical_prices (AAPL) `a1b2c3d4-e5f6-g7h8-i9j0-k1l2m3n4o5p6`
[2] finance_get_historical_prices (MSFT) `b2c3d4e5-f6g7-h8i9-j0k1-l2m3n4o5p6q7`
[3] finance_calculate_rsi (AAPL) `c3d4e5f6-g7h8-i9j0-k1l2-m3n4o5p6q7r8`
[4] finance_calculate_rsi (MSFT) `d4e5f6g7-h8i9-j0k1-l2m3-n4o5p6q7r8s9`
[5] finance_calculate_macd (AAPL) `e5f6g7h8-i9j0-k1l2-m3n4-o5p6q7r8s9t0`
[6] finance_calculate_macd (MSFT) `f6g7h8i9-j0k1-l2m3-n4o5-p6q7r8s9t0u1`
[7] company_info_get_details (AAPL) `g7h8i9j0-k1l2-m3n4-o5p6-q7r8s9t0u1v2`
[8] company_info_get_details (MSFT) `h8i9j0k1-l2m3-n4o5-p6q7-r8s9t0u1v2w3`
```

**Improvements:**
```
✓ Professional report structure with ## headings
✓ Contextual interpretation of each metric
✓ Comparison and synthesis of findings
✓ Investor-focused recommendations
✓ Suggested next steps for deeper analysis
✓ Significantly exceeds basic data dump
✓ Maintains professional financial analysis tone
```

---

## **12. Quality Evaluation & Rubrics**

### **12.1 Prompt Reviewer Rubric**

| Category | Fail (1-2) | Non-Fail (3-4) | Good (5) | Key Checks |
|----------|------------|----------------|----------|------------|
| **Complexity** | Needs single tool OR series of independent calls | N/A | Multi-hop reasoning required; dependent tool calls | Are tool calls interdependent? |
| **Feasibility** | Impossible request OR conflicting instructions | N/A | Fully actionable, no conflicts | Can this actually be done? |
| **Naturalness** | Mentions tool/server names OR leading info provided | N/A | Conversational, no tool names, user discovers info | Any MongoDB/Airtable mentions? |
| **Tool Dependence** | Can answer without tool calls | N/A | Requires at least one tool call | Would SOTA answer without tools? |
| **Unique Ground Truth** | Multiple valid final answers | N/A | Single ground truth all experts agree on | Could two people get different valid answers? |
| **Timelessness** | Answer changes daily/weekly | Changes slowly (6+ months) | Static or very stable | Will answer be same next month? |
| **Distractor Tools** | Fewer than required (10 min) | N/A | Sufficient distractors for tool count | Count: 10+ distractors? |

**Scoring Guide:**
```
1-2 = FAIL → Reject, must fix
3-4 = NON-FAIL → Acceptable but could be better
5 = GOOD → Excellent quality
```

### **12.2 Tool Selection Rubric**

| Category | Fail (1-2) | Non-Fail (3-4) | Good (5) |
|----------|------------|----------------|----------|
| **Distractor Tools** | Fewer than 10 | N/A | 10+ distractors included |
| **Tool Count** | Doesn't meet X+ requirement | N/A | Meets or exceeds required calls |
| **Server Compliance** | Uses avoided servers OR missing target servers | N/A | Meets all server constraints |
| **Tool Relevance** | Includes tools that can't solve prompt | N/A | All primary tools are necessary |

### **12.3 Golden Trajectory Reviewer Rubric**

| Category | Fail (1-2) | Non-Fail (3-4) | Good (5) |
|----------|------------|----------------|----------|
| **Tool Call Parameters** | Incorrect/hallucinated params OR don't match schema | Suboptimal but functional | Perfect match to schema and context |
| **Tool Selection** | Wrong tool OR missing required call | N/A | Right tool for each job |
| **Completeness** | Incomplete trajectory, missing required info | N/A | All actions executed, all info gathered |
| **Optimal Trajectory** | More than double required calls (extremely inefficient) | Up to double required calls (somewhat inefficient) | No unnecessary calls |
| **Reflection** | Missing reflection or explanation | Could be more detailed | Every step reflects and explains |
| **Coherence** | Thought contradicts tool call/action | Minor phrasing errors | Thoughts align with all actions |
| **Final Reflection** | Missing entirely | N/A | Present and comprehensive |

### **12.4 GTFA Reviewer Rubric**

| Category | Fail (1-2) | Non-Fail (3-4) | Good (5) |
|----------|----------|------------|----------------|----------|
| **Accuracy** | Incorrect GTFA | N/A | GTFA answers the prompt accurately |
| **Instruction Following** | Explicit instruction miss | N/A | All instructions are followed |
| **Groundedness** | GTFA Not Grounded (hallucinated facts) | N/A | GTFA is fully grounded in tool outputs |
| **Tone / Helpfulness** | Little to no summary, reasoning or helpful context | Some summary, reasoning or helpful context | Resembles a supportive or helpful chatbot |
| **Formatting and Grammar** | Markdown formatting broken, spelling/grammar errors | Some markdown formatting, minor errors | Uses markdown well, no errors |
| **Citations** | Major Citation Issues (missing, wrong format, false attribution) | Minor Citation Issues (formatting inconsistencies) | All citations correctly attributed |

**Citation Issues Breakdown:**

**Major Issues (Fail):**
```
✗ Missing citations for tool-derived facts
✗ Incorrect tool attribution
✗ Missing tool call IDs
✗ Numbers not sequential (skips from [1] to [3])
```

**Minor Issues (Non-Fail):**
```
⚠ Inconsistent format (mixing backticks and parentheses)
⚠ Small formatting errors in references section
```

**Good Citations:**
```
✓ Every fact cited
✓ Correct tool attribution
✓ Complete tool call IDs
✓ Sequential numbering [1][2][3]...
✓ Consistent format throughout
```

---

## **13. Common Errors & Prevention**

### **13.1 Critical Error Categories**

#### **🔴 Error #1: Incorrect Parameters**

**Types:**

**A. Date/Time Logic Errors**
```
Common Mistake: Excluding Required Months

Bad Example:
Prompt asks: "First 3 months of 2025"
Tool call: end_datetime="2025-03-01 00:00:00"
Problem: Excludes all of March (only goes to March 1 at midnight)

Correct:
Tool call: end_datetime="2025-03-31 23:59:59"
Result: Includes all of March
```

**B. Data Entry Typos**
```
Tool Output: closing_price = 222.41
Trajectory Uses: 221.41 ❌

Calculation: 221.41 × 4 = 885.64 ❌
Correct:     222.41 × 4 = 889.64 ✓

Impact: $4.00 error = WRONG FINAL ANSWER
```

**C. Inconsistency**
```
Step 3: "Price is $235.27" [2]
Step 5: "Price increased to $240.00" [no new tool call]

Problem: Price changed without explanation/calculation
Fix: Either cite new tool call or don't change the value
```

**Prevention:**
```
□ Triple-check parameter values against tool output
□ Copy-paste exact values (don't retype)
□ Verify date calculations include full range
□ Use calculator for all numerical transformations
□ Review every parameter before finalizing
```

**Real Example - Date Range Error:**
```
Prompt: "Find meetings in first quarter 2025 (Jan-Mar)"

❌ WRONG:
calendar_search_events(
    start_datetime="2025-01-01 00:00:00",
    end_datetime="2025-03-01 00:00:00"
)
Problem: Misses all meetings after March 1

✓ CORRECT:
calendar_search_events(
    start_datetime="2025-01-01 00:00:00",
    end_datetime="2025-03-31 23:59:59"
)
Result: Captures entire Q1
```

#### **🔴 Error #2: Incoherent Thoughts**

**Types:**

**A. Thought Contradicts Tool Input**
```
Thought says: "I will search for 3 months of data"
Tool call uses: start="2025-01-01", end="2025-02-28"

Problem: Thought says 3 months, tool searches 2 months (Jan-Feb)
Fix: Either change thought to "2 months" or extend to March 31
```

**B. Parameter Mismatch**
```
Thought says: "I'll use neighborhood='Arts District'"
Tool call uses: neighborhood="Gallery District"

Problem: Stated parameter doesn't match actual parameter
Fix: Ensure thought matches tool call exactly
```

**C. Logic Contradiction**
```
Turn 2 Thought: "The second date was January 11"
Turn 3 Thought: "Using the second date of February 20"

Problem: Inconsistent identification of "second date"
Fix: Maintain consistent logic throughout
```

**Prevention:**
```
□ Read thought aloud, then check tool call
□ Verify parameter values match what you stated
□ Check logic consistency across turns
□ Ensure justification matches action
```

**Real Example - Thought Validation:**
```
✅ COHERENT:
Thought: "I'll search for restaurants within 2km radius using google-maps_search_places with radius=2000 because the API expects meters."
Tool Call: google-maps_search_places(query="restaurant", radius=2000)

❌ INCOHERENT:
Thought: "I'll search for restaurants within 2km radius"
Tool Call: google-maps_search_places(query="restaurant", radius=3000)
Problem: Thought says 2km, tool uses 3km
```

#### **🔴 Error #3: GTFA Not Grounded**

**Types:**

**A. Hallucinated Numbers**
```
Tool Output: Shows $0 restaurant spending
GTFA Says: "You spent approximately $50 on restaurants" ❌

Status: SEVERE VIOLATION (hallucination)
```

**B. Internal Math Failure**
```
Turn 4: "Calculated total: $885.64" [4]
GTFA: "Your total is $889.64"

Problem: Final total contradicts calculation step
Fix: Use exact value from calculator tool
```

**C. Invented Details**
```
Tool Output: Lists 3 restaurants with names and prices
GTFA: "The top restaurant has a 4.8-star rating" (rating not in output)

Problem: Added detail not present in tool output
Fix: Only state facts from actual tool results
```

**Prevention:**
```
□ Every number must trace to tool output or calculator
□ Verify calculator expressions match intended math
□ Don't add details not in tool results
□ Cross-check final answer against all tool outputs
```

**Real Example - Grounding Check:**
```
Tool Output from desktop-commander_read_file:
{
  "content": "date,category,amount\n2022-01-05,groceries,45.32\n2022-01-12,gas,38.50"
}

✅ GROUNDED:
"Your January 2022 records show no restaurant spending [4]."

❌ NOT GROUNDED:
"You spent about $80 total in January 2022."
Problem: Calculation not performed by tool, number not verified
```

#### **🔴 Error #4: Major Citation Issues**

**Types:**

**A. Missing Citations**
```
GTFA: "The price is $235.27 and it's in the Arts District."

Problem: No citation for either fact
Fix: "The price is $235.27 [2] and it's in the Arts District [2]."
```

**B. Format Errors**
```
Bad Reference: [1] calendar_search (no tool call ID)
Bad Reference: [2] `a72b916e-...` (no tool name)
Bad Reference: [3] tool_id_123 (fake format)

Correct: [1] calendar_search_events `a72b916e-f97f-48f4-8957-f1f7dafa7825`
```

**C. False Attribution**
```
GTFA: "The hotel is in Oaxaca [1]"
Reference: [1] calculator_calculate `...`

Problem: Location info didn't come from calculator
Fix: Cite the actual tool that provided location data
```

**D. Field Name Errors**
```
Tool Output Field: "nightly_rate"
Citation Text: "Monthly rent: £1500 [5]"

Problem: Called it "monthly rent" when it's "nightly rate"
Fix: Use correct terminology from tool output
```

**Prevention:**
```
□ Add citation immediately after writing fact
□ Verify tool call ID is complete (not abbreviated)
□ Check field names match tool output exactly
□ Ensure attribution is to correct tool
□ Verify all citations numbered sequentially
```

**Real Example - Citation Audit:**
```
GTFA Draft:
"The villa costs $235.27 per night and sleeps 4 people."

Citation Check:
- "$235.27" came from airbnb_search ✓
- "per night" rate type from airbnb_search ✓
- "sleeps 4 people" capacity from airbnb_search ✓

Corrected GTFA:
"The villa costs **$235.27 per night** [2] and sleeps **4 people** [2]."

References:
[2] airbnb_search `3abde1a4-ae9a-42f6-9668-25170440b127`
```

#### **🔴 Error #5: Unnatural Prompt**

**Types:**

**A. Logic/Context Flaws**
```
Bad: "What was the weather on my birthday next year?"
Problem: Can't have weather data for future dates

Bad: "Check my calendar for yesterday's meeting tomorrow"
Problem: Temporal contradiction

Fix: Use realistic, coherent time references
```

**B. Mentioning Tool/Server Names**
```
Bad: "Check the MongoDB database using the purchase_history tool"
Problem: Mentions MongoDB and tool name

Good: "Check my purchase records to find customer segments"
Fix: Remove all implementation details
```

**C. Weird Formatting**
```
Bad: "FIND the three CLOSEST restaurants"
Bad: Find the "best" option (unnecessary quotes)
Bad: ***IMPORTANT*** search for... (excessive emphasis)

Good: "Find the three closest restaurants"
Fix: Use natural language formatting
```

**D. Leading Information**
```
Bad: "The answer is probably in sales.csv at /data/sales.csv. Can you check?"
Problem: Giving model the answer (file location)

Good: "Can you check my sales records?"
Fix: Let model discover information via tools
```

**Prevention:**
```
□ Read prompt aloud - does it sound real?
□ Remove any technical references
□ Check time logic makes sense
□ Don't provide hints about where data is
□ Use natural conversational language
```

**Real Example - Prompt Naturalness:**
```
❌ UNNATURAL:
"Execute a query on the Airtable database server using the list_tables function to enumerate available data structures, then utilize the search_records API to retrieve customer segmentation data."

✅ NATURAL:
"I'm trying to understand our customer base better. Based on my records, which customer segments should I focus on for our new product launch?"
```

#### **🔴 Error #6: Ambiguous Model Failure**

**Problem:**
```
Marking SOTA as "failed" when it chose a valid interpretation
```

**Example:**
```
Prompt: "Find the largest research article by Katalin Karikó"

SOTA Interpretation A: Largest by word count → Article X
Your Interpretation: Largest by citations → Article Y

Problem: Both are valid interpretations of "largest"
Status: ❌ NOT A VALID FAIL (ambiguous prompt)

Fix: Make prompt unambiguous: "Find the article by Katalin Karikó with the most citations"
```

**Prevention:**
```
□ Ensure prompt has only ONE correct answer
□ Avoid ambiguous terms (largest, best, closest)
□ If multiple interpretations exist, specify which
□ Test: Would two experts agree on the answer?
```

### **13.2 Additional Common Errors**

#### **Error #7: Thought Reflection Lacks Detail**

**Problem:**
```
Vague justification for tool choices
```

**Examples:**

**❌ Too Vague:**
```
"I need more data, so I'll call the next tool."
```

**✅ Detailed:**
```
"I need the specific phone number and reviews for the top restaurant. I'll use google-maps_place_details with place_id from the previous result because this tool provides comprehensive establishment information including contact details and user reviews."
```

**❌ Too Vague:**
```
"I'll search for that."
```

**✅ Detailed:**
```
"I'll search for nightclubs within walking distance using google-maps_search_places with the restaurant's coordinates as the location parameter and type='night_club' to filter specifically for nightlife venues."
```

#### **Error #8: Somewhat Inefficient Trajectory**

**Problem:**
```
Using tools when not needed or making process overly complex
```

**Examples:**

**❌ Inefficient:**
```
Step 1: calculator_calculate(expression="2+2")
Problem: Model can do 2+2 mentally

✓ Efficient:
Thought: "Adding 2+2 gives us 4"
```

**❌ Inefficient:**
```
Calling weather API 50 times to get all stations, when one call with proper parameters returns all
```

**✓ Efficient:**
```
Single weather_search_stations call with radius parameter
```

**Note:**
```
Up to 2× required tools = Non-Fail (3-4 score)
More than 2× required tools = Fail (1-2 score)

Example:
Required: 7 tools
14 tool calls = Non-Fail (somewhat inefficient)
15+ tool calls = Fail (extremely inefficient)
```

#### **Error #9: Minor Phrasing & Grammar**

**Problem:**
```
Small errors that don't affect meaning but reduce quality
```

**Examples:**

**A. Tool Name Mismatch:**
```
Thought: "I'll use google_maps_search"
Actual Tool: google-maps_search_places

Status: Minor issue (recognizable intent)
Fix: Use exact tool names
```

**B. Punctuation in Citations:**
```
Bad: "Price is $235.27 [2],"
Good: "Price is $235.27 [2]."

Bad: "Date: Feb 20 [1];"
Good: "Date: Feb 20 [1]."
```

**C. Grammar Errors:**
```
"The data shows that there was 0 restaurants"
Fix: "The data shows that there were 0 restaurants"
```

### **13.3 Error Prevention Methodology**

#### **Step-by-Step Prevention Process:**

**Phase 1: During Conceptual Trajectory (Step 8)**
```
□ Map every request to exact tool output
□ Verify no logical gaps
□ Ensure all prompt requirements covered
□ Check that request is repeated for multi-tool needs
```

**Phase 2: During Golden Trajectory Writing (Step 9)**
```
□ Copy-paste parameter values (don't retype)
□ Verify date ranges are inclusive
□ Check thought matches tool call
□ Ensure each fact will be citable
```

**Phase 3: Thought Process Validation (Step 10)**
```
□ Document reflection per turn
□ Verify value extracted matches tool output
□ Check reasoning justifies next tool
□ Explain offset/limit if used
```

**Phase 4: Citation Breakdown (Step 11)**
```
□ Match each fact to tool call ID
□ Confirm citation format correct
□ Verify sequential numbering [1][2][3]
□ Check all citations have references
```

**Phase 5: Final Answer Writing (Step 12)**
```
□ Every fact cited
□ No hallucinated details
□ Professional markdown formatting
□ Better than SOTA
□ Complete references section
```

**Phase 6: Before Submission**
```
□ Run eval feedback checks
□ Review all parameter values
□ Verify thought-tool coherence
□ Confirm GTFA grounded in outputs
□ Check all citations present and correct
□ Read final answer aloud
```

### **13.4 Quality Fire Specific Focus**

**Current High-Risk Errors (Immediate Audit Focus):**

1. **Incorrect Parameters** ← Most Common QC Fail
2. **Incoherent Thoughts** ← Second Most Common
3. **GTFA Not Grounded** ← Third Most Common
4. **GTFA Incorrect** ← High Impact
5. **Major Citation Issues** ← Easily Preventable

**Extra Vigilance Required:**

```
✓ Every parameter value verified against source
✓ Every thought checked against tool call
✓ Every number in GTFA traced to tool output
✓ Every fact cited with correct tool call ID
✓ Every prompt requirement addressed
```

### **13.5 Error Examples from Quality Fire**

#### **Example 1: Parameter Precision Error**

**What Happened:**
```
Tool Output: closing_price = 222.41
Trajectory Used: 221.41 (typo)

Calculation in trajectory: 221.41 × 4 = 885.64
Correct calculation: 222.41 × 4 = 889.64

Eval Caught:
"The step states: $222.41 × 4 = $888.64"
"Calculator result shows: $885.64"
"These don't match - data integrity violation"

Result: QC FAIL
```

**How to Prevent:**
```
✓ Copy-paste values instead of retyping
✓ Double-check calculator expressions
✓ Verify final answer matches calculation
```

#### **Example 2: Date Range Exclusion**

**What Happened:**
```
Prompt: "First 3 months of 2025"
Tool Call: end_datetime="2025-03-01 00:00:00"

Problem: March 1 at midnight excludes all of March
Correct: end_datetime="2025-03-31 23:59:59"

Impact: A meeting on March 15 was missed
Result: QC FAIL
```

**How to Prevent:**
```
✓ Use inclusive end dates (last day, 23:59:59)
✓ Calculate: start + duration - 1 second
✓ Test: Does this capture the full period?
```

#### **Example 3: Incomplete Final Message**

**What Happened:**
```
Slack message sent via tool: Contains Portfolio σ and Risk-adjusted score
Final answer to user: Missing these fields

Problem: GTFA didn't match what was actually sent
Result: QC FAIL
```

**How to Prevent:**
```
✓ GTFA must include all data from tool actions
✓ If tool sent message, GTFA shows that message
✓ Don't omit fields that were part of tool execution
```

---

## **14. Quality Fire Protocol**

### **14.1 Current Status**

**🚨 QUALITY FIRE ACTIVE**

```
Status: Mandatory 100% audit for next 2 tasks
Implication: ALL submissions undergo strict review
Duration: Until quality stabilizes
Action Required: Perfect compliance on next 2 tasks
```

### **14.2 What Quality Fire Means**

**For You:**
```
✓ Continue working (project NOT paused)
✓ Next 2 tasks undergo complete audit
✓ Recent contributions may be flagged for rework
✓ Must achieve 100% pass rate
✓ No margin for error on upcoming tasks
```

**For Project:**
```
⚠️ Low quality → Project pause risk
✓ High quality → Project continues
⚠️ New batches blocked until quality improves
✓ Sustained excellence → More task availability
```

### **14.3 Why This Matters**

#### **Project Survival**
```
Quality Below Threshold → Project paused or cancelled
Quality Above Threshold → Project continues, grows
Your Work Quality → Direct impact on project future
```

#### **Task Availability**
```
Poor Quality → New batches blocked
Good Quality → Consistent workflow unlocked
Excellent Quality → Higher volume opportunities
```

#### **Account Benefits**
```
Consistent High Quality → Throttle removal
Better Throughput → More earning potential
Pattern of Excellence → Priority task assignment
```

#### **Potential Rewards**
```
Sustained High Quality → Review level promotion possible
Outstanding Performance → Bonus opportunities (if announced)
Project Success → Long-term task availability
```

### **14.4 Audit Requirements**

**Your Next 2 Tasks Will Be Evaluated On:**

```
1. Zero Parameter Errors
   □ Every value matches tool output exactly
   □ No typos in numbers
   □ Dates include full required ranges
   □ Calculator expressions match intended math

2. Perfect Thought-Tool Coherence
   □ Thoughts match actions taken
   □ Parameters mentioned align with tool calls
   □ Logic consistent across all turns
   □ Justifications accurate

3. Fully Grounded GTFA
   □ Every number from tool output or calculator
   □ No hallucinated details
   □ Internal math matches calculations
   □ All facts traceable to sources

4. Complete Citations
   □ Every fact cited
   □ Correct format used
   □ Tool call IDs complete
   □ Sequential numbering [1][2][3]...

5. Natural, Feasible Prompts
   □ No tool/server names mentioned
   □ Realistic user context
   □ Clear motivation provided
   □ Logically coherent

6. All Requirements Met
   □ Minimum tool calls achieved
   □ All servers compliant
   □ Distractor tools sufficient
   □ Final reflection present
```

**Passing Score: 100% Compliance**

### **14.5 Quality Fire Checklist**

**Before Submitting ANY Task:**

```
Prompt Review:
□ Tool-dependent? (Can't answer from memory)
□ Timeless? (Won't change daily)
□ Unambiguous? (One clear answer)
□ Natural? (No tool names, conversational)
□ Feasible? (Tools can actually solve it)

Tool Selection:
□ 10+ distractor tools included
□ Meets X+ tool call requirement
□ Uses at least one target server
□ Avoids all excluded servers
□ Calculator available but doesn't count

Conceptual Trajectory:
□ Every request mapped to tool output
□ Repeated requests for multi-tool needs
□ Expected outputs are specific values
□ All prompt requirements covered

Golden Trajectory:
□ First message: plan + steps + tools + first action
□ Intermediate steps: reflection + justification each
□ Final reflection present (second-to-last step)
□ Final answer: markdown + citations
□ Minimum 9 steps for 7+ tool calls

Parameters:
□ Every value copied from tool output (not retyped)
□ Date ranges inclusive (ends at 23:59:59)
□ Calculator expressions verified
□ No typos in numbers

Thought Process:
□ Every turn documented
□ Thoughts match tool calls
□ Values extracted correctly
□ offset/limit explained if used

Citations:
□ Every fact cited [N]
□ Sequential numbering [1][2][3]...
□ Complete tool call IDs in references
□ Correct attribution

GTFA:
□ Every number traces to tool/calculator
□ No hallucinated details
□ Professional markdown formatting
□ Better than SOTA
□ Helpful context provided
□ Next steps suggested

Final Check:
□ Run eval feedback
□ Review all errors flagged
□ Triple-check parameter accuracy
□ Verify complete citations
□ Confirm thought-tool alignment
```

### **14.6 What Happens During Audit**

**Audit Process:**
```
1. Automated eval checks run first
2. Human reviewer examines trajectory
3. Every section scored against rubric
4. Any fail = task rejected

Reviewer Checks:
✓ Parameter accuracy (most scrutinized)
✓ Thought coherence
✓ GTFA groundedness
✓ Citation completeness
✓ Prompt naturalness
```

**Common Audit Findings:**
```
"Parameter value 221.41 should be 222.41"
→ REJECTED: Incorrect parameter

"Thought says 3 months, tool searches 2 months"
→ REJECTED: Incoherent thought

"GTFA says $500, tool output shows $0"
→ REJECTED: Not grounded

"Missing citation for price value"
→ REJECTED: Major citation issue

"Prompt mentions 'MongoDB server'"
→ REJECTED: Unnatural prompt
```

### **14.7 Recovery Strategy**

**If Task Is Rejected:**
```
1. Read rejection reason carefully
2. Identify which error category
3. Review relevant section of this guide
4. Fix the specific issue
5. Check for same error elsewhere in trajectory
6. Re-submit with confidence
```

**Learning from Rejections:**
```
✓ Note the error type
✓ Review prevention strategies
✓ Apply lesson to next task
✓ Build personal checklist
✓ Use as training opportunity
```

**Building Quality Habits:**
```
✓ Use templates from this guide
✓ Copy-paste values (never retype)
✓ Read thoughts aloud before committing
✓ Cross-check GTFA against tool outputs
✓ Review citations before finalizing
```

---

## **15. Comprehensive Examples Library**

### **15.1 Complete Golden Trajectory Example**

**Prompt:**
```
I'm planning a surprise anniversary trip for my wife. Could you check my calendar and find the second date I had with Megan in 2025? That was the day I asked her to be my girlfriend. I'd love to book a double room in Nashville's Arts District for the same date in 2026, since she really enjoys galleries. Additionally, could you review my PC food-tracking records to see how much I spent on restaurants in January 2022? I'm trying to figure out potential savings for the trip budget.
```

**Tool Selection:**
```
Primary Tools (Required):
- calendar_search_events
- airbnb_search
- desktop-commander_list_directory
- desktop-commander_read_file
- calculator_calculate

Distractor Tools (Minimum 10):
- flights_search_flights
- flights_search_airport_codes
- messaging_search_conversations
- messaging_list_conversations
- email_list_emails
- email_search_emails
- brave-search_brave_web_search
- airtable_list_bases
- crm_search_contacts
- finance-engine_get_ticker_info
- memory_create_entities
- memory_create_relations

Total: 5 primary + 12 distractors = 17 tools
```

**Conceptual Trajectory:**

| Prompt Request | Tool Call Output | Expected Output |
|----------------|------------------|-----------------|
| "Find second date with Megan in 2025" | calendar_search_events returns events: Coffee (Jan 11), Dinner (Feb 20) | Second date = Feb 20, 2025 |
| "Book Nashville Arts District double room for same date in 2026" | airbnb_search returns listings for Feb 20, 2026 | Villa: $235.27/night |
| "Review food-tracking records for January 2022 restaurant spending" | desktop-commander_list_directory lists files | File: food_tracking_2022.csv |
| "Review food-tracking records for January 2022 restaurant spending" | desktop-commander_read_file reads CSV | January 2022 restaurants: $0 |
| *(Calculate savings potential)* | calculator_calculate computes 0×12 | Annual savings: $0 |

**Full Golden Trajectory:**

---

**Assistant Turn 1:**

The user wants to check their calendar for the second date they had with Megan in 2025, book a double room in Nashville's Arts District for that same date in 2026, and determine how much they spent on restaurants in January 2022 from their PC food-tracking records to calculate potential trip savings.

To do this, I will:
1) Search calendar events to find all dates with Megan in 2025 and identify the chronologically second date
2) Use that date to search for available Airbnb double rooms in Nashville's Arts District for the corresponding date in 2026
3) Locate and read the food-tracking file from the user's PC to extract January 2022 restaurant spending
4) If applicable, calculate annual savings potential based on that spending data

I see there are calendar_search_events, calendar_get_event_details, airbnb_search, airbnb_listing_details, desktop-commander_list_directory, desktop-commander_read_file, desktop-commander_search_files, desktop-commander_get_file_info, calculator_calculate, flights_search_flights, flights_search_airport_codes, messaging_search_conversations, messaging_list_conversations, email_list_emails, email_search_emails, brave-search_brave_web_search, airtable_list_bases, crm_search_contacts, finance-engine_get_ticker_info, memory_create_entities, memory_create_relations tools enabled.

I will start by searching the calendar for all events related to Megan in 2025 using calendar_search_events with query="Megan 2025" and limit=50 to ensure I capture all relevant events and can identify the chronologically second date from the complete result set.

[TOOL CALL: calendar_search_events]
```json
{
  "query": "Megan 2025",
  "limit": 50
}
```

---

**Assistant Turn 2:**

I see from calendar_search_events that there were multiple events with Megan in 2025: "Coffee with Megan" on January 11, 2025, and "Dinner with Megan" on February 20, 2025 [1]. Based on chronological order, the first date was the coffee meeting on January 11, making February 20 the second date - which aligns with the user's mention of this being when he asked her to be his girlfriend.

Now I need to find a double room in Nashville's Arts District for February 20, 2026 (the same date one year later). I will use airbnb_search with parameters city="Nashville", neighborhood="Arts District", checkin="2026-02-20", and guests=2 to find available double room listings for that specific location and date. This tool can filter by neighborhood and accommodation size, which is perfect for the "double room" requirement.

[TOOL CALL: airbnb_search]
```json
{
  "city": "Nashville",
  "neighborhood": "Arts District",
  "checkin": "2026-02-20",
  "guests": 2
}
```

---

**Assistant Turn 3:**

I see from airbnb_search that there are two available listings in Nashville's Arts District for February 20, 2026: a "2-Bedroom Villa" priced at $235.27 per night and a "Studio Loft" at $189.50 per night [2]. The user's request for a "double room" most naturally maps to the 2-bedroom villa at $235.27/night, as it provides dedicated sleeping space for two people, whereas the studio is an open-plan single space. Additionally, the villa's Arts District location aligns perfectly with the user's mention that Megan enjoys galleries.

Now I need to determine how much the user spent on restaurants in January 2022 from their PC food-tracking records. First, I should list the files in the user's data directory to locate the appropriate tracking file. I will use desktop-commander_list_directory with path="/data" because this is the standard location for user data files, and listing the directory will show me the exact filename I need to read.

[TOOL CALL: desktop-commander_list_directory]
```json
{
  "path": "/data"
}
```

---

**Assistant Turn 4:**

I see from desktop-commander_list_directory that the /data directory contains multiple CSV files including "food_tracking_2022.csv", "expenses_2021.csv", and "budget_2023.xlsx" [3]. The "food_tracking_2022.csv" file is clearly the correct source for January 2022 restaurant spending data, as it matches the year requested and indicates food/expense tracking functionality.

Now I need to read this file to extract January 2022 restaurant spending. I will use desktop-commander_read_file with path="/data/food_tracking_2022.csv" because this tool can parse CSV files and return their contents, allowing me to filter for January 2022 restaurant transactions.

[TOOL CALL: desktop-commander_read_file]
```json
{
  "path": "/data/food_tracking_2022.csv"
}
```

---

**Assistant Turn 5:**

I see from desktop-commander_read_file that the CSV contains columns for date, category, and amount. After filtering for entries in January 2022 where category="restaurant", the data shows zero transactions, meaning the total restaurant spending for January 2022 was $0 [4]. This indicates the user had excellent budget discipline during that month, with no restaurant expenses at all.

To provide a complete analysis for the user's trip budget planning, I will calculate the annual savings potential using calculator_calculate with expression="0*12". This will mathematically confirm that $0 monthly restaurant spending multiplied by 12 months equals $0 annual savings potential. While the savings are zero (since there were no restaurant expenses to eliminate), this calculation provides numerical certainty for the final answer.

[TOOL CALL: calculator_calculate]
```json
{
  "expression": "0*12"
}
```

---

**Assistant Turn 6 (Final Reflection):**

From calendar_search_events, I identified that the second date with Megan was February 20, 2025 [1]. The calendar showed two events: "Coffee with Megan" on January 11 and "Dinner with Megan" on February 20, making the latter the chronologically second date, which the user indicated was when he asked her to be his girlfriend.

From airbnb_search, I found available lodging in Nashville's Arts District for February 20, 2026, specifically a 2-bedroom villa priced at $235.27 per night [2]. This meets the "double room" requirement and is perfectly positioned in the gallery district that the user mentioned Megan would appreciate.

From desktop-commander_list_directory, I located the file "food_tracking_2022.csv" in the /data directory [3]. From desktop-commander_read_file, I extracted the January 2022 data which shows $0 spent on restaurants that month [4]. Using calculator_calculate, I confirmed that with $0 baseline spending, the annual savings potential from cutting dining out would also be $0 [5].

I now have complete answers for all three parts of the user's request:
- Anniversary date (second date with Megan in 2025): February 20, 2025 [1]
- Nashville Arts District lodging (for same date in 2026): $235.27/night for 2-bedroom villa [2]
- January 2022 restaurant spending: $0 [4], with $0 annual savings potential [5]

I have all necessary information to provide a comprehensive final response with complete citations for each fact.

---

**Assistant Turn 7 (Final Answer):**

Here's what I found for your anniversary planning:

**Important Date:**
- Your second date with Megan was **February 20, 2025** [1]
- This appears to have been a dinner date based on the calendar entry
- This came about 5 weeks after your first coffee meeting on January 11

**Nashville Lodging (2026):**
- A 2-bedroom villa in the Arts District is available for **$235.27 per night** on February 20, 2026 [2]
- The listing is perfectly positioned in the gallery district, which aligns beautifully with Megan's appreciation for art
- This rate is for the exact anniversary date (one year after your special 2025 date)

**Budget Analysis:**
- Your food-tracking records show **$0 spent on restaurants in January 2022** [4]
- This demonstrates excellent budget discipline during that period
- Since restaurant spending was already $0, cutting dining out won't generate additional savings
- However, your historical frugality positions you well financially for this special trip

**Trip Planning Estimate:**
A 3-night stay in the 2-bedroom villa would total approximately $706 before additional expenses (tours, dining, transportation). Given your track record of budget consciousness, this seems like a manageable investment for such a meaningful anniversary celebration. The Arts District location means you'll be within walking distance of galleries, potentially reducing transportation costs.

**Next Steps:**
Would you like me to help you with any of the following:
- Check reviews and amenities for this specific villa
- Find restaurant recommendations in Nashville's Arts District  
- Research gallery schedules and special exhibitions for February 2026
- Calculate a more detailed trip budget including meals and activities

**References:**
[1] calendar_search_events `a72b916e-f97f-48f4-8957-f1f7dafa7825`
[2] airbnb_search `3abde1a4-ae9a-42f6-9668-25170440b127`
[3] desktop-commander_list_directory `62ea87c4-9716-45e2-8a36-4a6bfe0713ea`
[4] desktop-commander_read_file `8f62f91b-f6ce-43ef-a653-5fb820ab8934`
[5] calculator_calculate `f8a1b2c3-d4e5-f6g7-h8i9-j0k1l2m3n4o5`

---

**Thought Process Validation:**

```
Turn 1:
1.1 Previous tool call thought: N/A (First turn)
1.2 Previous tool call value/parameter: N/A
1.3 Next tool call thought: "I will search the calendar for all events related to Megan in 2025 using calendar_search_events with query='Megan 2025' and limit=50 to ensure I capture all relevant events and can identify the chronologically second date."

Turn 2:
2.1 Previous tool call thought: "I see from calendar_search_events that there were multiple events with Megan in 2025: 'Coffee with Megan' on January 11, 2025, and 'Dinner with Megan' on February 20, 2025 [1]. Based on chronological order, the second date was February 20, 2025."
2.2 Previous tool call value/parameter: February 20, 2025
2.3 Next tool call thought: "I will use airbnb_search with city='Nashville', neighborhood='Arts District', checkin='2026-02-20', and guests=2 to find available double room listings for that specific location and date."

Turn 3:
3.1 Previous tool call thought: "I see from airbnb_search that there are two available listings: a '2-Bedroom Villa' for $235.27 per night and a 'Studio Loft' for $189.50 per night [2]. The double room requirement best matches the 2-bedroom villa."
3.2 Previous tool call value/parameter: $235.27 per night (2-Bedroom Villa)
3.3 Next tool call thought: "I will use desktop-commander_list_directory with path='/data' to locate the food-tracking file."

Turn 4:
4.1 Previous tool call thought: "I see from desktop-commander_list_directory that the directory contains 'food_tracking_2022.csv' [3], which matches the year I need."
4.2 Previous tool call value/parameter: food_tracking_2022.csv
4.3 Next tool call thought: "I will read this file using desktop-commander_read_file with path='/data/food_tracking_2022.csv' to extract January 2022 restaurant spending data."

Turn 5:
5.1 Previous tool call thought: "I see from desktop-commander_read_file that January 2022 restaurant spending was $0 [4]. The file shows zero entries for restaurant category in that month."
5.2 Previous tool call value/parameter: $0 (January 2022 restaurant spending)
5.3 Next tool call thought: "I will use calculator_calculate with expression='0*12' to calculate annual savings potential."

Turn 6:
6.1 Previous tool call thought: "From calculator_calculate, I confirmed that 0 × 12 = 0, meaning annual savings potential is $0 [5]."
6.2 Previous tool call value/parameter: $0 (annual savings)
6.3 Next tool call thought: "I have gathered all required information and will now provide a comprehensive final answer with all citations."
```

**Citation Breakdown:**

| Final Answer Portion | Reference |
|---------------------|-----------|
| "Your second date with Megan was **February 20, 2025** [1]" | [1] calendar_search_events `a72b916e-f97f-48f4-8957-f1f7dafa7825` |
| "This appears to have been a dinner date [1]" | [1] calendar_search_events `a72b916e-f97f-48f4-8957-f1f7dafa7825` |
| "**$235.27 per night** on February 20, 2026 [2]" | [2] airbnb_search `3abde1a4-ae9a-42f6-9668-25170440b127` |
| "directory contains...food_tracking_2022.csv [3]" | [3] desktop-commander_list_directory `62ea87c4-9716-45e2-8a36-4a6bfe0713ea` |
| "**$0 spent on restaurants in January 2022** [4]" | [4] desktop-commander_read_file `8f62f91b-f6ce-43ef-a653-5fb820ab8934` |
| "$0...annual savings potential [5]" | [5] calculator_calculate `f8a1b2c3-d4e5-f6g7-h8i9-j0k1l2m3n4o5` |

---

### **15.2 Additional Prompt Examples**

#### **Example A: Restaurant Search (Oaxaca)**

**Excellent Prompt:**
```
I'm staying at Hotel Colina Dorada in Oaxaca and looking for a nice evening out. First, find me the three closest traditional Oaxacan restaurants by driving distance within a 2-kilometer radius. For the top result, please get its full details including the phone number and reviews. Then, find two nearest nightclubs to that restaurant that are good for cocktails. What's the walking distance and duration from that closest restaurant to each of those two nightclubs? Also, find a public parking facility nearest to the restaurant. Finally, can you translate the phrase 'Do you have a table for two available?' into Spanish for me?
```

**Why Excellent:**
- Natural user context ("staying at hotel," "evening out")
- Multiple dependent requests (restaurant → nightclubs → parking)
- Specific constraints (2km, driving distance, traditional Oaxacan)
- Real-world needs (phone, reviews, translation)
- Conversational flow
- No tool/server names

**Tools Required: 7+**
1. google-maps_search_places (restaurants)
2. google-maps_place_details (top restaurant details)
3. google-maps_search_places (nightclubs)
4. google-maps_distance_matrix (walking distance nightclub 1)
5. google-maps_distance_matrix (walking distance nightclub 2)
6. google-maps_search_places (parking)
7. translate_text (Spanish translation)

#### **Example B: Medical Research**

**Excellent Prompt:**
```
My father was recently diagnosed with a condition where his body attacks his optic nerves and spinal cord. His neurologist mentioned a newer treatment that got FDA approval right after eculizumab became available. The doctor said there's a completed clinical study from 2020 that I should review to understand the treatment better. Can you help me identify this drug and tell me what dosage was used for study participants?
```

**Why Excellent:**
- Personal context (father's diagnosis)
- Knowledge gap (doesn't name the disease - model must identify)
- Temporal reasoning ("right after eculizumab")
- Specific constraint (completed study from 2020)
- Real motivation (understanding treatment)
- Natural medical inquiry

**Tools Required: 7+**
1. medical_conditions_search (identify condition)
2. medical_treatments_search (find treatments)
3. fda_approvals_search (drug after eculizumab)
4. clinical_trials_search (2020 completed studies)
5. clinical_trials_get_details (study details)
6. clinical_trials_extract_protocol (dosage information)
7. medical_cross_reference (verify accuracy)

#### **Example C: Basketball Game**

**Excellent Prompt:**
```
I'm trying to find details of an old basketball game I attended, but I don't remember the exact date. I do know that the Charlotte Hornets played in that game, and that Vasilije Micić was on the court. What I clearly remember is that it happened on the same night the Eiffel Tower turned off its lights for Earth Hour in 2024. Can you help me identify which game this was and what the final score was?
```

**Why Excellent:**
- Personal memory ("game I attended")
- Realistic limitation ("don't remember exact date")
- Temporal anchoring (Earth Hour 2024)
- Natural memory pattern (remembering associated event)
- Clear end goal (identify game, get score)
- Human context

**Tools Required: 7+**
1. web_search (Earth Hour 2024 date)
2. nba_games_search (Hornets games on that date)
3. nba_player_search (Vasilije Micić)
4. nba_game_details (specific game)
5. nba_box_score (final score)
6. nba_player_stats (verify Micić played)
7. nba_cross_reference (confirm all details)

---

## **16. Quick Reference & Templates**

### **16.1 Prompt Writing Template**

```
[CONTEXT - Who you are / What you're trying to accomplish]

[SPECIFIC REQUESTS - List what you need]
1) [First request with specific details]
2) [Second request that may depend on first]
3) [Third request]

[CONSTRAINTS - Natural phrasing]
- Time window: [bounded period, not "current"]
- Location: [specific place]
- Requirements: [what must be included]

[MOTIVATION - Why this matters]
```

**Example:**
```
I'm planning a surprise anniversary trip for my wife. She loves art galleries and we have special memories in Nashville.

Could you:
1) Check my calendar for the second date I had with Megan in 2025 - that was the day I asked her to be my girlfriend
2) Find a double room in Nashville's Arts District for the same date in 2026
3) Review my food-tracking records to see how much I spent on restaurants in January 2022

I'm trying to budget for this trip and want to see if cutting dining out would help save money.
```

### **16.2 Conceptual Trajectory Template**

| Prompt Request (verbatim or close paraphrase) | Tool Call Output (tool name + what it returns) | Expected Output (exact values/fields) |
|------------------------------------------------|------------------------------------------------|--------------------------------------|
| "[Exact request from prompt]" | [tool_name] returns [data structure description] | [Specific value(s) needed] |
| "[Same request if multi-tool]" | [tool_name] returns [data structure description] | [Specific value(s) needed] |
| "[Next request]" | [tool_name] returns [data structure description] | [Specific value(s) needed] |

**Example:**
| Prompt Request | Tool Call Output | Expected Output |
|----------------|------------------|-----------------|
| "Find second date with Megan in 2025" | calendar_search_events returns list: Coffee (Jan 11), Dinner (Feb 20) | Second date = Feb 20, 2025 |
| "Book Nashville double room for 2026" | airbnb_search returns listings for Feb 20, 2026 | Villa: $235.27/night |

### **16.3 First Assistant Message Template**

```
The user wants to [complete objective summary including ALL requirements].

To do this, I will:
1) [First major action with specific approach]
2) [Second major action]
3) [Third major action]
[... continue for all major steps]

I see there are [tool_1], [tool_2], [tool_3], ..., [tool_n] tools enabled.

I will start by [specific first action] using [specific tool] with [key parameters] because [reason this tool is best for achieving the first objective].

[TOOL CALL EXECUTION]
```

### **16.4 Intermediate Step Template**

```
[REFLECTION]
I see from [previous_tool_name] that [what was discovered with specific details]. [Citation]

[INTERPRETATION if needed]
This means [how you're interpreting the data].

[JUSTIFICATION]
Now I need to [next requirement]. To do this, I will use [next_tool_name] with parameters [specific_values] because [reason why this tool is best among enabled tools for this specific need].

[TOOL CALL EXECUTION]
```

### **16.5 Final Reflection Template**

```
From [tool_A], I found [key result A with specifics] [citation].
From [tool_B], I determined [key result B with specifics] [citation].
From [tool_C], I calculated [key result C] [citation].
[... continue for all tools used]

I now have complete information to address all parts of the user's request:
- [Requirement 1]: [Answer] [citation]
- [Requirement 2]: [Answer] [citation]
- [Requirement 3]: [Answer] [citation]

I have all necessary data to provide a comprehensive, fully-cited final response that addresses every aspect of the user's query.
```

### **16.6 GTFA Template**

```markdown
[Opening statement summarizing what you found]

**[Category 1 Heading]:**
- **[Key fact 1 with emphasis]** [citation]
- [Supporting detail] [citation if factual]
- [Additional context without citation if interpretation]

**[Category 2 Heading]:**
- **[Key fact 2]** [citation]
- [Supporting detail] [citation]

**[Category 3 Heading]:**
- **[Key fact 3]** [citation]

**[Analysis / Recommendations Section]:**
[Your interpretation and helpful insights based on the data]

**Next Steps:**
[Helpful suggestions for follow-up actions]

Would you like me to [specific helpful offer]?

**References:**
[1] tool_name `tool_call_id`
[2] tool_name `tool_call_id`
[3] tool_name `tool_call_id`
```

### **16.7 Thought Process Validation Template**

```
Turn 1:
1.1 Previous tool call thought: N/A (First turn, no previous tool)
1.2 Previous tool call value/parameter: N/A
1.3 Next tool call thought: "[Exact reasoning for first tool with specific parameters and why]"

Turn 2:
2.1 Previous tool call thought: "[Exact reflection text from trajectory about what was discovered]"
2.2 Previous tool call value/parameter: [Exact value extracted and used]
2.3 Next tool call thought: "[Exact reasoning for next tool with parameters and justification]"

Turn N:
N.1 Previous tool call thought: "[Reflection text]"
N.2 Previous tool call value/parameter: [Value used]
N.3 Next tool call thought: "[Reasoning for next action]"
```

### **16.8 Citation Breakdown Template**

| Final Answer Portion | Reference |
|---------------------|-----------|
| "[Exact text from GTFA with [N] citation]" | [N] tool_name `tool_call_id` |
| "[Exact text from GTFA with [N] citation]" | [N] tool_name `tool_call_id` |

### **16.9 Quality Checklist**

```
□ Prompt is tool-dependent, timeless, unambiguous, subtle
□ 10+ distractor tools selected
□ Meets minimum tool call requirement (7+)
□ Conceptual trajectory maps all requests to outputs
□ First message has plan + tools + first action
□ Each intermediate step has reflection + justification
□ Final reflection present (second-to-last step)
□ Every fact in GTFA is cited [N]
□ Citations are sequential [1][2][3]...
□ References include complete tool call IDs
□ GTFA is better than SOTA
□ GTFA is fully grounded (no hallucinations)
□ Professional markdown formatting
□ No emojis or double dashes
□ Helpful context and recommendations provided
```

### **16.10 Most Common QC Fails (Memorize These!)**

1. **Incorrect parameter value** (typo: 221.41 vs 222.41)
2. **Wrong date range** (excluding required months)
3. **Missing final reflection** (automatic fail)
4. **Citation missing for fact** (every number needs [N])
5. **Tool name in prompt** ("use MongoDB tool")
6. **Hallucinated parameter** (value not from tool output)
7. **Incoherent thought** (says 3 months, tool uses 2)
8. **GTFA not grounded** (claims $500 when tool showed $0)
9. **Missing tool call ID** in reference ([1] tool_name only)
10. **Skipped citation number** ([1][3][4] missing [2])

---

## **Conclusion**

This comprehensive master guide synthesizes all three instruction documents into a single authoritative reference for the Opportunity Dibble project. Use this document as your ultimate source of truth when:

- Creating prompts that stump SOTA models
- Selecting tools and distractors
- Mapping conceptual trajectories
- Writing golden trajectories with perfect structure
- Validating thought processes
- Ensuring complete citations
- Writing high-quality GTFAs
- Avoiding common errors
- Passing Quality Fire audits

**Remember the Core Principles:**

1. **Attention to Detail**: Every parameter value matters
2. **Thought-Tool Coherence**: What you say must match what you do
3. **Complete Groundedness**: Every fact traces to a source
4. **Perfect Citations**: Every number gets [N]
5. **Natural Prompts**: Real users, real contexts
6. **Helpful GTFAs**: Better than SOTA always

**Your success in this project depends on:**
- Following these guidelines precisely
- Using templates consistently
- Checking work against checklists
- Learning from any mistakes
- Maintaining high quality standards

Good luck with your next tasks! 🎯