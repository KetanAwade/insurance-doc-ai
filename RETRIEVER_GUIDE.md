# 📖 Retriever Guide — Insurance Doc AI

## Which Retriever Should I Use?

---

### 🔍 Similarity
**Best for:** Specific, direct questions
- What is the deductible amount?
- What is the policy number?
- Who is the insured?
- What is the premium?

Use this 80% of the time. Fast and reliable.

---

### 🔀 MMR (Maximal Marginal Relevance)
**Best for:** Broad questions needing diverse coverage
- What are all the exclusions?
- Summarize the coverage types.
- What are the different limits mentioned?

Avoids returning 4 chunks saying the same thing — pulls from different sections.

---

### 🧠 Multi Query
**Best for:** Vague or ambiguous questions
- What happens if I have an accident?
- Am I covered for theft?
- What does the policy not cover?

LLM rewrites your question 3 different ways and retrieves for each — catches more relevant chunks.

---

### 📂 Parent Document
**Best for:** Questions needing detailed context
- Explain the liability coverage section.
- What are the full terms for collision coverage?
- Walk me through the claims process.

Matches precisely but returns the full surrounding paragraph — better for long explanations.

---

### 🎯 Self Query
**Best for:** Questions about specific pages or specific files
- What is on page 5?
- What does PinnacleSure_Commercial_Auto_Policy say about deductibles?
- Show me information from page 10.

Only retriever that can filter by metadata — page number or filename.

---

## Summary Table

| Retriever | Best For | Avoid When |
|---|---|---|
| Similarity | Specific facts | Broad topics |
| MMR | Multi-part broad questions | Single specific facts |
| Multi Query | Vague/ambiguous questions | Simple direct questions |
| Parent Document | Detailed explanations | Quick lookups |
| Self Query | Page/file specific questions | General questions |

---

*Built by [Ketan Awade](https://linkedin.com/in/ketan-awade/) — Insurance Doc AI*