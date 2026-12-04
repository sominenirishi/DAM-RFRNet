# IEEE Paper Structure — Final Template
*(Sir's required section list, in exact order, with IEEE formatting conventions and the flow discipline layered in. Nothing from either source is dropped.)*

---

## IEEE formatting conventions to apply throughout
- Two-column layout, IEEEtran conference template (10pt body text).
- **Title:** follow the pattern `[Method/Technique] for [Problem] on/in [Target System]` — name the technique, the problem, and the deployment/application target in one line (the source manuscript's title, *"RL-based DVFS for Intermittent Computing on Supercapacitor-Powered IoT Nodes,"* does exactly this: technique → problem → target). Keep terminology consistent between the title and the body — the source paper's title said "Super capacitor" while the body used "supercapacitor" throughout; pick one spelling and use it everywhere, including the title.
- **Author/title block:** paper title, then each author's Name / Department / Institution / City, Country / email — same layout as the source manuscript.
- **Abstract** is a single run-in paragraph starting with bolded *"Abstract—"*, no citations inside it.
- **Index Terms** (your sir's "Keywords") use the bolded run-in *"Index Terms—"*, comma-separated.
- Sections numbered with **Roman numerals** (I, II, III...), titles in ALL CAPS.
- Subsections lettered **A, B, C...**, title case.
- Equations numbered in parentheses, flush right: `(1)`, `(2)`... referenced in prose as "(1)".
- **Figure captions go BELOW the figure** ("Fig. 1. ..."); **table captions go ABOVE the table** ("TABLE I").
- In-text citations as bracketed numbers `[1]`, ranges as `[1]–[3]`.
- References numbered to match citation order, IEEE style (initials + surname, "title in quotes," venue in italics, year, DOI).

---

## 1. Abstract (~200 words) + Index Terms (5 keywords)

**Abstract — compress the 5-move formula into ~200 words:**
1. Problem (1 sentence)
2. Gap in existing work (1 sentence)
3. Your proposed method, named (1–2 sentences)
4. Validation approach + headline result, combined into one tight sentence (dataset/seeds/baseline + the number)
5. One honest caveat/limitation (1 sentence)

At ~200 words you don't have room for redundancy — each sentence should do one job only. No citations inside the abstract itself.

**Index Terms:** exactly 5 keywords, ordered broad → specific (domain, sub-domain, technique, target system, one more specific term).

---

## 2. Introduction

Same funnel as before, compressed to lead into the two labelled sub-parts your sir wants:

Broad motivation → physical/practical constraint → alternative paradigm and the new problem it creates → existing mitigation → specific gap in how it's been applied → your proposed method, named.

Keep the register consistent across this whole section — plain technical prose throughout, no rhetorical opening flourish that shifts tone from the rest of the paper. Pick a register in the first line and hold it for the whole introduction (the source paper's one lapse was an opening line more rhetorical than anything that followed it).

### → Contributions (4 bullet points, bolded lead words)
Sir wants exactly four — split them so each does a distinct job rather than four versions of the same claim:
1. **Formulation** — the problem/system model you define
2. **Method/architecture built** — what you designed or implemented
3. **Validation methodology** — how rigorously you tested it (baselines, seeds/trials, any hardware-realistic step)
4. **Headline empirical result** — the number, stated once here

### → Overview of paper
A short, separate paragraph (not just the last line of the intro) previewing every remaining section by number: "Section II reviews... Section III... Section IV... Section V... Section VI concludes."

---

## 3. Literature Review

Same gap-driven pattern as before:
- Each cited work gets its **own paragraph** (don't run them together): *what it does* → *what it doesn't cover*.
- Close with **one synthesis sentence** combining all the individual gaps into the single collective gap your paper fills — this sentence is also your transition into Methodology.
- Every work you cite here should reappear later in the Results comparison table (Section 5) — that's what makes the comparison in Section 5 land as rigorous rather than arbitrary.

---

## 4. Methodology

Sir's format doesn't list a separate "problem formulation" section — fold it in here as the first subsection, before the algorithm, using the equation-then-glossary discipline:

### A. Problem Formulation / System Model
State your formal model (equation or tuple) → immediately bullet-list every symbol in it, in order of appearance. Repeat this pattern for every equation you introduce (state space, objective function, etc.). Never leave a symbol undefined for more than 1–3 lines.

### B–E. Proposed Method (as many lettered subsections as needed)
- Present the full **pseudocode/algorithm** as a numbered algorithm block, in detail — every step should be executable-level specific, not a vague description.
- Break the explanation into lettered subsections, each **anchored to specific line numbers** in the pseudocode ("Lines 5–7 compute...").
- Include the **architecture diagram** as a figure, introduced in prose before it's shown, captioned below it, and referenced by number ("as shown in Fig. 1").
- If you shift from "how the system is initialized" to "how it behaves/why it works" partway through, say so explicitly with a one-sentence transition rather than letting the shift happen silently.

---

## 5. Results, Analysis, and Comparison — flagged as the most important section

Because this is the section your sir weighted highest, give it the most subsections and the most depth of anything in the paper. Suggested structure:

### A. Experimental Setup
What you're comparing against (baselines), metrics used, number of trials/seeds, any hardware-in-the-loop or real-data validation step.

### B. Graphs
Narrate your main figure(s) panel-by-panel, in order. State each number **once**, at the point it's most relevant — don't re-quote the same figure numbers again in the table or comparison subsections; cross-reference instead ("as shown in Fig. 2(b)").

### C. Tables
Your main quantitative summary table(s). Table captions above the table, IEEE numbering (TABLE I, TABLE II...).

### D. Comparison
An explicit, structured comparison against the methods from your Literature Review — ideally as its own comparison table (columns: Method / Reference / Metric 1 / Metric 2 / ...). This is the subsection that makes "comparison" a real deliverable rather than an implied one — don't let it collapse into just restating your own numbers again.

### E. Discussion
One synthesis paragraph interpreting graphs + tables + comparison together, and explicitly stating why your method wins where it wins and where it doesn't (the honest-caveat discipline from the abstract should reappear here in more depth).

---

## 6. Conclusion

3–5 sentences:
1. Restate the method
2. **Restate the headline number(s)** so a reader who skips to the end still gets the payoff
3. Restate the one honest limitation (mirror the abstract's caveat — don't be more one-sided at the end than at the start)
4. One sentence of future work

---

## 7. References (at least 10)

- IEEE numbered format with DOIs.
- Minimum 10 — mix recent work (last 3–5 years) with foundational citations.
- Every reference must be cited at least once in the text; every in-text citation number must map correctly to the list.
- Check for duplicate entries before submitting (same paper listed twice under two numbers is an easy, embarrassing error to catch).

---

## Cross-cutting discipline (carries through every section)
- **Transition sentence at every section boundary** — end each section with a line that bridges into the next, rather than stopping on the last technical point.
- **Terminology consistency** — pick one spelling/phrasing per compound term (hyphenated vs. not) and check the whole draft for the alternate form before submitting.
- **Notation discipline** — every symbol defined within 1–3 lines of first appearing, no exceptions.
