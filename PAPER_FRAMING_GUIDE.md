# Paper Framing Guide — How to Draft, Not Just Report

**Purpose:** guidance on *how* to write the paper — tone, framing, narrative structure —
as distinct from the actual numbers/citations/facts.
Read this before drafting each section; it shapes how the content from gets presented.

---

## Part 1 — "Propose a method," not "report a project"

Guidance from project guide: the paper should read as proposing a method/idea, not as
a report of what was built and measured. This reframing applies to every section below.

**Core shift:** from *"we built X and measured it"* to *"we propose X, and here's why
it's better."* One-sentence test for the whole paper: does it sound like a build log, or
like a contribution being argued for?

### 1. Name the framework
Give the project a proper name (not the working title "PyViT-Sim"). Pick something that
names what's actually novel — referencing MX-quantization + hardware co-design + edge
FPGA. Once named, every section can say **"our proposed [Name] achieves..."** instead of
describing what was done in past tense. This is the single easiest, highest-impact change
— do it first, before drafting anything else.

### 2. Introduction: problem → gap → proposed method
Do not open with a build log. Structure instead as:
- **Problem:** ViTs are too heavy for resource-constrained edge FPGAs; existing
  quantization/hardware approaches either use ad-hoc INT8 (no standardized spec) or
  don't verify quantization end-to-end in hardware.
- **Gap:** none of the 11 cited works implement a bit-verified, OCP MX-compliant
  hardware pipeline with block-size selection driven by physical dataflow constraints.
- **Proposed method:** "We propose [Name], which combines (1) OCP MX-compliant
  quantization verified bit-exact in RTL, (2) a block-size selection strategy aligned to
  systolic array geometry, and (3) [others]."
- This becomes the 4 contribution bullets — phrased as **claims about the method**, not
  a list of things done.

### 3. Methodology: describe as a general technique, not a one-off build choice
Frame implementation choices as reusable design principles, with your specific numbers
as one instantiation of the principle — not as arbitrary choices made for this build.
- ❌ "We set block_size=16 because our array is 16×16."
- ✅ "We propose aligning the MX quantization block size to the systolic array's native
  tile dimension, eliminating cross-tile scale synchronization overhead. Our
  implementation uses a 16×16 array, so block_size=16."
Same fact, framed as a generalizable principle rather than an incidental choice.

### 4. Generalization study (incl. DeiT): frame as "robustness evaluation," not "we also tried some other models"
- ❌ "We also tested three more models out of curiosity."
- ✅ "To evaluate the robustness of our proposed quantization pipeline under
  distribution shift, we additionally test it against pretrained ViT variants not
  natively trained on the target dataset..."
This is also the fix for the DeiT-accuracy framing concern — see Part 2 below; the two
issues share one solution.

### 5. Results/Analysis: state the claim before the table, every time
Every table needs a lead-in sentence stating what claim it supports — the table is
**evidence for a stated claim**, not a data dump the reader interprets themselves.
> Example: "Table X validates that our proposed method achieves comparable or superior
> accuracy retention to existing FPGA ViT accelerators, while operating on substantially
> lower-power, lower-cost hardware."

### 6. Conclusion: restate the proposal, don't summarize activities
- ❌ "We built an accelerator and tested it on four models."
- ✅ "We proposed [Name], demonstrating that [core claim], validated through [X, Y, Z]."

---

## Part 2 — How to present the DeiT-Base (facebook/deit-base-patch16-224) low-accuracy result

Context: this model's accuracy drops to 26.60% (MX-INT4) in the generalization study.
Instinct to remove it or worry it "looks bad" — **do not remove it.** Reasoning and
correct handling below.

### 1. Do not remove it — it is real, reproducible data, not an error
Confirmed stable across two independent sample sizes (44.53% at n=128, 45.80% at n=500,
same pipeline, same mapping table as the other models). Removing a result because it's
unflattering is cherry-picking — a real credibility risk if noticed, much worse than a
low number.

### 2. It is not a weak result — it is your strongest evidence for a real finding
The number that matters is not "26.60%" in isolation, it's the **relative drop**:
45.80%→26.60% (19.2 points) vs. the primary model's 98.80%→97.20% (1.6 points) under the
identical pipeline. This is your clearest example of "approximation-pipeline degradation
is amplified under simultaneous distribution shift" — deleting it would delete your best
evidence for your own finding.

### 3. Framing rules for wherever this data appears
- Never present DeiT's numbers standalone — always alongside ViT-Base/ViT-Small for
  comparison.
- Lead with the takeaway explicitly in text: *"we observe that approximation-pipeline
  degradation is substantially amplified under simultaneous distribution shift — e.g.,
  DeiT-Base drops 19.2 points vs. the native model's 1.6-point drop."* State it, don't
  make the reader infer it from a table.
- Keep this in a clearly labeled secondary section (e.g. "Generalization Study" /
  "Robustness Evaluation") — never in the headline results table, which should stay
  focused on the primary CIFAR-10-native result (98.80%→97.20%), representing the
  accelerator's actual target use case.
- Add one framing sentence at first appearance of the low numbers: *"Note: absolute
  accuracy for ImageNet-pretrained models is capped by label-mapping and
  distribution-shift effects (see structural ceiling discussion); the relevant
  comparison is relative degradation across configurations, not the absolute value."*

### 4. Legitimate reason to exclude it (different from removing because it's unflattering)
Only valid if a real cause is diagnosed — e.g., investigating the open distillation-token
hypothesis (`RESULTS_CURRENT.md` §B.3) and finding the `SimpleViT` wrapper mishandles
DeiT's extra token, meaning the number reflects an evaluation-harness bug, not real model
behavior. In that case, state explicitly: *"DeiT-Base was excluded because [specific
diagnosed cause]"* — a defensible, honest exclusion, not a quiet deletion.

**Bottom line:** keep DeiT in the paper. Use it as intended evidence for the
distribution-shift-amplification finding. The "20-30% looks bad" concern is solved by
framing and placement (Part 2, points 3–4), not by deletion — and doing so also directly
implements the "propose a method, don't just report" shift from Part 1, since presenting
this as a deliberate robustness/stress-test evaluation is exactly the kind of thing a
method-proposing paper is expected to include.
