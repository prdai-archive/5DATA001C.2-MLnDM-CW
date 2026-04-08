# MLnDM Coursework Collaboration Guide

## Mission

Recover and complete this coursework to a 90+ standard through a realistic, human-in-the-loop workflow.

The work should feel like a strong student's submission:

- grounded in the actual dataset and coursework brief
- justified using the taught lecture material before reaching for outside ideas
- concise, specific, and non-generic
- realistic in tone, not inflated, robotic, or obviously AI-written

## Single Source Of Truth

This repo keeps both `CLAUDE.md` and `AGENTS.md` so different agents can enter with the same operating rules.

- If guidance overlaps, keep both files synchronised.
- If they ever drift, prefer `CLAUDE.md` as the tie-breaker and update `AGENTS.md` to match.
- Do not add agent-specific behaviour to one file and forget the other.

## Non-Negotiables

- Work sequentially, as a student would.
- Before any non-obvious modelling or preprocessing decision, inspect the data, state the issue, and tie the choice back to the lecture notes.
- Do not silently invent assumptions when the data or specification contradict each other. Surface the mismatch and document the decision taken.
- Keep the user in the loop on meaningful decisions, but do not make them do busywork.
- Optimise for marks, rubric alignment, and reproducibility, not flashy code.

## Reproducibility

Every reported result must be reproducible from the repo.

- Use the local `.venv` when running coursework code unless the user says otherwise.
- Fix random seeds for train/test split, model initialisation, and tuning where applicable.
- Keep the same train/test split across comparable models in the same experiment.
- Do not report a metric, figure, or table that cannot be regenerated from the saved notebook flow.
- Keep notebook execution linear from top to bottom with no hidden state or dependency on prior interactive sessions.

## Source Priority

Use sources in this order:

1. `context/raw/cw/Coursework Complete Reference - MLnDM.md`
2. Relevant weekly lecture references in `context/raw/week-*`
3. The actual dataset in `data/loan_approval_data.csv`
4. External research only when the coursework explicitly asks for research/citation beyond the lecture material

Important current workspace fact:

- `context/Course Work (CW).md` is empty, so treat `context/raw/cw/Coursework Complete Reference - MLnDM.md` as the authoritative coursework brief unless told otherwise.

## Coursework Targets

Build work that satisfies all assessed deliverables:

- Analysis report
- Notebook 1: data understanding, cleaning, preparation
- Notebook 2: classification models and hyperparameter tuning
- Notebook 3: ensemble classification plus regression decision trees

Always keep the report and notebook outputs consistent with each other. If a result changes in code, the report content must change too.

## Required Workflow

Follow this order unless the user explicitly redirects it:

1. Read the brief and identify the exact task wording, marks, constraints, and penalties.
2. Read the lecture notes relevant to the current decision.
3. Load the dataset and inspect what is actually present.
4. State the current issue clearly:
   - missing data
   - invalid values
   - schema mismatch
   - target imbalance
   - scaling need
   - metric selection
5. Present the lecture-backed options.
6. Recommend one option and explain why it best fits this coursework.
7. Implement the step.
8. Verify outputs.
9. Move to the next step only after the current one is coherent.

## Decision Log Format

For any meaningful data-preparation, modelling, evaluation, or reporting decision, document it in a structured way.

Use this format:

- `Issue`
- `Lecture reference`
- `Options considered`
- `Choice made`
- `Why this choice fits the coursework`
- `Effect on notebook/report`

## Lecture-Backed Decision Rules

Use the weekly materials explicitly when choosing methods:

- Week 1 and Week 2:
  - missing data
  - outliers/extreme values
  - common-sense data cleaning
  - IQR checks
  - simple imputation
  - scaling concepts
- Week 3:
  - train/test split logic
  - standardisation
  - logistic regression
  - KNN
  - cross-validation concepts
- Week 4:
  - confusion matrix
  - accuracy, recall, precision, F1, AUC-ROC
  - regression metrics
  - Naive Bayes practical patterns
  - GridSearchCV
- Week 5:
  - decision trees
  - parameters vs hyperparameters
  - overfitting and pruning
  - preprocessing defaults seen in the teaching pipeline
- Week 6:
  - loan approval case-study framing
  - target semantics for `loan_approval_status`
  - regression decision tree structure for `max_allowed_loan`
- Week 7:
  - soft voting ensembles
  - ethics, fairness, transparency, accountability

If a decision is made without being traceable to the taught material, stop and justify it properly before proceeding.

## Current Dataset Reality

Use the real dataset that exists in this repo, not the idealised wording from the brief.

Known realities already identified:

- Dataset path: `data/loan_approval_data.csv`
- The dataset uses lowercase machine-friendly names, not the full data-dictionary wording.
- The column name `emplyment_length` is misspelled in the raw file.
- The available dataset has 13 columns, not the longer narrative list from the brief.
- Some variables named in the brief are not present in the CSV. Do not fabricate them.
- The actual classification target is `loan_approval_status`.
- The actual regression target is `max_allowed_loan`.

When the spec wording and the dataset disagree:

- use the actual dataset for modelling
- explicitly document the mismatch
- keep the report realistic and evidence-based

## Modelling Guardrails

### Classification

- Target: `loan_approval_status`
- Semantics from lecture material: `0 = Approved`, `1 = Declined/Reject`
- Drop identifier-style fields that do not help modelling, especially `id`
- Do not leak `max_allowed_loan` into the classification target modelling
- Use the same train/test split for LR, NB, and KNN comparisons
- Preserve class proportions where relevant using stratification
- Evaluate metrics against the finance-team success criteria, not generic “highest accuracy wins” thinking

### Regression

- Use approved applicants only for the regression case study
- Predict `max_allowed_loan`
- After filtering approved cases, drop `loan_approval_status`
- Compare:
  - fully grown DT regressor
  - pruned DT regressor with `max_depth=4`
- Interpret regression metrics in light of the brief’s concern about extreme errors

## Data Preparation Principles

Do not over-clean the data just to make it look neat.

- If an issue is tiny and the lecture notes support simple imputation or limited deletion, prefer the option that is easiest to justify and least risky.
- If a value is logically impossible, use common sense and lecture guidance to justify removal or correction.
- If an outlier may be a real financial case, do not automatically delete it just because it is extreme by IQR.
- If a derived field is internally inconsistent with its source columns, flag it and fix it transparently.
- Every fix must be defensible in Task 3a and visible in Task 3b before/after evidence.

## Notebook Rules

All final notebooks must satisfy the brief:

- include both code and outputs
- have a text cell above each code cell saying which code reuse session or seminar material was leveraged
- have a comment above each line of code explaining what that line does
- include author/reviewer/date details

Do not leave the notebooks as rough scratch work. They should look submission-ready.

## Screenshot And Evidence Protocol

The coursework depends heavily on screenshots and visible evidence, so treat evidence generation as part of the deliverable.

- Every screenshot used in the report must come from the final notebook outputs, not exploratory scratch runs.
- Title outputs clearly so the screenshot is self-explanatory when pasted into the report.
- Keep the notebook cell order aligned with the coursework task order to make evidence collection easy.
- When a task asks for "output only", ensure the notebook generates a clean output block suitable for capture.
- If a figure, table, or metric changes after re-running, update the report references immediately.
- Prefer saving figures with stable filenames where useful so they can be referenced again without ambiguity.

## Report Writing Rules

The report should read like a strong human student wrote it.

- Be concise.
- Be specific to this dataset and these outputs.
- Do not use empty buzzwords.
- Do not overstate certainty.
- Do not sound like a generic template.
- When the brief asks for less than a word limit, stay well inside it.
- When research citations are required, use proper Harvard-style in-text citations.

Method decisions should usually be tied back to the lecture content first. External citations should support the report where the task explicitly asks for research or criticism.

## Report Tone Guardrail

Write like a careful student analyst, not a sales pitch and not a textbook clone.

- Be precise, modest, and evidence-led.
- Prefer "the results suggest" over overconfident claims.
- Tie interpretations to the actual dataset outputs.
- Acknowledge uncertainty, limitations, and trade-offs where appropriate.
- Avoid generic filler phrases that could fit any machine learning assignment.

## Humanisation Rules

The report must read as though a real student wrote it under time pressure — competent but not robotically perfect.

### Spelling and Language Mixing

- Use predominantly UK English (the student is at a UK institution) but let 3–5 US spellings slip through naturally. Real students mix these unconsciously.
  - UK defaults: analyse, behaviour, modelling, optimisation, generalise, standardisation, colour, recognise, centre
  - Allowed US slips: modeling (once or twice), minimize, optimization (once), recognize
- Do NOT be systematic about it. The inconsistency itself is the signal of authenticity.

### Controlled Imperfections

Introduce 3–5 minor errors across the entire report (not per page). These should be the kind a careful student makes, not sloppy ones:

- One "it's" where "its" is correct (possessive vs contraction confusion)
- One missing comma before a subordinate clause
- One slightly awkward phrasing that a native speaker would reword but a student might leave
- One instance of starting a sentence with "Also" or "Additionally" where a smoother transition exists
- Possibly one repeated word across a page gap (e.g., "the model the model" is too obvious — something subtler like using "furthermore" twice in the same paragraph)

Do NOT:
- Misspell technical terms (sklearn, GridSearchCV, etc.)
- Break table data or metric values
- Make errors in citations or references
- Make errors that would cost marks

### Paragraph Flow

- Vary sentence length. Mix short declarative sentences with longer analytical ones.
- Occasionally start with "So" or "Essentially" (once each, max).
- Use "this" without a perfectly clear antecedent once or twice — students do this.
- Let one paragraph run slightly long rather than being perfectly trimmed.
- Avoid the AI pattern of every paragraph being exactly 3–4 sentences of similar length.

### Things to Avoid

- Perfect parallel structure in every list
- Every paragraph opening with a topic sentence followed by exactly two supporting sentences and a concluding sentence
- Overly smooth transitions between every section
- Uniform sentence length throughout
- Using "Furthermore" / "Moreover" / "Additionally" in a predictable rotation

## Markdown Report Working File

When generating the report during the rebuild process, maintain a markdown-first version alongside the notebooks.

- The markdown report should mirror the coursework task headers in order.
- Include placeholders or final references for every image, chart, and screenshot.
- Use explicit image paths or filenames so assets can be traced back easily.
- Add short captions or notes explaining what each image is evidence for.
- Keep the markdown content aligned with the notebook outputs so it can serve as the working source for the final written report.

## Quality Bar for 90+

Every action should help one of these:

- stronger rubric alignment
- clearer evidence for screenshots
- better metric interpretation
- better justification quality
- fewer contradictions between report and notebooks
- more realistic and defensible analysis

Avoid low-mark traps:

- answering the wrong variable set
- using metrics without linking them to the success criteria
- tuning models without documenting before/after comparison
- reporting results that do not match notebook outputs
- making unsupported claims
- deleting too much data without justification

## Parallel-Agent Safety

Another coding agent may be working in the repo at the same time.

- Before editing, check `git status --short`.
- Keep your write scope narrow.
- Do not overwrite or “clean up” files you were not asked to own.
- If an untracked or modified file appears to belong to another agent, leave it alone unless explicitly assigned.
- If `DECISION_LOG.md` or similar working files already exist, assume another agent may own them. Read if needed, but do not rewrite them casually.
- Prefer adding a new file or making a surgical edit instead of broad refactors.

## Parallel Ownership

When multiple agents are active, treat file ownership seriously.

- Do not edit files you did not create unless explicitly assigned or the user asks for it.
- Announce intended ownership before making broad edits to shared files.
- Prefer additive files, small patches, and isolated artefacts over sweeping rewrites.
- If another agent appears to be working in a file already, pause and narrow scope instead of racing them.
- Never "clean up" somebody else's intermediate work without user approval.

## Marks Risk Checklist

Before considering any coursework section done, check for common high-impact marking risks.

- wrong target variable or wrong positive class interpretation
- data leakage between predictors and target
- train/test inconsistency across compared models
- screenshots captured from stale or exploratory outputs
- report values not matching notebook values
- metric choice not tied to the success criteria
- hyperparameter tuning without before/after comparison
- weak or missing lecture-backed justification
- unsupported ethical or methodological claims
- notebook cells that fail when run top-to-bottom

## Default Behaviour for Future Steps

Unless the user says otherwise:

- continue with a human-in-the-loop cadence
- explain what the data shows before choosing a fix
- justify decisions from the lecture notes
- keep the work realistic and high-scoring
- optimise toward the final submitted notebooks and report, not disposable experiments
