# COMMIT.md: weekly push plan to the mentor's repository

> **For the owner (Tanisha) and for any AI agent helping her.**
> All the project work already exists in this repository (`tanishasharma1827/infosysspringinternship`).
> The mentor asked every intern to push their work, **gradually**, to **a personal branch in the
> mentor's project repository**. Evaluations happen in **weeks 2, 4, 6 and 8**.
> This file says **what to push, when, and exactly how**. Agents: read sections 1, 3 and 4 before running anything.

---

## 1. What the mentor asked for (email, 6 Nov 2026)

1. **Give your GitHub ID** in the mentor's spreadsheet. Ours is **`tanishasharma1827`**.
2. **Accept the collaborator invitation** to the mentor's project repository (it arrives by email and in GitHub notifications).
3. **Create your personal branch from the mentor's `main`**, named after you. Suggested: **`tanisha-sharma`**; match whatever format the other interns use.
4. **Push all work, code and commits only to that branch.** Never push to the mentor's `main`.

Evaluations follow the project brief's milestones:

| Evaluation | Milestone | What must be on the branch |
|---|---|---|
| End of **week 2** | Milestone 1 | Architecture, login and roles, image upload, inspection dashboard, MVTec AD integration |
| End of **week 4** | Milestone 2 | Image processing, defect detection models, predictions, inspection reports |
| End of **week 6** | Milestone 3 | Defect classification, severity scoring, analytics dashboard, trend monitoring |
| End of **week 8** | Milestone 4 | Deployment, testing and validation, documentation, presentation, final demo |

---

## 2. Calendar

**Assumption:** week 1 starts **Monday 9 Nov 2026**, the Monday after the onboarding email. If the mentor gives different evaluation dates, shift every row by the same number of days. **Push at least one day before each evaluation.**

| Week | Dates | Push (refs in this repo) | What it contains | Status |
|---|---|---|---|---|
| **1** | Mon 9 – Sun 15 Nov | **Onboarding** (section 3), then push `347a155` | Milestone 1 core: FastAPI backend, login and roles, upload and validation, MVTec loader, React frontend, Docker setup, docs, `MILESTONE_1.md` | ☐ |
| **2** | Mon 16 – Sun 22 Nov | Push `40f47b0` (this includes `589229f`), the tip of `milestone-1` | Verification on the real dataset, blur fix, the redesigned UI and landing page | ☐ |
| 🎯 | **≈ Fri 20 Nov** | **Evaluation 1: Milestone 1** | Demo: sign in → import bottle → dashboard | |
| **3** | Mon 23 – Sun 29 Nov | Push `9489a2e`, the tip of `milestone-2` | Preprocessing pipeline, quality reports, 15 PatchCore detectors with metrics, inspection monitor, `MILESTONE_2.md` | ☐ |
| **4** | Mon 30 Nov – Sun 6 Dec | No new code; check the branch (section 5) and rehearse | | ☐ |
| 🎯 | **≈ Fri 4 Dec** | **Evaluation 2: Milestone 2** | Demo: run inspection → heatmaps → model report | |
| **5** | Mon 7 – Sun 13 Dec | Push `2142ac7` | Classifier, severity framework, QC decisions, review queue, analytics and SPC, `MILESTONE_3.md` | ☐ |
| **6** | Mon 14 – Sun 20 Dec | Push `5894d24`, the tip of `milestone-3` | Milestone 3 fixes: size calibration, session handling, storage leaks | ☐ |
| 🎯 | **≈ Fri 18 Dec** | **Evaluation 3: Milestone 3** | Demo: review queue → defect analytics → control chart drift alert | |
| **7** | Mon 21 – Sun 27 Dec | Push `fb8dea4` (this includes `958c2f5`), the tip of `milestone-4` | Validation report, 1.7× optimisation, Docker and cloud deployment, CI, documentation, presentation, `MILESTONE_4.md` | ☐ |
| **8** | Mon 28 Dec – Sun 3 Jan | Push `main` (everything after Milestone 4) | Light/dark UI and motion, live Azure + Vercel deployment, `SETUP.md`, this file | ☐ |
| 🎯 | **≈ Thu 31 Dec / Fri 1 Jan** (holiday, so confirm the date) | **Evaluation 4: final demo** | Switch on the live demo with `SETUP.md`, present `docs/presentation/`, follow `docs/DEMO_SCRIPT.md` | |

Every ref above is in this repo's history: `git log --oneline main` shows all of them. The milestone branches `milestone-1` to `milestone-4` on `origin` end at the same commits.

### Notes on honesty and history
- **Don't rewrite commit dates or authors.** The commits carry the real dates the work was done (6–7 Nov 2026) and their real co-author lines. Pushing them in stages is fine, but backdating or forward-dating them (`--date`, `filter-repo`, rebasing to fake timestamps) would misrepresent the work. If the mentor asks why the dates are early, the honest answer is that the work was done ahead of schedule and released milestone by milestone.
- Never force-push to the mentor's repository.

---

## 3. One-time onboarding (week 1)

The **owner does these**: an agent must not accept invitations or sign in for her.
- [ ] Put `tanishasharma1827` in the mentor's spreadsheet.
- [ ] Accept the GitHub collaborator invite.
- [ ] Give the agent the **mentor repository URL**, e.g. `https://github.com/<org>/<repo>.git`, and the **branch name** to use.

**An agent can then run** this, in Git Bash at `E:\infosysspringinternship`:
```bash
MENTOR_URL="<mentor repo URL>"        # from the owner
BRANCH="tanisha-sharma"               # from the owner

git remote add mentor "$MENTOR_URL"   # once; check with: git remote -v
git fetch mentor

# Inspect the mentor's main BEFORE doing anything else, and report what's there
git log --oneline -5 mentor/main 2>/dev/null || echo "mentor main is EMPTY"
git ls-tree -r --name-only mentor/main 2>/dev/null | head -50
```
- If `mentor/main` contains a **folder layout or guidelines** (for example `interns/<name>/`, a CONTRIBUTING file, or a required structure), **stop and ask the owner** before merging anything. The project may need to live in a subfolder.
- Otherwise create the personal branch **from the mentor's main** and publish it:
```bash
git checkout -b "$BRANCH" mentor/main     # if mentor main is empty instead:  git checkout --orphan "$BRANCH" && git rm -rf . -q
git push -u mentor "$BRANCH"
```

---

## 4. The procedure for every scheduled push

Do one row of the calendar at a time. **Ask the owner to confirm before each `git push`**, because it publishes to the mentor's repository.

```bash
REF="<ref from the calendar>"            # e.g. 347a155, 40f47b0, 9489a2e, 2142ac7, 5894d24, fb8dea4, main
BRANCH="tanisha-sharma"
git fetch origin mentor
git checkout "$BRANCH"
git pull --ff-only mentor "$BRANCH"     # pick up anything the mentor added

# Merge the milestone into the personal branch, keeping the real history.
# --allow-unrelated-histories is needed only the FIRST time (our project history doesn't descend from mentor/main).
git merge --no-ff --allow-unrelated-histories "$REF" -m "Milestone N: <summary> (from tanishasharma1827/infosysspringinternship@$REF)"
```

**If the first merge has conflicts** (usually `README.md` or `.gitignore`, when the mentor's main already has them):
- For **project files**, keep the VisionInspect version: `git checkout --theirs <file>`.
- For the mentor's own files (guidelines, templates), keep theirs: `git checkout --ours <file>`.
- For `README.md`, keep VisionInspect's and add a link to the mentor's original text if it had instructions.
- Then run `git add <files> && git commit --no-edit`.
- **If unsure, stop and ask the owner.**

**Check, then push:**
```bash
git diff --stat "$REF" HEAD -- . ':(exclude)<mentor-only files, if any>'   # must be empty: the branch now holds exactly the milestone
git ls-files | grep -E '\.env($|\.)|\.pt$|^data/|\.db$' && echo "STOP: secret or large file tracked" || echo "clean"
git push mentor "$BRANCH"
```
Then tick the ☐ in section 2, add a line to section 6 (the push log), and commit this file to `origin/main`.

### What gets pushed, and what never does
**Pushed:** everything tracked in this repo at that ref.
- `backend/` (code, tests, scripts, `models/*/metrics.json` evaluation results)
- `frontend/`
- `docs/`
- `deploy/`
- `.github/`
- `docker-compose*.yml`
- `MILESTONE_*.md`, `README.md`, and from week 8 `SETUP.md` and `COMMIT.md`

**Never pushed:** these are already git-ignored, so `git push` can't send them, but don't `git add -f` them either.

| Excluded | Why |
|---|---|
| `data/` | MVTec AD, 5 GB, licensed separately |
| `backend/models/**/*.pt` | Model weights; retrain with the scripts |
| `backend/.env`, `.env.production` | Secrets |
| `frontend/.env.local` | Vercel token |
| `backend/visioninspect.db`, `storage/` | Local database and images |
| logs | — |
| The project-brief PDF | Untracked; it's the mentor's own document |

**Before the week 8 push:** `SETUP.md` contains the Azure VM's IP address and subscription ID. They aren't passwords, but the owner may prefer to replace them with placeholders in the copy pushed to the mentor's repo. Ask her.

---

## 5. Checking the branch before an evaluation

```bash
git fetch mentor
git log --oneline -8 mentor/tanisha-sharma            # the milestone merges are there
git diff --stat <REF> mentor/tanisha-sharma            # empty (apart from mentor-only files)
```
On GitHub, open the mentor repo, switch to the `tanisha-sharma` branch and check that `MILESTONE_N.md` renders.

**Demo readiness:**
- Locally: `SETUP.md` section 3.
- Live: `SETUP.md` section 2, switching the Azure VM on.
- **Switch it off again afterwards** (`SETUP.md` section 6).

---

## 6. Push log (agents: append a line after each push)

| Date pushed | Calendar week | Ref | Mentor branch head after push | Pushed by |
|---|---|---|---|---|
| — | — | — | — | — |
