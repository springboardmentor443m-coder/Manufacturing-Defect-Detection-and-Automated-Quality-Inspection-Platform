# Mentor repository submission

Your mentor requires a personal branch, never main or another intern's branch. The existing personal branch for this project is `sivasankar-rachamadugu`. No pull request is required.

The source folder was supplied as a standalone workspace. A separate checkout of the existing personal branch is used for submission; do not initialize Git inside the dataset or local runtime folders.

```bash
git clone https://github.com/springboardmentor443m-coder/Manufacturing-Defect-Detection-and-Automated-Quality-Inspection-Platform.git
cd Manufacturing-Defect-Detection-and-Automated-Quality-Inspection-Platform
git switch sivasankar-rachamadugu
git branch --show-current
```

If the branch is not checked out after cloning, use `git fetch origin` and `git switch --track origin/sivasankar-rachamadugu`.

Copy the **contents** of the extracted VisionInspect-AI folder into your checked-out personal branch. Keep the original LICENSE. Replace the README on your own branch with the project README; never modify main. Include the hidden .gitignore, .dockerignore, .env.example, source files, docs, requirements and package-lock. Do not copy the archive, datasets, secrets, virtual environments, local data, node_modules or generated model weights. The prebuilt dist folder is ignored by Git; the mentor can rebuild it.

```bash
git status
git add .
git status
git commit -m "Implement VisionInspect AI inspection workflow"
git push -u origin sivasankar-rachamadugu
```

Review the staged files before committing. Keep future milestone commits descriptive and push ONLY to your personal branch. For example:

```bash
git add .
git commit -m "Train and evaluate MVTec metal nut anomaly model"
git push origin sivasankar-rachamadugu
```

Do not commit real credentials or data you lack permission to share. Do not use fake metrics, attendance or evaluation results. Explain which work is prototype, which data are synthetic, and which real-dataset results are measured.
