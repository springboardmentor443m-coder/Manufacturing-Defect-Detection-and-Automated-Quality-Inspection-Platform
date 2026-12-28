# Final Demonstration Script (about 12 minutes)

**Before the demo:**
- The backend and frontend are running, and `GET /api/health/ready` shows 15 detectors and 15 classifiers.
- No synthetic production history is required. Use an MVTec import or upload project images before the demo.
- You're signed in as the admin. Have a quality engineer and a supervisor account ready.

| # | Time | Show | Say |
|---|---|---|---|
| 1 | 0:00 | **Landing page:** the animated hero, the counting-up results band, then the **severity calculator**. Pick *Unsure model*. | "An AI platform that inspects product images, finds and outlines defects, scores their severity and makes pass/fail decisions. This calculator is the exact formula the platform uses: size 30, location 25, type 25, confidence 20. Watch what happens when the model is unsure: the score drops to Medium and, because confidence is under 70, a person decides." |
| 2 | 0:45 | **Login**, then **Overview** | "Three roles: admin, quality engineer and supervisor. Every API endpoint enforces them, and 60 automated permission tests check that." |
| 3 | 1:30 | **MVTec Dataset:** open `bottle` and import 40 test images | "This is the industry benchmark: 15 products, 5,354 images and 73 defect types. Imported images keep their true labels, so we can check the AI against them." |
| 4 | 2:30 | **Batch → Run inspection** and watch the progress bar | "PatchCore learned what a good bottle looks like from defect-free images only. That's realistic, because real factories rarely have defect examples." |
| 5 | 3:30 | **Open an image:** heatmap (H), boxes, gauge, severity panel, ground-truth mask (M) | "The heatmap lines up with the real defect mask. This part is classified as *broken_large*, severity Critical, so it's REJECTED." |
| 6 | 4:30 | **Lot disposition** banner, then **Inspection report** (print preview) | "Each lot gets a verdict compared with a 5% AQL, and a signed inspection report." |
| 7 | 5:30 | **Benchmark camera simulator:** `screw`, capture test frames | "This clearly labelled benchmark tool uses MVTec images to exercise the camera workflow. Each frame is inspected as it arrives and stamped PASS or REJECT." |
| 8 | 6:30 | **Review Queue:** sign off a part with key 1 or 4 | "Below 70% confidence the system doesn't guess. A person decides, and that's logged. Here's a false alarm the model held back instead of scrapping it." |
| 9 | 7:30 | **Defect Analytics:** Pareto, severity mix, then the p-chart for `screw` | "The screw line slowly got worse. The Mann–Kendall trend test raised an alert days before the end of the run, while the classic rules missed it." |
| 10 | 8:45 | **Production Report** and CSV | "Yield, failures and top defect for each line, plus automatic insights." |
| 11 | 9:30 | **Detection Models:** open `cable` | "The validation is honest. mAP is 98.9% and the false-alarm rate is 3.2%, but this model can't see *cable_swap*, a logical defect where every patch looks normal. We document that." |
| 12 | 10:30 | **Processing Lab** | "This is the preprocessing module: denoise, CLAHE and sharpening, with the measured effect on noise, contrast and sharpness." |
| 13 | 11:00 | Press **T** (light mode, with the circular reveal), then **?** (shortcuts overlay) | "It works in light and dark mode, it's accessible (WCAG AA contrast, reduced-motion support), and every page is keyboard-driven." |
| 14 | 11:30 | Terminal: `pytest` (125 passing), `/api/health/ready`, `docker-compose.prod.yml` | "125 automated tests, CI on GitHub Actions, production Docker images and one-command deployment to Azure or AWS." |

**Backup if something fails:** every page works with the data that's already stored. If inspection is slow, open batch #2 (bottle, already inspected).
