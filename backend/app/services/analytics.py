"""Manufacturing analytics (Module 7) and trend monitoring for Milestone 3."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.models import Batch, InspectionImage, QualityAssessment
from app.services import quality

LEVELS = ["none", "low", "medium", "high", "critical"]


def _assessed(db: Session, category: str | None = None, days: int | None = None) -> list[InspectionImage]:
    q = (select(InspectionImage).join(QualityAssessment)
         .options(selectinload(InspectionImage.assessment), selectinload(InspectionImage.prediction),
                  selectinload(InspectionImage.batch)))
    if category:
        q = q.where(InspectionImage.product_category == category)
    if days:
        q = q.where(InspectionImage.created_at >= datetime.now(timezone.utc) - timedelta(days=days))
    return list(db.scalars(q.order_by(InspectionImage.created_at)).all())


def _day(ts: datetime) -> str:
    return ts.date().isoformat()


def defect_analytics(db: Session, category: str | None = None, days: int = 30) -> dict:
    imgs = _assessed(db, category, days)
    if not imgs:
        return {"assessed": 0}
    A = [i.assessment for i in imgs]
    defective = [i for i in imgs if i.assessment.severity_level != "none"]

    outcomes = Counter(quality.outcome(a) for a in A)
    decisions = Counter(a.final_decision or a.decision for a in A)
    levels = Counter(a.severity_level for a in A)

    # Pareto of defect types
    types = Counter(i.assessment.defect_type or "unclassified" for i in defective)
    total_def = sum(types.values())
    pareto, cum = [], 0
    for t, n in types.most_common():
        cum += n
        pareto.append({"type": t, "count": n, "cumulative": round(cum / total_def, 4)})

    # Category × defect type matrix and severity mix per category
    matrix = defaultdict(Counter)
    sev_by_cat = defaultdict(Counter)
    for i in imgs:
        sev_by_cat[i.product_category][i.assessment.severity_level] += 1
        if i.assessment.severity_level != "none":
            matrix[i.product_category][i.assessment.defect_type or "unclassified"] += 1

    # Daily trend
    per_day = defaultdict(lambda: {"inspected": 0, "defective": 0, "failed": 0, "critical": 0, "sev": []})
    for i in imgs:
        d = per_day[_day(i.created_at)]
        d["inspected"] += 1
        a = i.assessment
        if a.severity_level != "none":
            d["defective"] += 1
            d["sev"].append(a.severity_score)
        d["failed"] += quality.outcome(a) == "fail"
        d["critical"] += a.severity_level == "critical"
    trend = [{"date": k, "inspected": v["inspected"], "defective": v["defective"], "critical": v["critical"],
              "defect_rate": round(v["defective"] / v["inspected"], 4), "yield": round(1 - v["failed"] / v["inspected"], 4),
              "mean_severity": round(float(np.mean(v["sev"])), 1) if v["sev"] else None}
             for k, v in sorted(per_day.items())]

    comp = {k: round(float(np.mean([getattr(i.assessment, f"{k}_score") for i in defective])), 1) if defective else None
            for k in ("size", "location", "type", "confidence", "severity")}

    return {
        "assessed": len(imgs),
        "defective": len(defective),
        "yield": round(outcomes["pass"] / len(imgs), 4),
        "outcomes": dict(outcomes),
        "decisions": {d: decisions.get(d, 0) for d in quality.DECISIONS},
        "severity_levels": {lv: levels.get(lv, 0) for lv in LEVELS},
        "review_pending": sum(1 for a in A if a.review_status == "pending"),
        "mean_scores": comp,
        "pareto": pareto,
        "matrix": {c: dict(v) for c, v in matrix.items()},
        "severity_by_category": [{"category": c, **{lv: v.get(lv, 0) for lv in LEVELS}} for c, v in sorted(sev_by_cat.items())],
        "scatter": [{"area": round(i.assessment.size_score, 1), "severity": i.assessment.severity_score,
                     "confidence": i.assessment.confidence_score, "level": i.assessment.severity_level,
                     "type": i.assessment.defect_type, "image_id": i.id, "batch_id": i.batch_id}
                    for i in defective[-400:]],
        "trend": trend,
    }


# ---------------- Statistical process control ----------------

def mann_kendall(values: list[float]) -> tuple[float, float]:
    """Mann–Kendall trend test → (Kendall's tau, one-sided z for an upward trend).

    Non-parametric and robust to the stair-step / tied values typical of small-batch
    defect rates, where the strict 'N points rising' rule misses gradual drift.
    """
    n = len(values)
    if n < 3:
        return 0.0, 0.0
    s = 0
    for i in range(n - 1):
        for j in range(i + 1, n):
            s += (values[j] > values[i]) - (values[j] < values[i])
    # variance with tie correction
    ties = Counter(values).values()
    var = (n * (n - 1) * (2 * n + 5) - sum(t * (t - 1) * (2 * t + 5) for t in ties)) / 18
    z = 0.0 if var <= 0 else (s - 1) / math.sqrt(var) if s > 0 else (s + 1) / math.sqrt(var) if s < 0 else 0.0
    return s / (n * (n - 1) / 2), z


MK_WINDOW = 10
MK_Z = 2.33  # one-sided p < 0.01

def _p_chart(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Classic p-chart of the nonconforming fraction (parts flagged defective) per batch.

    rows: [{batch_id, name, created_at, n, defective, critical, fails, mean_severity}] in time order.
    """
    n_tot = sum(r["n"] for r in rows)
    p_bar = sum(r["defective"] for r in rows) / n_tot if n_tot else 0.0
    points, alerts = [], []
    for r in rows:
        sigma = math.sqrt(p_bar * (1 - p_bar) / r["n"]) if r["n"] else 0.0
        p = r["defective"] / r["n"] if r["n"] else 0.0
        points.append({**r, "p": round(p, 4), "center": round(p_bar, 4),
                       "ucl": round(min(1.0, p_bar + 3 * sigma), 4), "lcl": round(max(0.0, p_bar - 3 * sigma), 4),
                       "uwl": round(min(1.0, p_bar + 2 * sigma), 4), "signals": []})

    def flag(i, rule, level, msg):
        points[i]["signals"].append(rule)
        alerts.append({"batch_id": points[i]["batch_id"], "batch": points[i]["name"], "rule": rule, "level": level,
                       "message": msg, "at": points[i]["created_at"]})

    for i, pt in enumerate(points):
        if pt["p"] > pt["ucl"] and pt["n"] >= 3:
            flag(i, "beyond_3sigma", "critical", f"Defect rate {pt['p']:.0%} is above the upper control limit ({pt['ucl']:.0%}): special-cause variation")
        # 2 of 3 consecutive beyond 2σ on the same side
        if i >= 2 and sum(points[j]["p"] > points[j]["uwl"] for j in range(i - 2, i + 1)) >= 2 and pt["p"] > pt["uwl"]:
            flag(i, "2_of_3_beyond_2sigma", "warning", "2 of the last 3 batches are above the 2σ warning limit")
        # Run of 7 above the centre line
        if i >= 6 and all(points[j]["p"] > points[j]["center"] for j in range(i - 6, i + 1)):
            flag(i, "run_7_above_center", "warning", "7 consecutive batches above the average defect rate: the process mean has shifted")
        # Trend: 6 points in a row steadily increasing (5 consecutive rises)
        if i >= 5 and all(points[j]["p"] > points[j - 1]["p"] for j in range(i - 4, i + 1)):
            flag(i, "trend_6_increasing", "warning", "6 batches in a row with a rising defect rate: drifting process")
        # Gradual drift: significant monotonic upward trend over the last MK_WINDOW batches.
        # Raised once, at the first batch where the trend becomes significant.
        if i >= 7:
            window = [points[j]["p"] for j in range(max(0, i - MK_WINDOW + 1), i + 1)]
            tau, z = mann_kendall(window)
            prev = mann_kendall([points[j]["p"] for j in range(max(0, i - MK_WINDOW), i)])[1] if i >= 8 else 0.0
            pt["trend_z"] = round(z, 2)
            if z >= MK_Z and prev < MK_Z:
                flag(i, "mann_kendall_drift", "warning",
                     f"Significant upward trend in defect rate over the last {len(window)} batches (Mann–Kendall τ={tau:.2f}, p<0.01): gradual process drift, e.g. tool wear")
        # Severity: a batch where critical defects dominate (not just one bad part)
        if pt["critical"] >= 3 and pt["critical"] / pt["n"] >= 0.3:
            flag(i, "critical_cluster", "warning", f"{pt['critical']} of {pt['n']} parts critical in one batch: check the equipment immediately")
    return points, alerts


def spc(db: Session, category: str | None = None, last: int = 30) -> dict:
    """p-chart of the per-batch failure rate (subgroup = inspection batch), per product category."""
    q = (select(Batch).options(selectinload(Batch.images).selectinload(InspectionImage.assessment))
         .order_by(Batch.created_at))
    if category:
        q = q.where(Batch.product_category == category)
    by_cat = defaultdict(list)
    for b in db.scalars(q).all():
        A = [i.assessment for i in b.images if i.assessment is not None]
        if not A:
            continue
        sev = [a.severity_score for a in A if a.severity_level != "none"]
        by_cat[b.product_category].append({
            "batch_id": b.id, "name": b.name, "created_at": b.created_at.isoformat(), "n": len(A),
            "defective": sum(a.severity_level != "none" for a in A),
            "critical": sum(a.severity_level == "critical" for a in A),
            "fails": sum(quality.outcome(a) == "fail" for a in A),
            "mean_severity": round(float(np.mean(sev)), 1) if sev else None,
        })
    charts, alerts = {}, []
    for cat, rows in by_cat.items():
        rows = rows[-last:]
        points, al = _p_chart(rows)
        charts[cat] = {"points": points, "center": points[-1]["center"] if points else 0, "batches": len(points)}
        alerts += [{**a, "category": cat} for a in al]
    alerts.sort(key=lambda a: a["at"], reverse=True)
    status = {cat: ("out_of_control" if any(a["level"] == "critical" and a["category"] == cat for a in alerts)
                    else "warning" if any(a["category"] == cat for a in alerts) else "in_control") for cat in charts}
    return {"charts": charts, "alerts": alerts, "status": status}


# ---------------- Production quality report ----------------

def production_report(db: Session, days: int = 30, category: str | None = None) -> dict:
    imgs = _assessed(db, category, days)
    rows = defaultdict(lambda: {"batches": set(), "inspected": 0, "passed": 0, "failed": 0, "pending": 0,
                                "critical": 0, "high": 0, "types": Counter(), "sev": []})
    for i in imgs:
        r = rows[i.product_category]
        a = i.assessment
        r["batches"].add(i.batch_id)
        r["inspected"] += 1
        o = quality.outcome(a)
        r["passed" if o == "pass" else "failed" if o == "fail" else "pending"] += 1
        r["critical"] += a.severity_level == "critical"
        r["high"] += a.severity_level == "high"
        if a.severity_level != "none":
            r["types"][a.defect_type or "unclassified"] += 1
            r["sev"].append(a.severity_score)
    table = []
    for cat, r in sorted(rows.items()):
        top = r["types"].most_common(1)
        table.append({"category": cat, "batches": len(r["batches"]), "inspected": r["inspected"],
                      "yield": round(r["passed"] / r["inspected"], 4), "fail_rate": round(r["failed"] / r["inspected"], 4),
                      "failed": r["failed"], "pending_review": r["pending"], "critical": r["critical"], "high": r["high"],
                      "top_defect": top[0][0] if top else None, "top_defect_count": top[0][1] if top else 0,
                      "mean_severity": round(float(np.mean(r["sev"])), 1) if r["sev"] else None})
    n = len(imgs)
    passed = sum(t["yield"] * t["inspected"] for t in table)
    spc_data = spc(db, category)
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "period_days": days, "category": category,
        "summary": {"inspected": n, "batches": sum(t["batches"] for t in table),
                    "yield": round(passed / n, 4) if n else None,
                    "failed": sum(t["failed"] for t in table), "critical": sum(t["critical"] for t in table),
                    "pending_review": sum(t["pending_review"] for t in table)},
        "categories": table,
        "insights": insights(table, spc_data),
        "alerts": spc_data["alerts"][:20],
    }


def insights(table: list[dict], spc_data: dict) -> list[dict]:
    out = []
    if not table:
        return [{"level": "info", "text": "No assessed inspections in this period."}]
    worst = max(table, key=lambda t: t["fail_rate"])
    best = min(table, key=lambda t: t["fail_rate"])
    if worst["fail_rate"] > 0:
        out.append({"level": "warning" if worst["fail_rate"] > 0.2 else "info",
                    "text": f"{worst['category']} has the highest failure rate ({worst['fail_rate']:.0%}). Its most frequent defect is {worst['top_defect'] or 'n/a'}."})
    if best is not worst:
        out.append({"level": "ok", "text": f"{best['category']} is the most stable line (yield {best['yield']:.0%})."})
    crit = [t for t in table if t["critical"]]
    if crit:
        out.append({"level": "critical", "text": f"{sum(t['critical'] for t in crit)} critical defects across {len(crit)} product(s). Every critical part was rejected and the inspection workflow was triggered."})
    pend = sum(t["pending_review"] for t in table)
    if pend:
        out.append({"level": "warning", "text": f"{pend} part(s) are waiting for manual review (confidence below 70). Clear the review queue to release held lots."})
    ooc = [c for c, s in spc_data["status"].items() if s == "out_of_control"]
    if ooc:
        out.append({"level": "critical", "text": f"Process out of statistical control for: {', '.join(ooc)}. Investigate for special causes."})
    elif spc_data["status"]:
        out.append({"level": "ok", "text": "No product line is beyond its 3σ control limits."})
    return out
