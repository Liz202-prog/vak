
import argparse
import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


# -----------------------------
# 1. Предметная область / словари
# -----------------------------
GLOSSARY = [
    "бетонирование",
    "монтаж металлоконструкций",
    "прокладка кабеля",
    "сварочные работы",
    "гидроизоляция",
    "земляные работы",
    "армирование",
    "монтаж трубопровода",
]

TASK_SYNONYMS = {
    "укладка бетона": "бетонирование",
    "бетонные работы": "бетонирование",
    "заливка бетона": "бетонирование",
    "монтаж мк": "монтаж металлоконструкций",
    "установка металлоконструкций": "монтаж металлоконструкций",
    "кабельные работы": "прокладка кабеля",
    "монтаж кабельных линий": "прокладка кабеля",
    "сварка": "сварочные работы",
    "сварочные операции": "сварочные работы",
    "изоляционные работы": "гидроизоляция",
    "нанесение гидроизоляции": "гидроизоляция",
    "разработка грунта": "земляные работы",
    "земляные операции": "земляные работы",
    "армировочные работы": "армирование",
    "установка арматуры": "армирование",
    "трубомонтаж": "монтаж трубопровода",
    "монтаж труб": "монтаж трубопровода",
}

ALLOWED_STATUSES = ["не начато", "в работе", "завершено"]
SECTION_CODES = {"АС", "ТХ", "ГП", "КЖ", "ОВ", "ВК"}

# Весы из статьи (AHP)
W_SYN = 0.106
W_SEM = 0.260
W_LOG = 0.633

# Пороговые значения
TAU_ACCEPT = 0.85
TAU_REVIEW = 0.70

# Внутренние веса частных критериев
ALPHA_SEM = 0.45  # баланс Левенштейн / TF-IDF
BETA_LOG = 0.60   # баланс rule-based / anomaly-based


# -----------------------------
# 2. Вспомогательные функции
# -----------------------------
def levenshtein_distance(a: str, b: str) -> int:
    """Классическое расстояние Левенштейна без внешних зависимостей."""
    a = str(a)
    b = str(b)
    if a == b:
        return 0
    if len(a) == 0:
        return len(b)
    if len(b) == 0:
        return len(a)

    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            insert_cost = cur[j - 1] + 1
            delete_cost = prev[j] + 1
            subst_cost = prev[j - 1] + (0 if ca == cb else 1)
            cur.append(min(insert_cost, delete_cost, subst_cost))
        prev = cur
    return prev[-1]


def normalized_lev_similarity(a: str, b: str) -> float:
    a = "" if pd.isna(a) else str(a).strip().lower()
    b = "" if pd.isna(b) else str(b).strip().lower()
    max_len = max(len(a), len(b), 1)
    return max(0.0, 1.0 - levenshtein_distance(a, b) / max_len)


def safe_parse_date(value) -> pd.Timestamp:
    if pd.isna(value):
        return pd.NaT
    # Пробуем несколько форматов
    for fmt in ("%Y-%m-%d", "%d.%m.%Y", "%Y/%m/%d"):
        try:
            return pd.to_datetime(str(value), format=fmt, errors="raise")
        except Exception:
            continue
    return pd.to_datetime(value, errors="coerce")


def robust_z(value: float, median: float, mad: float) -> float:
    if pd.isna(value) or pd.isna(median):
        return np.inf
    if mad == 0 or pd.isna(mad):
        return 0.0 if value == median else np.inf
    return abs(value - median) / (1.4826 * mad)


def anomaly_score(z: float, z_min: float = 2.5, z_max: float = 4.5) -> float:
    if np.isinf(z) or np.isnan(z):
        return 0.0
    if z <= z_min:
        return 1.0
    if z >= z_max:
        return 0.0
    return (z_max - z) / (z_max - z_min)


def cosine_similarity_from_tfidf(text_a: str, text_b: str) -> float:
    texts = [str(text_a).lower(), str(text_b).lower()]
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
    matrix = vectorizer.fit_transform(texts)
    a_vec = matrix[0]
    b_vec = matrix[1]
    denom = np.linalg.norm(a_vec.toarray()) * np.linalg.norm(b_vec.toarray())
    if denom == 0:
        return 0.0
    return float(a_vec.dot(b_vec.T).toarray()[0][0] / denom)


def normalize_task_name(task_name: str) -> str:
    if pd.isna(task_name):
        return ""
    task = str(task_name).strip().lower()
    if task in TASK_SYNONYMS:
        return TASK_SYNONYMS[task]
    return task


def best_glossary_match(task_name: str) -> Tuple[str, float, float]:
    task = normalize_task_name(task_name)
    best_term = ""
    best_lev = -1.0
    best_tfidf = -1.0
    best_score = -1.0
    for term in GLOSSARY:
        lev = normalized_lev_similarity(task, term)
        tfidf = cosine_similarity_from_tfidf(task, term)
        score = ALPHA_SEM * lev + (1 - ALPHA_SEM) * tfidf
        if score > best_score:
            best_term = term
            best_lev = lev
            best_tfidf = tfidf
            best_score = score
    return best_term, best_lev, best_tfidf


# -----------------------------
# 3. AHP (для воспроизводимости статьи)
# -----------------------------
def compute_ahp_weights() -> Dict[str, float]:
    A = np.array([
        [1, 1/3, 1/5],
        [3, 1, 1/3],
        [5, 3, 1]
    ], dtype=float)

    col_sums = A.sum(axis=0)
    A_norm = A / col_sums
    weights = A_norm.mean(axis=1)

    # Проверка согласованности
    Aw = A @ weights
    lambda_max = float(np.mean(Aw / weights))
    n = A.shape[0]
    ci = (lambda_max - n) / (n - 1)
    ri = 0.58
    cr = ci / ri

    return {
        "w_syn": float(weights[0]),
        "w_sem": float(weights[1]),
        "w_log": float(weights[2]),
        "lambda_max": lambda_max,
        "CI": float(ci),
        "CR": float(cr),
    }


# -----------------------------
# 4. Критерии качества
# -----------------------------
def compute_k_syn(row: pd.Series) -> Tuple[float, Dict[str, float], List[str]]:
    checks = {}
    issues = []

    checks["project_code_required"] = 0.0 if str(row.get("project_code", "")).strip() == "" else 1.0
    if checks["project_code_required"] == 0:
        issues.append("Пустой код проекта")

    checks["contractor_required"] = 0.0 if str(row.get("contractor_id", "")).strip() == "" else 1.0
    if checks["contractor_required"] == 0:
        issues.append("Пустой код подрядчика")

    checks["section_valid"] = 1.0 if str(row.get("section_code", "")).strip() in SECTION_CODES else 0.0
    if checks["section_valid"] == 0:
        issues.append("Недопустимый код раздела")

    start = safe_parse_date(row.get("start_date"))
    end = safe_parse_date(row.get("end_date"))
    checks["start_date_format"] = 1.0 if pd.notna(start) else 0.0
    checks["end_date_format"] = 1.0 if pd.notna(end) else 0.0
    if checks["start_date_format"] == 0:
        issues.append("Некорректный формат даты начала")
    if checks["end_date_format"] == 0:
        issues.append("Некорректный формат даты окончания")

    try:
        progress = float(row.get("progress_pct"))
        checks["progress_type"] = 1.0
        checks["progress_range"] = 1.0 if 0 <= progress <= 100 else 0.0
        if checks["progress_range"] == 0:
            issues.append("Процент выполнения вне диапазона [0,100]")
    except Exception:
        checks["progress_type"] = 0.0
        checks["progress_range"] = 0.0
        issues.append("Некорректный тип поля progress_pct")

    checks["status_enum"] = 1.0 if str(row.get("status", "")).strip() in ALLOWED_STATUSES else 0.0
    if checks["status_enum"] == 0:
        issues.append("Недопустимое значение статуса")

    try:
        vol = float(row.get("volume"))
        checks["volume_positive"] = 1.0 if vol >= 0 else 0.0
        if checks["volume_positive"] == 0:
            issues.append("Отрицательный объем")
    except Exception:
        checks["volume_positive"] = 0.0
        issues.append("Некорректное значение объема")

    try:
        labor = float(row.get("labor_hours"))
        checks["labor_positive"] = 1.0 if labor >= 0 else 0.0
        if checks["labor_positive"] == 0:
            issues.append("Отрицательные трудозатраты")
    except Exception:
        checks["labor_positive"] = 0.0
        issues.append("Некорректное значение трудозатрат")

    weights = {
        "project_code_required": 0.10,
        "contractor_required": 0.08,
        "section_valid": 0.06,
        "start_date_format": 0.15,
        "end_date_format": 0.15,
        "progress_type": 0.12,
        "progress_range": 0.12,
        "status_enum": 0.10,
        "volume_positive": 0.06,
        "labor_positive": 0.06,
    }

    k_syn = sum(weights[k] * checks[k] for k in weights)
    return float(k_syn), checks, issues


def compute_k_sem(row: pd.Series) -> Tuple[float, Dict[str, float], List[str]]:
    task_name = row.get("task_name", "")
    best_term, lev, tfidf = best_glossary_match(task_name)
    s_task = ALPHA_SEM * lev + (1 - ALPHA_SEM) * tfidf

    # Статус: семантически и категориально. Если не совпадает с перечислением, штраф.
    status = str(row.get("status", "")).strip().lower()
    status_score = 1.0 if status in ALLOWED_STATUSES else 0.0

    # Комментарий должен быть не пустым и желательно содержать хотя бы фрагмент канонического термина
    comment = str(row.get("comment", "")).strip().lower()
    comment_score = 1.0 if comment else 0.0
    if comment and best_term:
        overlap = 1.0 if any(token in comment for token in best_term.split()) else 0.7
        comment_score *= overlap

    weights = {"task_name": 0.70, "status": 0.15, "comment": 0.15}
    k_sem = weights["task_name"] * s_task + weights["status"] * status_score + weights["comment"] * comment_score

    issues = []
    if s_task < 0.75:
        issues.append(f"Термин '{task_name}' плохо согласован с глоссарием; ближайший эталон: '{best_term}'")
    if status_score == 0.0:
        issues.append("Статус семантически не согласован со справочником")
    if comment_score < 0.5:
        issues.append("Комментарий неинформативен или не согласован с задачей")

    components = {
        "best_glossary_term": best_term,
        "K_lev": round(lev, 4),
        "K_tfidf": round(tfidf, 4),
        "task_sem_score": round(s_task, 4),
        "status_sem_score": round(status_score, 4),
        "comment_sem_score": round(comment_score, 4),
    }
    return float(k_sem), components, issues


def compute_k_log(row: pd.Series, stats_by_task: pd.DataFrame) -> Tuple[float, Dict[str, float], List[str], bool]:
    issues = []
    critical = False

    start = safe_parse_date(row.get("start_date"))
    end = safe_parse_date(row.get("end_date"))
    progress = pd.to_numeric(pd.Series([row.get("progress_pct")]), errors="coerce").iloc[0]
    status = str(row.get("status", "")).strip().lower()

    # Rule-based part
    rules = {}

    rules["date_order"] = 1.0
    if pd.notna(start) and pd.notna(end):
        if end < start:
            rules["date_order"] = 0.0
            issues.append("Дата окончания раньше даты начала")
            critical = True
    else:
        rules["date_order"] = 0.0
        issues.append("Невозможно проверить порядок дат из-за синтаксической ошибки")
        critical = True

    rules["status_progress_consistency"] = 1.0
    if pd.notna(progress):
        if status == "завершено" and progress < 95:
            rules["status_progress_consistency"] = 0.0
            issues.append("Статус 'завершено' противоречит проценту выполнения")
            critical = True
        elif status == "не начато" and progress > 0:
            rules["status_progress_consistency"] = 0.0
            issues.append("Статус 'не начато' противоречит проценту выполнения")
    else:
        rules["status_progress_consistency"] = 0.0
        issues.append("Невозможно проверить связку статус/прогресс")

    # Простая длительность/прогресс связка
    rules["duration_progress_feasibility"] = 1.0
    if pd.notna(start) and pd.notna(end) and pd.notna(progress):
        duration_days = max((end - start).days, 0)
        if duration_days <= 2 and progress >= 95:
            rules["duration_progress_feasibility"] = 0.4
            issues.append("Слишком короткая длительность для завершенного этапа")

    rule_weights = {
        "date_order": 0.45,
        "status_progress_consistency": 0.40,
        "duration_progress_feasibility": 0.15,
    }
    k_rule = sum(rule_weights[k] * rules[k] for k in rule_weights)

    # Anomaly part
    normalized_task = normalize_task_name(row.get("task_name", ""))
    if normalized_task not in GLOSSARY:
        # Берём ближайший термин, чтобы опечатка не ломала статистику
        normalized_task = best_glossary_match(row.get("task_name", ""))[0]

    task_stats = stats_by_task.loc[normalized_task]
    labor = pd.to_numeric(pd.Series([row.get("labor_hours")]), errors="coerce").iloc[0]
    volume = pd.to_numeric(pd.Series([row.get("volume")]), errors="coerce").iloc[0]

    z_labor = robust_z(labor, task_stats["labor_median"], task_stats["labor_mad"])
    z_volume = robust_z(volume, task_stats["volume_median"], task_stats["volume_mad"])
    a_labor = anomaly_score(z_labor)
    a_volume = anomaly_score(z_volume)
    k_anom = 0.5 * a_labor + 0.5 * a_volume

    if z_labor >= 4.5:
        issues.append("Аномально высокие/низкие трудозатраты")
    if z_volume >= 4.5:
        issues.append("Аномальный объем работ")

    k_log = BETA_LOG * k_rule + (1 - BETA_LOG) * k_anom
    components = {
        "k_rule": round(k_rule, 4),
        "k_anom": round(k_anom, 4),
        "z_labor": round(float(z_labor), 4) if np.isfinite(z_labor) else np.inf,
        "z_volume": round(float(z_volume), 4) if np.isfinite(z_volume) else np.inf,
        "a_labor": round(float(a_labor), 4),
        "a_volume": round(float(a_volume), 4),
        **{f"rule_{k}": round(v, 4) for k, v in rules.items()}
    }
    return float(k_log), components, issues, critical


# -----------------------------
# 5. Основной pipeline
# -----------------------------
def build_task_stats(df: pd.DataFrame) -> pd.DataFrame:
    tmp = df.copy()
    tmp["normalized_task"] = tmp["task_name"].apply(normalize_task_name)
    tmp["normalized_task"] = tmp["normalized_task"].apply(lambda x: x if x in GLOSSARY else best_glossary_match(x)[0])
    tmp["labor_hours_num"] = pd.to_numeric(tmp["labor_hours"], errors="coerce")
    tmp["volume_num"] = pd.to_numeric(tmp["volume"], errors="coerce")

    rows = []
    for task in GLOSSARY:
        subset = tmp.loc[tmp["normalized_task"] == task]
        labor_median = subset["labor_hours_num"].median()
        volume_median = subset["volume_num"].median()
        labor_mad = (subset["labor_hours_num"] - labor_median).abs().median()
        volume_mad = (subset["volume_num"] - volume_median).abs().median()
        rows.append({
            "task": task,
            "labor_median": labor_median,
            "labor_mad": labor_mad,
            "volume_median": volume_median,
            "volume_mad": volume_mad,
        })
    return pd.DataFrame(rows).set_index("task")


def baseline_prediction(row: pd.Series) -> int:
    """Baseline из статьи: только жесткая синтаксическая валидация."""
    try:
        progress = float(row.get("progress_pct"))
        progress_ok = 0 <= progress <= 100
    except Exception:
        progress_ok = False
    status_ok = str(row.get("status", "")).strip() in ALLOWED_STATUSES
    project_ok = str(row.get("project_code", "")).strip() != ""
    start_ok = pd.notna(safe_parse_date(row.get("start_date")))
    end_ok = pd.notna(safe_parse_date(row.get("end_date")))
    return int(not all([progress_ok, status_ok, project_ok, start_ok, end_ok]))


def decision_from_iqi(iqi: float, critical_block: bool) -> str:
    if critical_block:
        return "block"
    if iqi >= TAU_ACCEPT:
        return "accept"
    if iqi >= TAU_REVIEW:
        return "warning"
    return "return"


def metrics(y_true: pd.Series, y_pred: pd.Series) -> Dict[str, float]:
    y_true = pd.Series(y_true).astype(int)
    y_pred = pd.Series(y_pred).astype(int)

    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())

    precision = tp / (tp + fp + 1e-9)
    recall = tp / (tp + fn + 1e-9)
    f1 = 2 * precision * recall / (precision + recall + 1e-9)
    accuracy = (tp + tn) / max(len(y_true), 1)

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1": round(f1, 4),
        "Accuracy": round(accuracy, 4),
    }


def run_gatekeeper(input_csv: str, output_report_csv: str, output_metrics_csv: str) -> None:
    df = pd.read_csv(input_csv)
    ahp = compute_ahp_weights()
    stats_by_task = build_task_stats(df)

    report_rows = []
    for _, row in df.iterrows():
        k_syn, syn_components, syn_issues = compute_k_syn(row)
        k_sem, sem_components, sem_issues = compute_k_sem(row)
        k_log, log_components, log_issues, critical = compute_k_log(row, stats_by_task)

        iqi = W_SYN * k_syn + W_SEM * k_sem + W_LOG * k_log
        decision = decision_from_iqi(iqi, critical)

        issues = syn_issues + sem_issues + log_issues
        predicted_error = int(decision in {"warning", "return", "block"} or len(issues) > 0)

        report_rows.append({
            "record_id": row.get("record_id"),
            "ground_truth_defect": int(row.get("ground_truth_defect", 0)),
            "baseline_pred": baseline_prediction(row),
            "iqi_pred": predicted_error,
            "decision": decision,
            "critical_block": int(critical),
            "K_syn": round(k_syn, 4),
            "K_sem": round(k_sem, 4),
            "K_log": round(k_log, 4),
            "IQI": round(iqi, 4),
            "issues": " | ".join(dict.fromkeys(issues)),
            "matched_glossary_term": sem_components["best_glossary_term"],
            "K_lev": sem_components["K_lev"],
            "K_tfidf": sem_components["K_tfidf"],
            "z_labor": log_components["z_labor"],
            "z_volume": log_components["z_volume"],
            "true_defect_types": row.get("defect_types", ""),
        })

    report_df = pd.DataFrame(report_rows)
    report_df.to_csv(output_report_csv, index=False, encoding="utf-8-sig")

    baseline_m = metrics(report_df["ground_truth_defect"], report_df["baseline_pred"])
    iqi_m = metrics(report_df["ground_truth_defect"], report_df["iqi_pred"])

    metrics_df = pd.DataFrame([
        {"Method": "Baseline (hard rules)", **baseline_m},
        {"Method": "IQI Gatekeeper", **iqi_m},
    ])
    metrics_df.to_csv(output_metrics_csv, index=False, encoding="utf-8-sig")

    print("=== AHP weights ===")
    print(ahp)
    print("\n=== Metrics ===")
    print(metrics_df.to_string(index=False))
    print(f"\nDetailed report saved to: {output_report_csv}")
    print(f"Metrics saved to: {output_metrics_csv}")


def parse_args():
    parser = argparse.ArgumentParser(description="Gatekeeper IQI pipeline for synthetic project monitoring data.")
    parser.add_argument("--input", default="synthetic_project_monitoring_dataset.csv", help="Path to input CSV dataset")
    parser.add_argument("--report", default="gatekeeper_report.csv", help="Path to output detailed report CSV")
    parser.add_argument("--metrics", default="gatekeeper_metrics.csv", help="Path to output metrics CSV")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_gatekeeper(args.input, args.report, args.metrics)
