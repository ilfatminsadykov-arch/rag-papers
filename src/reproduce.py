"""Воспроизведение результатов работы одной командой и сверка с числами из отчёта.

  py src\\reproduce.py            # всё заново: векторы, подбор гибрида, дообучение, ONNX, тест (~2 часа на CPU)
  py src\\reproduce.py --eval     # без обучения: проверить готовую модель на test (~10–15 мин)

Полный прогон идёт в отдельной папке repro/, поэтому готовые модели и результаты не затираются.
Данные не скачиваются заново: корпус, разбиение и вопросы лежат в data/ и не меняются.
Результат: таблица на экране и файл reports/reproduce_check.csv (для --eval – reproduce_eval_check.csv).
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "repro"
DATA = ["chunks.csv", "splits.csv", "questions_train_short.json", "questions_val_short.json", "questions_test_short.json"]
STEPS = ["1_build_index.py", "2_tune_hybrid.py", "3_make_triplets.py", "4_train_reranker.py", "5_export_onnx.py",
         "6_evaluate.py"]
BASE, FT, INT8 = "Hybrid + реранкер исходный", "Hybrid + реранкер дообуч. (PyTorch)", "Hybrid + реранкер дообуч. (ONNX INT8)"
# Числа из отчёта: метод -> (nDCG@10, Recall@10) на test
REF_TEST = {"BM25": (0.602, 0.763), "Dense": (0.779, 0.917), "Hybrid": (0.765, 0.940), BASE: (0.833, 0.940),
            FT: (0.850, 0.940), INT8: (0.847, 0.940)}
REF_VAL = {0: 0.872, 1: 0.903, 2: 0.909}      # nDCG@10 на val по эпохам
# Зерно (seed = 42) задано везде, но сложение на нескольких потоках CPU даёт разницу в последних знаках,
# поэтому кроме точного совпадения есть допуск. Он меньше прироста от дообучения (0,017).
TOLERANCE = 0.010


def row(what, metric, ref, now):
    diff = abs(now - ref)
    status = "совпало" if round(now, 3) == ref else "в допуске" if diff <= TOLERANCE else "НЕ СОВПАЛО"
    return {"что": what, "метрика": metric, "в отчёте": ref, "сейчас": round(now, 3), "итог": status}


def compare(reports, name, with_training):
    rows = []
    if with_training:
        log = pd.read_csv(reports / "reranker_train_log.csv").set_index("epoch")["val_ndcg@10"]
        rows += [row(f"val, эпоха {e}", "nDCG@10", ref, float(log[e])) for e, ref in REF_VAL.items()]
    test = pd.read_csv(reports / f"{name}_summary.csv").set_index("method")
    for method, (nd, rec) in REF_TEST.items():
        rows.append(row(f"test, {method}", "nDCG@10", nd, float(test.loc[method, "ndcg@10"])))
        rows.append(row(f"test, {method}", "Recall@10", rec, float(test.loc[method, "recall@10"])))
    return pd.DataFrame(rows)


def run(script, cwd, *args):
    print(f"\n=== {script} ===", flush=True)
    t0 = time.time()
    code = subprocess.run([sys.executable, str(cwd / "src" / script), *args], cwd=cwd,
                          env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}).returncode
    if code:
        raise SystemExit(f"{script} завершился с ошибкой (код {code}). Готовые модели не изменены.")
    print(f"--- {script}: {(time.time() - t0) / 60:.0f} мин", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--eval", action="store_true", help="не обучать, проверить готовую модель")
    args = p.parse_args()
    if args.eval:
        run("6_evaluate.py", ROOT, "--name", "reproduce")
        table = compare(ROOT / "reports", "reproduce", with_training=False)
    else:
        if WORK.exists():
            raise SystemExit(f"Папка {WORK} уже есть от прошлого запуска. Удалите её или переименуйте и повторите.")
        (WORK / "data").mkdir(parents=True)
        shutil.copytree(ROOT / "src", WORK / "src", ignore=shutil.ignore_patterns("__pycache__"))
        for f in DATA:
            shutil.copy2(ROOT / "data" / f, WORK / "data" / f)
        for step in STEPS:
            run(step, WORK)
        table = compare(WORK / "reports", "final", with_training=True)
    (ROOT / "reports").mkdir(exist_ok=True)
    out = ROOT / "reports" / ("reproduce_eval_check.csv" if args.eval else "reproduce_check.csv")
    table.to_csv(out, index=False, encoding="utf-8-sig")
    print("\n" + table.to_string(index=False))
    bad = int((table["итог"] == "НЕ СОВПАЛО").sum())
    print(f"\nПроверено чисел: {len(table)}, совпало: {int((table['итог'] == 'совпало').sum())}, "
          f"в допуске {TOLERANCE}: {int((table['итог'] == 'в допуске').sum())}, не совпало: {bad}\nФайл: {out}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
