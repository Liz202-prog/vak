Набор файлов для статьи по модели IQI

1) synthetic_project_monitoring_dataset.csv
   Синтетический датасет проектного мониторинга с внедренными синтаксическими,
   семантическими и логическими дефектами. Есть ground truth:
   - ground_truth_defect
   - defect_types

2) gatekeeper_iqi.py
   Полная реализация модели:
   - K_syn
   - K_sem (Левенштейн + TF-IDF + cosine similarity)
   - K_log (rule-based + robust Z-score / MAD)
   - IQI
   - AHP-веса
   - решения accept / warning / return / block
   - baseline vs IQI metrics

3) gatekeeper_report.csv
   Подробный отчет по каждой записи после запуска pipeline.

4) gatekeeper_metrics.csv
   Метрики Precision / Recall / F1 / Accuracy для baseline и IQI-модели.

Запуск:
python gatekeeper_iqi.py --input synthetic_project_monitoring_dataset.csv --report gatekeeper_report.csv --metrics gatekeeper_metrics.csv

Зависимости:
pandas
numpy
scikit-learn
