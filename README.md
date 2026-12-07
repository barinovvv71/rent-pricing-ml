# Анализ факторов ценообразования на рынке аренды жилья (Москва)

Курсовой проект по дисциплине «Технологии и инструментарий машинного обучения».
Задача: регрессия арендной ставки (руб./м² в месяц) по объявлениям ЦИАН с последующим
разбором вклада факторов (SHAP) по районам и округам.

Автор: Баринов Герман Аркадьевич, группа ИНБО-22-24, РТУ МИРЭА.

## Отчеты по практическим работам

| Работа | Содержание | Файлы |
|---|---|---|
| № 1 | Жизненный цикл модели, архитектурный подход, выбор MLOps-инструментов | [PDF](docs/reports/ПР1_архитектура_и_MLOps.pdf), [DOCX](docs/reports/ПР1_архитектура_и_MLOps.docx) |
| № 2 | Данные и порции, разведочный анализ, требования, архитектура (C4, UML), пайплайн и план признаков | [PDF](docs/reports/ПР2_данные_EDA_архитектура.pdf), [DOCX](docs/reports/ПР2_данные_EDA_архитектура.docx) |
| № 3 | Пайплайн признаков, обучение и сравнение моделей, выбор итоговой модели | [PDF](docs/reports/ПР3_обучение_и_сравнение_моделей.pdf), [DOCX](docs/reports/ПР3_обучение_и_сравнение_моделей.docx) |

| № 4 | Проверка итоговой модели, интерпретация прогноза и качество новых порций | [PDF](docs/reports/ПР4_оценка_и_интерпретация_модели.pdf), [DOCX](docs/reports/ПР4_оценка_и_интерпретация_модели.docx) |

Диаграммы C4 и UML построены в draw.io; исходники `.drawio` и PNG лежат в `docs/diagrams`.

## Данные

* `data/raw/moscow_rent_all.csv` — исходная выгрузка «Moscow Rent Cian With Images» (Kaggle, CC0),
  24 055 объявлений; файл не изменяется и хранится под DVC.
* `data/initial/initial.csv` — исходная (обучающая) часть, первые 60 % объявлений по времени публикации.
* `data/incoming/batch_01.csv … batch_04.csv` — порции «новых» данных в хронологическом порядке.
* `data/manifest.csv` — описание частей: число строк, интервал дат, контрольная сумма SHA-256, источник.
* `data/reference/district_okrug.csv` — справочник «район / поселение → административный округ».

## Воспроизведение

Сами CSV-файлы в GitHub не загружаются: исходная выгрузка весит около 107 МБ, что больше лимита
GitHub на один файл. В репозитории хранятся DVC-описание исходного файла (`data/raw/moscow_rent_all.csv.dvc`
с контрольной суммой md5) и манифест частей `data/manifest.csv` с SHA-256. Удаленное хранилище DVC
у автора локальное, поэтому исходный файл скачивается с Kaggle, а разбиение воспроизводится скриптом.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# исходный файл (только CSV, изображения не нужны)
kaggle datasets download beldmian/moscow-rent-cian-with-images -f moscow_rent_all.csv -p data/raw
unzip -o data/raw/moscow_rent_all.csv.zip -d data/raw 2>/dev/null; rm -f data/raw/moscow_rent_all.csv.zip
dvc repro         # split → eda → prepare → experiments + train → validate
python -m pytest -q
```

## Подготовка данных и модели (ПР № 3)

```bash
python -m src.features.build --fit                       # исходная часть: разбиение 80/20, параметры очистки
python -m src.features.build data/incoming/batch_01.csv  # любая порция -> data/processed/batch_01.parquet
python -m src.models.experiments                         # сравнение моделей -> reports/experiments.csv
python -m src.models.train                               # итоговая модель -> models/model_v1.joblib + .json
mlflow ui --backend-store-uri sqlite:///mlflow.db        # журнал экспериментов в браузере
```

* `src/features/build.py` — загрузка, проверки Q-01…Q-08, очистка, новые признаки (таблицы 9 и 10 ПР № 2).
* `src/models/pipeline.py` — Pipeline: признаки → ColumnTransformer → модель, обучение на логарифме ставки.
* `reports/experiments.csv` — журнал экспериментов; `reports/experiments_summary.json` — итоги и выбор модели.
* `models/model_v1.json` — описание итоговой модели (данные, гиперпараметры, метрики, версии библиотек).

## Структура

```
data/{raw,initial,incoming,processed,reference}
src/data      — загрузка, справочники, разбиение на порции
src/eda       — разведочный анализ
src/features  — подготовка данных и признаков
src/models    — пайплайн модели, эксперименты, обучение итоговой модели
reports/      — графики и сводки
docs/diagrams — диаграммы C4 и UML (draw.io)
docs/reports  — отчеты по практическим работам (DOCX и PDF)
```

## Проверка модели и новых порций (ПР № 4)

Протокол приёмки зафиксирован в [docs/pr4_protocol.md](docs/pr4_protocol.md).
Этап использует сохранённую модель v1, параметры очистки и разбиение из ПР № 3.

```bash
dvc repro validate
```

Если данные, модель и подготовленные таблицы уже на месте, расчёт можно запустить отдельно:

```bash
python -m src.validation.evaluate
python -m src.validation.figures
```

- `src/validation/quality.py` — проверка схемы, строк и повторов из предыдущих выгрузок.
- `reports/validation/summary.json` — метрики, бутстреп, срезы, интерпретация, тесты устойчивости и проверка порций.
- `reports/validation/district_factors.csv` — пять самых весомых факторов для каждого района с 20 и более объявлениями в порции (средний модуль вклада в логарифм ставки).
- `reports/validation/market_indicators.csv` — медианная ставка за 30 суток, её изменение к прошлому расчёту и доля предложений более чем на 10 % выше оценки по районам, округам и порциям.
- `reports/validation/repair_premium.csv` — разница средних вкладов дизайнерского и косметического ремонта по районам с не менее чем десятью предложениями каждого вида в порции.
- [Отчёт ПР № 4](docs/reports/ПР4_оценка_и_интерпретация_модели.docx) · тег `pr4`.
