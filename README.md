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
dvc repro         # split -> eda; хеши частей совпадут с data/manifest.csv
pytest -q
```

## Структура

```
data/{raw,initial,incoming,processed,reference}
src/data      — загрузка, справочники, разбиение на порции
src/eda       — разведочный анализ
src/features  — формирование признаков (ПР № 3)
reports/      — графики и сводки
docs/diagrams — диаграммы C4 и UML (draw.io)
docs/reports  — отчеты по практическим работам (DOCX и PDF)
```
