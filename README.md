# Анализ факторов ценообразования на рынке аренды жилья (Москва)

Курсовой проект по дисциплине «Технологии и инструментарий машинного обучения».
Задача: регрессия арендной ставки (руб./м² в месяц) по объявлениям ЦИАН с последующим
разбором вклада факторов (SHAP) по районам и округам.

## Данные

* `data/raw/moscow_rent_all.csv` — исходная выгрузка «Moscow Rent Cian With Images» (Kaggle, CC0),
  24 055 объявлений; файл не изменяется и хранится под DVC.
* `data/initial/initial.csv` — исходная (обучающая) часть, первые 60 % объявлений по времени публикации.
* `data/incoming/batch_01.csv … batch_04.csv` — порции «новых» данных в хронологическом порядке.
* `data/manifest.csv` — описание частей: число строк, интервал дат, контрольная сумма SHA-256, источник.
* `data/reference/district_okrug.csv` — справочник «район / поселение → административный округ».

## Воспроизведение

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
dvc pull          # получить данные нужной версии
dvc repro         # split -> eda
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
```
