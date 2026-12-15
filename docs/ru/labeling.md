# Правила разметки (Label Studio)

[English](../en/labeling.md) | **Русский**

Детекторы обучены на **ограничивающих рамках с двумя ключевыми точками**: центр
головы (**H**) и центр брюшка (**A**).

![Аннотация объекта](../../assets/images/data.png)

## 1. Установка и запуск Label Studio

Установка — по официальной инструкции: <https://labelstud.io/guide/install.html>.
Типичная локальная установка:

```bash
pip install label-studio
label-studio
```

Затем откройте адрес, который появится в терминале (обычно <http://localhost:8080>).

## 2. Создание проекта

1. **Create Project**, заполните название и описание.
2. **Import** — загрузите изображения (поддерживаются `.jpg`, `.png`, `.bmp`, `.webp`).
3. **Labeling Setup** → *Computer Vision* → *Keypoint Labeling*, переключите
   редактор с *Visual* на *Code* и вставьте шаблон:

```xml
<View>
    <Image name="img-1" value="$img" zoom="true"/>
    <RectangleLabels name="label" toName="img-1">
        <Label value="Ant" background="#cc0000"/>
    </RectangleLabels>
    <KeyPointLabels name="kp-1" toName="img-1">
        <Label value="Head" background="#fce94f"/>
        <Label value="Abdomen" background="#3465a4"/>
    </KeyPointLabels>
</View>
```

4. **Save**.

Метки должны называться ровно `Ant`, `Head` и `Abdomen`: парсер
(`tools/parser.py`) ищет именно эти имена.

![Label Studio](../../assets/images/ls.png)

## 3. Как размечать

* Сначала ставьте **точки головы и брюшка**, и только потом выделяйте рамку.
* Горячие клавиши: `1` — рамка, `2` — точка головы, `3` — точка брюшка.
* `Ctrl` + колесо мыши — масштаб, `H` — панорамирование, `V` — выбрать объект,
  `Esc` — завершить редактирование.
* После каждого изображения нажимайте **Submit/Update**, иначе разметка не
  сохранится.

## 4. Требования к разметке

1. Размечайте только тех муравьёв, которые **целиком видны** в кадре.
2. Точка головы — центр головной капсулы, точка брюшка — центр брюшка (не кончик
   усиков и не лапки).
3. Рамка должна охватывать всё тело, по возможности включая усики и лапки.
4. Рамка **не должна пересекать ключевые точки другого муравья**.
5. Если муравьи сильно перекрываются и точки нельзя поставить однозначно —
   пропустите изображение.
6. В одном датасете должны быть одна камера и один субстрат.

## 5. Экспорт

Label Studio экспортирует один JSON-файл на все изображения
(*Export → JSON*). `tools/parser.py` переводит его в формат детекторов:

```bash
python tools/parser.py \
    --json_path /home/user/dataset/annotations.json \
    --images_path /home/user/dataset/images \
    --root_path /home/user/dataset/parsed \
    --train_fraction 0.8
```

Скрипт создаёт папки `bboxes/` и `keypoints/` с одним `.txt` на изображение и
разбиение на train/val.

Публичные датасеты, на которых обучены выпущенные модели:

* полигон: <https://www.kaggle.com/datasets/elizamoscovskaya/ant-2-keypoints-dataset>
* натуральный субстрат: <https://www.kaggle.com/datasets/elizamoscovskaya/ant-2-keypoints-dataset-on-natural-substrate>
