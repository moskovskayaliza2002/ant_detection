# Labelling rules (Label Studio)

[**English**](labeling.md) | [Русский](../ru/labeling.md)

The detectors are trained on **bounding boxes with two keypoints**: the centre of
the head (**H**) and the centre of the abdomen (**A**).

![Annotation of one ant](../../assets/images/data.png)

## 1. Install and start Label Studio

Follow the official guide: <https://labelstud.io/guide/install.html>. A typical
local installation is:

```bash
pip install label-studio
label-studio
```

Then open the address printed in the terminal (usually <http://localhost:8080>).

## 2. Create a project

1. **Create Project**, fill in the name and the description.
2. **Import** the images (`.jpg`, `.png`, `.bmp`, `.webp` are supported).
3. **Labeling Setup** → *Computer Vision* → *Keypoint Labeling*, switch the editor
   from *Visual* to *Code* and paste this template:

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

The labels must be called exactly `Ant`, `Head` and `Abdomen`: the parser
(`tools/parser.py`) looks for these names.

![Label Studio](../../assets/images/ls.png)

## 3. How to label

* Label **the head and the abdomen first**, and only then the box of the ant.
* Keyboard shortcuts in the editor: `1` — box, `2` — head point, `3` — abdomen point.
* `Ctrl` + mouse wheel — zoom, `H` — pan, `V` — select an object, `Esc` — finish editing.
* Press **Submit/Update** after every image, otherwise the annotation is not saved.

## 4. Rules

1. Label only the ants that are **fully visible** in the frame.
2. The head point is the centre of the head capsule, the abdomen point is the
   centre of the abdomen (not the tip of the antennae or legs).
3. The box must contain the whole body, including antennae and legs where possible.
4. A box **must not cross the keypoints of another ant**.
5. If ants overlap heavily and the keypoints cannot be placed unambiguously,
   skip the image.
6. Keep the same camera and the same substrate inside one dataset.

## 5. Export

Label Studio exports one JSON file for all images (*Export → JSON*).
`tools/parser.py` converts it into the format used by the detectors:

```bash
python tools/parser.py \
    --json_path /home/user/dataset/annotations.json \
    --images_path /home/user/dataset/images \
    --root_path /home/user/dataset/parsed \
    --train_fraction 0.8
```

The script creates `bboxes/` and `keypoints/` folders with one `.txt` file per
image, plus the train/val split.

Public datasets used for the released models:

* polygon arena: <https://www.kaggle.com/datasets/elizamoscovskaya/ant-2-keypoints-dataset>
* natural substrate: <https://www.kaggle.com/datasets/elizamoscovskaya/ant-2-keypoints-dataset-on-natural-substrate>
