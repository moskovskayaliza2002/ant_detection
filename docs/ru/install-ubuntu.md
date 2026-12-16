# Установка на Ubuntu / Linux

[English](../en/install-ubuntu.md) | **Русский**

Проект работает на Ubuntu 20.04, 22.04 и 24.04 (на других дистрибутивах тоже, но
команды пакетного менеджера могут отличаться). Установка такая же, как на
Windows: виртуальное окружение плюс файл зависимостей, отличаются только команды.

## Содержание

* [1. Что понадобится](#1-что-понадобится)
* [2. Системные пакеты](#2-системные-пакеты)
* [3. Загрузка проекта](#3-загрузка-проекта)
* [4. Запуск установщика](#4-запуск-установщика)
* [5. Веса моделей](#5-веса-моделей)
* [6. Запуск](#6-запуск)
* [7. Ручная установка](#7-ручная-установка)
* [8. CUDA и PyTorch](#8-cuda-и-pytorch)
* [9. Если что-то пошло не так](#9-если-что-то-пошло-не-так)

## 1. Что понадобится

| Компонент | Требование |
| --- | --- |
| ОС | Ubuntu 20.04 / 22.04 / 24.04, 64-бит |
| Python | 3.12 (`python3 --version`) |
| Место на диске | ~5 ГБ под окружение, плюс место под видео и результаты |
| ОЗУ | минимум 8 ГБ, рекомендуется 16 ГБ |
| Видеокарта | не обязательна; NVIDIA + драйвер + CUDA (см. [раздел 8](#8-cuda-и-pytorch)) |

## 2. Системные пакеты

```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip python3-dev \
                    build-essential git libgl1 libglib2.0-0
```

PyQt5 требует несколько библиотек X11. На обычном десктопном Ubuntu они уже
установлены; на минимальной системе добавьте:

```bash
sudo apt install -y libxcb-xinerama0 libxcb-cursor0 libxkbcommon-x11-0 \
                    libegl1 libxrandr2 libxi6 libsm6 libice6
```

Видео в интерфейсе воспроизводится через GStreamer (Qt Multimedia). Если не
установлен декодер H.264/MP4, предпросмотр остаётся чёрным, а Qt пишет
`No decoder available for type 'video/mpeg...'`; поставьте плагины:

```bash
sudo apt install -y gstreamer1.0-plugins-base gstreamer1.0-plugins-good \
                    gstreamer1.0-plugins-bad gstreamer1.0-plugins-ugly \
                    gstreamer1.0-libav gstreamer1.0-tools
```

`ffmpeg` и `vlc` — необязательные помощники для просмотра видео вне приложения:

```bash
sudo apt install -y ffmpeg vlc
```

## 3. Загрузка проекта

```bash
cd ~
git clone <адрес-репозитория> ant_detection
cd ant_detection
```

## 4. Запуск установщика

```bash
chmod +x installers/install_ubuntu.sh
./installers/install_ubuntu.sh
```

Скрипт создаёт `.venv`, устанавливает PyTorch (CUDA-сборку, если доступна
`nvidia-smi`) и все зависимости, затем проверяет импорты.

Параметры:

| Команда | Что делает |
| --- | --- |
| `./installers/install_ubuntu.sh` | CUDA-сборка под драйвер (определяется по `nvidia-smi`), иначе CPU |
| `./installers/install_ubuntu.sh --cpu` | Принудительно CPU-сборка |
| `./installers/install_ubuntu.sh --cuda cu118` | Принудительно выбрать сборку: `cu118`, `cu121` или `cu124` |
| `./installers/install_ubuntu.sh --recreate` | Удалить `.venv` и установить заново |

## 5. Веса моделей

Скачайте веса (ссылки — в разделе [Модели](models.md)) и создайте структуру:

```
best_model/
├── polygon_yolo/weights/best.pt
├── natural_sub_yolo/weights/best.pt
└── resnet_best.pth
```

## 6. Запуск

```bash
cd ~/ant_detection
bash installers/run_gui.sh
```

или напрямую:

```bash
source .venv/bin/activate
python gui/desktop.py
```

Как работать с окном — в [руководстве по приложению](gui.md).

## 7. Ручная установка

```bash
cd ~/ant_detection
python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip setuptools wheel
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r installers/requirements-linux.txt

python gui/desktop.py
```

## 8. CUDA и PyTorch

Если у вас видеокарта NVIDIA, GPU может ускорить детектирование в 5–20 раз.
Пошаговая инструкция (драйвер, `nvidia-smi`, CUDA toolkit, проверка
`torch.cuda.is_available()`) — на отдельной странице:
[Установка CUDA](install-cuda.md).

Быстрая проверка, что PyTorch видит видеокарту:

```bash
source .venv/bin/activate
python -c "import torch; print(torch.cuda.is_available(), torch.version.cuda)"
```

## 9. Если что-то пошло не так

| Проблема | Решение |
| --- | --- |
| `python3 -m venv`: `ensurepip is not available` | `sudo apt install python3-venv python3-pip` |
| `Could not load the Qt platform plugin "xcb"` | Поставьте библиотеки X11 из раздела 2 или запустите с `QT_DEBUG_PLUGINS=1`, чтобы увидеть, какой не хватает |
| `libGL.so.1: cannot open shared object file` | `sudo apt install libgl1` |
| `nvidia-smi: command not found`, но видеокарта есть | Установите проприетарный драйвер: `sudo ubuntu-drivers autoinstall`, затем перезагрузка |
| `torch.cuda.is_available()` возвращает `False` | Сборка PyTorch не соответствует драйверу; переустановите PyTorch с CUDA-версией, поддерживаемой драйвером (см. [Установка CUDA](install-cuda.md)) |
| Удалённый сервер без дисплея | Интерфейсу нужен дисплей. Используйте X11 forwarding (`ssh -X`) или запускайте скрипты из командной строки (см. [Запуск скриптов](scripts.md)) |
| `Permission denied` при запуске .sh | `chmod +x installers/*.sh` |
| Видео в предпросмотре чёрное; `No decoder available for type 'video/mpeg...'` или `Your GStreamer installation is missing a plug-in` | Поставьте плагины GStreamer из раздела 2 (для H.264/MP4 нужен `gstreamer1.0-libav`) |
| При установке: `launch-ros ... requires pyyaml, which is not installed` | В оболочке активировано окружение ROS (`PYTHONPATH`). Проекту ROS не нужен; текущий установщик сам очищает `PYTHONPATH`. Для старой копии выполните `unset PYTHONPATH` перед установщиком или `installers/install_ubuntu.sh --recreate` |
