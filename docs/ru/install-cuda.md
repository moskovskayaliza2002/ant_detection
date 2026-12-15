# Установка CUDA для PyTorch (Ubuntu)

[English](../en/install-cuda.md) | **Русский**

Эта страница нужна только для работы на видеокарте NVIDIA. Установщик
(`installers/install_ubuntu.sh`) уже ставит CUDA-сборку PyTorch — в системе нужен
только совместимый драйвер.

## Шаг 1. Выберите версию CUDA

Откройте <https://pytorch.org/get-started/locally/> и посмотрите, какие версии
предлагаются для текущего релиза PyTorch. Версия CUDA ограничена драйвером, а не
моделью видеокарты.

## Шаг 2. Проверьте драйвер

```bash
nvidia-smi
```

В правом верхнем углу показаны версия драйвера и максимальная поддерживаемая
версия CUDA. Таблица совместимости:
<https://docs.nvidia.com/deploy/cuda-compatibility/index.html#binary-compatibility__table-toolkit-driver>

Если команда не найдена, а карта есть, установите драйвер:

```bash
ubuntu-drivers devices          # посмотреть рекомендованную версию
sudo apt install nvidia-driver-535
sudo reboot
```

## Шаг 3. Установите CUDA toolkit (необязательно)

Колёса PyTorch уже содержат runtime CUDA, поэтому toolkit нужен только для
сборки собственных расширений:

```bash
sudo apt update
sudo apt install -y nvidia-cuda-toolkit nvidia-cuda-dev
nvcc --version
```

## Шаг 4. Установите подходящую сборку PyTorch

Внутри виртуального окружения проекта:

```bash
source .venv/bin/activate
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
```

Выберите `cu118`, `cu121` или `cu124` в соответствии с драйвером.

## Шаг 5. Проверка

```bash
python -c "import torch; print(torch.cuda.is_available()); print(torch.version.cuda)"
```

Если выводится `True` — всё готово. Если `False`, сборка PyTorch не соответствует
драйверу: поставьте другое колесо (например, `cu118` для старых драйверов) или
обновите драйвер.
