# FGVC-Aircraft classification

Train a pretrained YOLO11s classifier on the 100 aircraft variants. The defaults for the RTX 4070 are 320-pixel inputs, batch size 32, mixed precision, and 60 epochs. The script uses the official training and validation splits and prepares the official test split for separate evaluation.

## Install on Windows

Install 64-bit Python 3.12 with `py install 3.12-64` if needed. From PowerShell or Command Prompt in this folder, create a virtual environment with that interpreter and install the CUDA 12.8 build of PyTorch. If you already created `.venv` with Python 3.15, rename it first with `ren .venv .venv-py315` in Command Prompt. Keep the Python 3.12 environment for resuming training. [PyTorch CUDA 12.8 wheel index](https://download.pytorch.org/whl/cu128/torch/)

```powershell
py -V:3.12-64 -m venv .venv
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.get_device_name(0))"
```

## Prepare and train

Download and extract the official archive into the `datasets` folder. Pass either the extracted `fgvc-aircraft-2013b` directory or its `data` subdirectory to `--prepare`. Preparation removes the bottom 20-pixel banner from each training and evaluation copy, as specified by the dataset authors. [Oxford FGVC-Aircraft download](https://www.robots.ox.ac.uk/~vgg/data/fgvc-aircraft/)

```powershell
.\.venv\Scripts\python.exe train_aircraft.py --prepare .\datasets\fgvc-aircraft-2013b
.\.venv\Scripts\python.exe train_aircraft.py
```

The first run downloads the pretrained classifier weights. If GPU memory is tight, start with `--batch 16`. Use `--name` for a separate experiment. [YOLO11 model documentation](https://docs.ultralytics.com/models/yolo11/)

## Stop and resume

Press **Ctrl+C** to stop. Ultralytics saves `last.pt` and a numbered backup such as `epoch0.pt` after a completed epoch. Resume restores the optimizer state and continues at the next epoch. Progress from the interrupted epoch is repeated. If you stop before the first checkpoint is written, start again with the original training command. [Ultralytics resume documentation](https://docs.ultralytics.com/modes/train/#resuming-interrupted-trainings)

```powershell
.\.venv\Scripts\python.exe train_aircraft.py --resume
```

The default checkpoint is `runs/fgvc-aircraft/weights/last.pt`. For a differently named run, pass the explicit checkpoint path. If a stop interrupts the checkpoint write, pass the newest readable numbered backup from that run. The command below shows an example. Backup numbering starts at zero, and one file is kept per epoch.

```powershell
.\.venv\Scripts\python.exe train_aircraft.py --resume .\runs\fgvc-aircraft\weights\epoch12.pt
```

Use `best.pt` for inference and test evaluation. After the scheduled epochs finish, use `--model` and `--name` to start a new training run initialized from those weights.

```powershell
.\.venv\Scripts\yolo.exe classify val model=runs/fgvc-aircraft/weights/best.pt data=datasets/fgvc-aircraft-yolo split=test imgsz=320 device=0
```

## Predict the aircraft variant in a photo

Run this from Command Prompt. The script reads `runs/fgvc-aircraft/weights/best.pt` by default and prints the top predicted aircraft variant and its confidence for each image. You can also pass a folder of images.

```cmd
.venv\Scripts\python.exe predict_aircraft.py "C:\path\to\aircraft.jpg"
.venv\Scripts\python.exe predict_aircraft.py "C:\path\to\photos" --weights best.pt
```

Use `--device cpu` to run on the CPU. The classifier chooses among the 100 variants it learned during training.
