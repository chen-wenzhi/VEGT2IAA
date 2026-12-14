<div align="center">

<h1>VEG-T2IAA</h1>

<p><strong>Fine-Grained Verification Evidence-Guided Text-to-Image Alignment Assessment and Explanation</strong></p>

<div>
    Wenzhi Chen<sup>1</sup>&emsp;
    Bo Hu<sup>1,*</sup>&emsp;
    Leida Li<sup>2</sup>&emsp;
    Lihuo He<sup>2</sup>&emsp;
    Xinbo Gao<sup>1,2,*</sup>
</div>
<div>
    <sup>1</sup>Chongqing University of Posts and Telecommunications, Chongqing 400065, China&emsp;
    <sup>2</sup>Xidian University, Xi'an 710071, China
</div>

<a href="assets/pipeline.pdf"><img src="assets/pipeline.png" alt="VEG-T2IAA pipeline" width="100%" /></a>

</div>

## 🛠️ Environment

```txt
Python 3.10.20
PyTorch 2.11.0+cu129
CUDA 12.9
torchvision 0.26.0+cu129
Transformers 5.12.1
Accelerate 1.13.0
bitsandbytes 0.49.2
Pillow 10.4.0
NumPy 2.2.6
pandas 2.3.3
SciPy 1.15.3
```

Run all commands from the project root:

```bash
python -m pip install -r requirements.txt
```

## 🗂️ Datasets

Download the original images from the official dataset repositories:

| Dataset | `--dataset` | Link |
| --- | --- | --- |
| AGIQA-3K | `agiqa3k` | [GitHub](https://github.com/lcysyzxdxc/AGIQA-3k-Database) |
| AIGCIQA2023 | `aigciqa2023` | [GitHub](https://github.com/wangjiarui153/AIGCIQA2023) |
| PKU-I2IQA | `pkui2iqa` | [GitHub](https://github.com/jiquan123/I2IQA) |
| AGIAA-2K | `agiaa2k` | [GitHub](https://github.com/CQUPT-HuBo90/AGIAA-2K) |
| LongT2IBench | `longt2ibench` | [GitHub](https://github.com/yzc-ippl/LongT2IBench) |

Five-fold CSVs for the four smaller datasets are included in `data/splits/`. LongT2IBench follows the official split. Image paths in `data/sources/<dataset>.csv` are relative to `--image-root`.

## 🔎 Decomposition and Verification

Preparation uses [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B). Decompose prompts first, then verify each image:

```bash
python prepare.py --stage decompose --dataset agiqa3k
python prepare.py --stage verify --dataset agiqa3k --image-root /path/to/AGIQA-3K/all
```

## 🚀 Training and Testing

The five-fold datasets train each fold for the configured number of epochs (`--epochs`, default 50), then evaluate the final checkpoint once on that fold's test split. Retrain five-fold checkpoints created with earlier code before using test mode. LongT2IBench selects a checkpoint by validation SRCC and evaluates the selected checkpoint on the test split.

```bash
python train_test.py --dataset agiqa3k --device cuda:0 --checkpoint-dir outputs/checkpoints/agiqa3k
python train_test.py --dataset agiqa3k --device cuda:0 --mode test --checkpoint-dir outputs/checkpoints/agiqa3k
```

## Contact

For questions, please contact [d250201005@stu.cqupt.edu.cn](mailto:d250201005@stu.cqupt.edu.cn).
