# yoloe-open-vocabulary-media-segmentation

这个 repo 使用 Ultralytics `YOLOE` 对图片或视频做开放词汇分割。
图片会输出标注图；视频会逐帧推理，并用 FFmpeg 把标注后的视频和原视频音频合并。

## 环境准备

使用 `uv` 安装依赖：
```bash
uv sync --extra notebook
```

Ubuntu 上还需要 FFmpeg：

```bash
sudo apt update
sudo apt install ffmpeg
```

## 数据准备

数据、模型权重、输入媒体下载：

模型权重来自 Ultralytics 官方资产：

| 文件 | 作用 | 下载地址 |
|---|---|---|
| `yoloe-26x-seg.pt` | YOLOE 分割主模型权重 | <https://github.com/ultralytics/assets/releases/download/v8.4.0/yoloe-26x-seg.pt> |
| `mobileclip2_b.ts` | MobileCLIP 文本编码器，用于把 prompt 转为文本特征 | <https://github.com/ultralytics/assets/releases/download/v8.4.0/mobileclip2_b.ts> |

脚本会在缺失时自动下载这两个文件。也可以手动下载：

```bash
mkdir -p models
curl -L https://github.com/ultralytics/assets/releases/download/v8.4.0/yoloe-26x-seg.pt \
  -o models/yoloe-26x-seg.pt
curl -L https://github.com/ultralytics/assets/releases/download/v8.4.0/mobileclip2_b.ts \
  -o models/mobileclip2_b.ts
```

输入图片或视频放到 `data/` 下，例如：

```text
data/test.jpg
data/test.mp4
```


## 运行推理

```bash
uv run scripts/run_yoloe_video.py \
  --input data/test.mp4 \
  --device 0 \
```

处理图片：

```bash
uv run scripts/run_yoloe_video.py \
  --input data/test.jpg \
  --device cpu \
```

如果没有 NVIDIA GPU，先用 CPU 跑一张图片或一段短视频。

> Notebook 默认把 `data/test.mp4` 的 `00:44` 到 `01:00` 截出来作为测试片段：

```bash
mkdir -p data/clips
ffmpeg -y -v error \
  -ss 00:44 -to 01:00 \
  -i data/test.mp4 \
  -c copy data/clips/test_00-44_01-00.mp4

uv run scripts/run_yoloe_video.py \
  --input data/clips/test_00-44_01-00.mp4 \
  --device cpu \
  --output-dir outputs/clip \
  --scale original
```

最终输出默认在：

```text
outputs/compressed_test.mp4
outputs/test_yoloe.jpg
```

## 参数说明

| 参数 | 原值 | 作用 |
|---|---:|---|
| `CONF_THRESHOLD` | `0.05` | 置信度，卡通角色检测的最低分数 |
| `MAX_DET` | `1` | 每张图或每帧最多保留 1 个目标 |
| `IOU_THRESHOLD` | `0.1` | NMS 重叠过滤阈值 |
| `VID_STRIDE` | `1` | 视频每帧都处理，不跳帧 |
| `MODEL_FILENAME` | `yoloe-26x-seg.pt` | YOLOE 分割模型权重 |
