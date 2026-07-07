织物缺陷检测数据集（yolo和voc两种标注方式  标签数：3145 框数: 4600
以下文字及代码仅供参考
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/7c86d293f09d4062ba37d7846cebbc5a.png)


 
7个类别以及框数： baekra (368), color issues (286), contamination (241), cut (738), gray stitch (879), selvet (647), stain (1441)

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/ac7ac86c9859478ca82b256e8f2cba3d.png)



![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/397ff031096948d4904b6a0136988afe.png)





### 📊 一、数据集总体信息

| 项目 | 描述 |
|------|------|
| **数据集名称** | 织物缺陷检测数据集（Fabric Defect Detection Dataset） |
| **任务类型** | 目标检测（Object Detection） |
| **图像总数** | **3,145 张** |
| **总标注框数** | **4,600 个** |
| **标注格式** | ✅ YOLO TXT 格式<br>✅ VOC XML 格式（开箱即用，支持主流检测框架） |
| **应用场景** | 纺织工业质检、智能验布机、自动化生产线缺陷筛查 |

---

### 🏷️ 二、缺陷类别及标注数量统计

| 类别 ID | 缺陷英文名 | 缺陷中文名 | 标注框数量 |
|--------|-------------|-------------|------------|
| 0 | baekra | 白条/纬档 | 368 |
| 1 | color issues | 色差/色花 | 286 |
| 2 | contamination | 杂质/污杂 | 241 |
| 3 | cut | 割伤/破洞 | 738 |
| 4 | gray stitch | 灰针/跳纱 | 879 |
| 5 | selvet | 毛球/起球 | 647 |
| 6 | stain | 污渍 | **1,441** |

> 🔢 **总计标注框数**：368 + 286 + 241 + 738 + 879 + 647 + 1,441 = **4,600**  
> 📌 **类别不平衡明显**：`stain`（污渍）占比超 31%，而 `contamination` 和 `color issues` 较少。

---



---

## 📁 一、项目结构建议

```bash
fabric_defect_yolo/
├── dataset.yaml                # 数据集配置文件
├── train.py                    # 主训练脚本
├── predict_demo.py             # 推理演示
├── export_model.py             # 模型导出
├── voc_to_yolo.py              # （可选）VOC 转 YOLO 脚本
└── data/
    ├── images/
    │   ├── train/              # 训练图像
    │   ├── val/                # 验证图像
    │   └── test/               # 测试图像
    └── labels/
        ├── train/              # YOLO .txt 标注
        ├── val/
        └── test/
```

> 💡 若你已有 YOLO 格式标注，可跳过转换；否则使用 `voc_to_yolo.py` 将 VOC XML 转为 YOLO TXT。

---

## 📄 二、数据集配置文件 `dataset.yaml`

```yaml
# dataset.yaml
path: ./data
train: images/train
val: images/val
test: images/test

nc: 7
names: [
  'baekra',
  'color_issues',
  'contamination',
  'cut',
  'gray_stitch',
  'selvet',
  'stain'
]
```

---

## 🚀 三、详细训练代码 `train.py`

```python
# train.py
from ultralytics import YOLO
import torch

def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"🚀 使用设备: {device}")

    # 选择模型（织物缺陷多为中等或小目标，推荐 yolov8s/m）
    model_name = "yolov8s.pt"       # 快速训练 & 边缘部署友好
    # model_name = "yolov8m.pt"     # 更高精度（若显存充足）

    project_name = "fabric_defect_detection"

    # 加载预训练模型
    model = YOLO(model_name)

    # 开始训练
    results = model.train(
        data='dataset.yaml',
        epochs=100,                 # 织物缺陷较清晰，100 轮通常足够
        imgsz=640,                  # 建议 640；若缺陷极小可试 1024
        batch=32,                   # 640 分辨率下 batch=32（32G 显存可设 64）
        name=project_name,
        device=device,
        patience=25,                # 早停容忍度
        save=True,
        plots=True,                 # 生成 PR 曲线、混淆矩阵、样本可视化图
        exist_ok=False,
        workers=8,
        optimizer='AdamW',
        lr0=0.01,
        lrf=0.01,

        # 数据增强（提升对纹理、光照变化的鲁棒性）
        augment=True,
        hsv_h=0.02,                 # 色调扰动（应对色差类缺陷）
        hsv_s=0.8,
        hsv_v=0.5,
        degrees=5.0,                # 轻微旋转（±5°）
        translate=0.1,
        scale=0.3,                  # 缩放范围较小（避免过度变形织物纹理）
        flipud=0.0,                 # 不上下翻转（织物方向通常固定）
        fliplr=0.5,                 # 左右翻转安全
        mosaic=1.0,                 # Mosaic 增强（对小缺陷如 contamination 有效）
        mixup=0.1
    )

    # 在测试集评估最终性能
    metrics = model.val(data='dataset.yaml', split='test')
    print("\n✅ 织物缺陷检测测试集结果:")
    print(f"  mAP@0.5 (all):      {metrics.box.map50:.5f}")
    print(f"  mAP@0.5:0.95:       {metrics.box.map:.5f}")
    print(f"  Precision:          {metrics.box.mp:.5f}")
    print(f"  Recall:             {metrics.box.mr:.5f}")

if __name__ == '__main__':
    main()
```

运行命令：
```bash
python train.py
```

---

## 🔍 四、推理演示 `predict_demo.py`

```python
# predict_demo.py
from ultralytics import YOLO

model = YOLO('runs/detect/fabric_defect_detection/weights/best.pt')

results = model.predict(
    source='fabric_sample.jpg',
    conf=0.3,           # 可适当降低以提高召回（避免漏检污渍等）
    iou=0.45,
    save=True,
    show=True,
    line_width=2,
    font_size=12
)

# 打印检测结果
class_names = [
    'Baekra', 'Color Issues', 'Contamination',
    'Cut', 'Gray Stitch', 'Selvet', 'Stain'
]

for result in results:
    boxes = result.boxes
    print(f"检测到 {len(boxes)} 处缺陷")
    for box in boxes:
        cls_id = int(box.cls.item())
        conf = float(box.conf.item())
        print(f"  → {class_names[cls_id]} (置信度: {conf:.3f})")
```

---

## 📤 五、模型导出（用于工业部署）

```python
# export_model.py
from ultralytics import YOLO

model = YOLO('runs/detect/fabric_defect_detection/weights/best.pt')

# 导出为 ONNX（通用）
model.export(format='onnx', imgsz=640, simplify=True)

# 导出为 TensorRT（NVIDIA GPU / Jetson）
model.export(format='engine', imgsz=640, half=True, device=0)

# 导出为 OpenVINO（Intel CPU）
model.export(format='openvino', imgsz=640)
```

---

## 🔄 六、VOC 转 YOLO 脚本（若需）

```python
# voc_to_yolo.py
import os
import xml.etree.ElementTree as ET

# 类别映射（必须与 dataset.yaml 一致）
class_names = ['baekra', 'color_issues', 'contamination', 'cut', 'gray_stitch', 'selvet', 'stain']
class_to_id = {name: idx for idx, name in enumerate(class_names)}

def convert_voc_to_yolo(xml_path, img_width, img_height):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    yolo_lines = []
    for obj in root.findall('object'):
        cls_name = obj.find('name').text
        if cls_name not in class_to_id:
            continue
        cls_id = class_to_id[cls_name]
        bbox = obj.find('bndbox')
        xmin = int(bbox.find('xmin').text)
        ymin = int(bbox.find('ymin').text)
        xmax = int(bbox.find('xmax').text)
        ymax = int(bbox.find('ymax').text)

        # 归一化中心点和宽高
        x_center = (xmin + xmax) / 2.0 / img_width
        y_center = (ymin + ymax) / 2.0 / img_height
        width = (xmax - xmin) / float(img_width)
        height = (ymax - ymin) / float(img_height)

        yolo_lines.append(f"{cls_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")
    return yolo_lines

# 示例：批量转换
def batch_convert(voc_dir, img_dir, output_label_dir):
    os.makedirs(output_label_dir, exist_ok=True)
    for xml_file in os.listdir(voc_dir):
        if not xml_file.endswith('.xml'):
            continue
        xml_path = os.path.join(voc_dir, xml_file)
        # 假设图像为 .jpg，可根据实际情况调整
        img_name = xml_file.replace('.xml', '.jpg')
        # 此处需获取图像实际尺寸（可用 PIL/OpenCV 读取）
        from PIL import Image
        img_path = os.path.join(img_dir, img_name)
        with Image.open(img_path) as img:
            w, h = img.size
        yolo_anns = convert_voc_to_yolo(xml_path, w, h)
        txt_path = os.path.join(output_label_dir, xml_file.replace('.xml', '.txt'))
        with open(txt_path, 'w') as f:
            f.write('\n'.join(yolo_anns))

# 使用示例（按需修改路径）
# batch_convert('data/voc_annotations', 'data/images', 'data/labels')
```

---

## ⚙️ 七、训练优化建议

| 问题 | 解决方案 |
|------|----------|
| **类别不平衡（stain 远多于 contamination）** | 启用 `copy_paste=0.2` 增强稀有类，或对少数类图像过采样 |
| **细小缺陷漏检** | 使用 `imgsz=1024` + `mosaic=1.0` |
| **织物纹理干扰误检** | 增加 `hsv_v` 和 `scale` 增强，提升模型对背景鲁棒性 |
| **部署到验布机** | 使用 `yolov8n/s` + TensorRT，可达 100+ FPS |


