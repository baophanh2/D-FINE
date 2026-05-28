import json

# Assuming COCO format
with open('/home/bao.phan/workspace/D-FINE/dataset/train_val/annotations/train_instances.json', 'r') as f:
    data = json.load(f)

max_id = max([ann['category_id'] for ann in data['annotations']])
print(f"The maximum category_id in the dataset is: {max_id}")

# Need to load data batchwise 

gt_paths = ["dataset/train_val/annotations/val_instances.json"]
img_dirs = ["dataset/train_val/val2017"]
# batches: ["MMK_0003", "MMK_0006", "MMK_0010", "MMK_0014"]
batches = ["MMK_0000"]
# batches: ["MMK_0003"]

types = ["EP", "FP", "FE"]


