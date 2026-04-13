import json

# Assuming COCO format
with open('/home/bao.phan/workspace/D-FINE/dataset/train_val/annotations/train_instances.json', 'r') as f:
    data = json.load(f)

max_id = max([ann['category_id'] for ann in data['annotations']])
print(f"The maximum category_id in the dataset is: {max_id}")