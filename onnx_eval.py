import argparse
from src.core import YAMLConfig
from src.solver import TASKS

def main(args) -> None: 

    cfg = YAMLConfig(args.config, resume=args.resume) 

    if args.resume:
        if "HGNetv2" in cfg.yaml_cfg:
            cfg.yaml_cfg["HGNetv2"]["pretrained"] = False

    solver = TASKS[cfg.yaml_cfg["task"]](cfg)

    
    solver.val_onnx(ONNX_MODEL_PATH)
    # solver.val()

if __name__ == "__main__":
    
    ONNX_MODEL_PATH = "/home/bao.phan/workspace/D-FINE/weight/onnx/dfine_slim.onnx"
    VAL_JSON_PATH = "/home/bao.phan/workspace/D-FINE/dataset/train_val/annotations/val_instances.json"
    VAL_IMG_DIR = "/home/bao.phan/workspace/D-FINE/dataset/train_val/val2017"
    
    parser = argparse.ArgumentParser()   
    parser.add_argument("-c", "--config", type=str, required=True)
    parser.add_argument("-r", "--resume", type=str, help="resume from checkpoint")
    args = parser.parse_args()
    main(args)

