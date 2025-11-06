from box import Box

config = {
    "num_devices": 1,
    "batch_size": 2,
    "num_workers": 2,
    "num_epochs": 50,
    "save_interval": 5,
    "eval_interval": 100,
    "log_interval": 200,
    "resume": None,
    "device": "cuda:0",
    "out_dir": "new01",
    "opt": {
        "learning_rate": 1e-4,
        "weight_decay": 5e-5,
        "decay_factor": 5,
        "steps": [40000, 70000],
        "warmup_steps": 5000,
        "total_steps": 100000,
    },
    "model": {
        "type": 'vit_b',
        "sam_checkpoint": "/root/workspace/WBSAM/segment_anything/sam_vit_b_01ec64.pth",
        "checkpoint": "/root/workspace/WBSAM/weights/wbsam.pth",
        "freeze": {
            "image_encoder": True,
            "prompt_encoder": True,
            "mask_decoder": True,
        },
    },
    "dataset": {
        "img_dir": "/root/workspace/WBSAM/data/JPEGImages",
        "gt_img_dir": "/root/workspace/WBSAM/data/SegmentationClass",
        "train_split": "/root/workspace/WBSAM/data/ImageSets/Segmentation/train.txt",
        "val_split": "/root/workspace/WBSAM/data/ImageSets/Segmentation/val.txt",
        "test_split": "/root/workspace/WBSAM/data/ImageSets/Segmentation/test.txt",
        "outputs": "generalization/GLH/no_segformer/",
        "sample_num": 4,
        "target_size": 1024        
    }
}

cfg = Box(config)
