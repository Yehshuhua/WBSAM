## Requirements

```
pip install -r requirements.txt
```

## Training & Testing

The code is tested under a Linux desktop with torch 2.0.1 and Python 3.10. All experiments are conducted on a single NVIDIA GeForce RTX4090 with 24GB memory.
The training model can be obtained from the following link.*[Google Drive](https://drive.google.com/file/d/1fb_votkmrloYmb_WxN-6aN1nEBDqLOWV/view?usp=sharing)*.

**Training:**

```python
 python tools/train.py 
```

**Testing:**

```
python inference_seg.py
```


## Acknowledgement

The implemention is based on *[RSPrompter](https://github.com/KyanChen/RSPrompter)*. Thanks to the developers of the RSPrompter project.
We also thank the developers of *[mmsegmentation](https://github.com/open-mmlab/mmsegmentation
)* for providing the pre-trained models.


