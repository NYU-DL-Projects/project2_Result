from pathlib import Path
import sys
import torch
project=Path('/content/drive/MyDrive/DL_Project2')
assert torch.cuda.get_device_name(0)=='NVIDIA L4'
sys.path.insert(0,str(Path(__file__).parent))
from group_workflow import course_inputs, drive_results
from google.colab import files
kit=course_inputs(Path(__file__).parent,project,files.upload)
sys.path.insert(0,str(kit))
from partial_product_traces import collect
root=drive_results()
first=root/'evaluations/train/12-04-12-30_C_sft-grpo-Q11-fromT39-partials'
print(collect(root,kit,first/'units-first',previous=first/'remaining'),flush=True)
