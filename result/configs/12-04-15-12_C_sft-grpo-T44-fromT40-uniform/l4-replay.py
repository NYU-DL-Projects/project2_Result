"""Replay the frozen T44 uniform SFT adapter on the original Colab L4, after the training batch."""
from pathlib import Path
from datetime import datetime
import hashlib,json,os,shutil,subprocess,sys,tempfile,time
from zoneinfo import ZoneInfo

def run_replay():
    import torch, transformers, peft
    mount=Path('/content/drive')
    drive=mount/'MyDrive/DL_Project2'
    if not mount.is_mount() or torch.cuda.get_device_name(0)!='NVIDIA L4' or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Use the existing mounted Drive and NVIDIA L4')
    result=drive/'result'
    n='12-04-15-12_C_sft-grpo-T44-fromT40-uniform'
    batch=drive/'Archive/tools/hw-t39-followups-v3-20261204'
    prior=json.loads((batch/'T41-targeted-low43.json').read_bytes())
    assert prior['run_id']=='12-04-16-38_A_baseline-optimization-T41-fromT39-targeted-low43'
    assert (result/'evaluations/checks'/prior['run_id']/'nonweight-sha256.json').is_file()
    output=result/'evaluations/validation'/n/'sft-l4'
    receipt=output/'replay.json'
    digest=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
    if receipt.is_file():
        info=json.loads(receipt.read_bytes())
        for filename,checksum in info['output_sha256'].items():assert digest(output/filename)==checksum
        print('ALREADY VERIFIED',info['score'],flush=True);return
    root=Path(tempfile.mkdtemp(prefix='project2-t44-replay-',dir='/content'))
    for folder in ('Archive/tools','result/configs'):(root/folder).mkdir(parents=True,exist_ok=True)
    cfg=result/'configs'/n
    (root/'result/configs'/n).symlink_to(cfg,target_is_directory=True)
    kit=next((q for q in (Path('/content/project2-course'),drive/'Archive/project2_starterkit', drive/'project2_data') if (q/'validation.csv').is_file() and (q/'reward.py').is_file()),None)
    if kit is None:raise FileNotFoundError('Cannot locate the verified course kit')
    assert digest(kit/'validation.csv')=='0c2139d34d23c79f4ba95cef71052e0a715ee4f5d57afa69df458c29d7916731'
    (root/'Archive/project2_starterkit').symlink_to(kit,target_is_directory=True)
    scripts=drive/'Archive/tools/hw-priority-replays-t42-20261204'
    script=root/'Archive/tools/reproduce_t44_sft.py'
    shutil.copyfile(scripts/script.name,script)
    expected=json.loads((scripts/'sha256.json').read_bytes())
    for file,h in expected.items():assert digest(scripts/file)==h,file
    inference=root/'fresh';t=time.monotonic()
    subprocess.run([sys.executable,'-B','-u',str(script),'generate','--drive',str(drive),'--device','cuda','--output',str(inference)],check=True)
    sys.path.insert(0,str(cfg));from group_workflow import audit_predictions,paired
    m=audit_predictions(kit,'validation',inference/'predictions.csv');assert m==json.loads((inference/'metrics.json').read_bytes())
    mac=result/'evaluations/validation'/n/'sft/predictions.csv';macscore=audit_predictions(kit,'validation',mac);assert macscore['all']['correct']==299
    diff=paired(kit,mac,inference/'predictions.csv');output.mkdir(parents=True,exist_ok=True)
    hashes={}
    for f in ('predictions.csv','predictions.jsonl','metrics.json'):
        dst=output/f;src=inference/f
        if dst.exists():assert digest(dst)==digest(src)
        else:shutil.copyfile(src,dst)
        hashes[f]=digest(dst);assert hashes[f]==digest(src)
    info={'run_id':n,'training_hardware':'Apple M4 Pro (MPS)','inference_gpu':torch.cuda.get_device_name(0),'score':m['all']['correct'],'rows':300,'invalid':m['all']['invalid'],'mps_validation':299,'paired':{k:diff[k] for k in ('corrected','newly_missed','corrected_ids','newly_missed_ids','mcnemar_p_value')},'torch':str(torch.__version__),'cuda':torch.version.cuda,'transformers':transformers.__version__,'peft':peft.__version__,'bfloat16':True,'batch_size':8,'max_new_tokens':128,'greedy':True,'adapter_sha256':digest(drive/'result/checkpoints'/n/'sft/adapter_model.safetensors'),'script_sha256':digest(script),'output_sha256':hashes,'time_seconds':time.monotonic()-t,'finished':datetime.now(ZoneInfo('America/New_York')).isoformat()}
    pending=receipt.with_suffix('.pending');pending.write_text(json.dumps(info,indent=2)+'\n');pending.replace(receipt);print('VERIFIED T44 SFT',info,flush=True)

if __name__=='__main__':run_replay()
