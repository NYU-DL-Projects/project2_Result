"""Export the T40 step-275 record using its verified L4 validation decoder."""
import hashlib
import json
import shutil
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import peft
import torch
import transformers
from huggingface_hub import snapshot_download
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    project = Path('/content/drive/MyDrive/DL_Project2')
    result = project / 'result'
    run_id = Path(__file__).resolve().parent.name
    source = '12-04-12-42_C_sft-grpo-T40-fromT39-partials'
    replay = '12-04-14-23_F_prompt-generation-Q12-fromT40-holdout'
    helper_run = '12-04-15-12_C_sft-grpo-T44-fromT40-uniform'
    kit = project / 'Archive/project2_starterkit'
    helpers = result / 'configs' / helper_run
    adapter = result / 'checkpoints' / source / 'grpo/step-0275'
    proof = json.loads((result / 'evaluations/validation' / replay / 'l4-replay/replay.json').read_bytes())
    assert torch.cuda.get_device_name(0) == proof['inference_gpu'] == 'NVIDIA L4' and torch.cuda.is_bf16_supported()
    assert (proof['training_run'], proof['checkpoint'], proof['correct'], proof['rows']) == (source, 'step-0275', 296, 300)
    expected = {adapter/'adapter_model.safetensors': proof['adapter_sha256'], adapter/'adapter_config.json':'d27c147b706ed5788c05603440d9be1e7dda1b94c449825cdd229170def7e835', kit/'reward.py':'2230f95ef6b24b0a17a1f07a4ece3fb43585f52d354d0ee8ac76fca83982e9db', kit/'test.csv':'f2ecb6f6767e261ddc1e568c4621814af67b9ae1ed87b235e5419ad798da5896', kit/'sample_submission.csv':'8ed3e0255c3d571a26ee80f5bae8130816a1700147b72400639697ecf9c478e8', helpers/'prompt_holdout.py':'3846f082f64d68f336b3f9cf3de0253d354dc00ada7453b86e23be4e3d684f05', helpers/'group_workflow.py':'2f66b750c0c37d6aedf0bb27b2946eb64c965db7f31c1f5afac93c70c2fef19a', helpers/'group_recipes.py':'e023a24cb0ba4a62fe082b70c5e0c5ff662b6348d8550b2c6f07f707aab95919'}
    for path, checksum in expected.items():
        if digest(path) != checksum:
            raise ValueError(f'Input checksum mismatch: {path}')
    sys.path[:0] = [str(helpers), str(kit)]
    from prompt_holdout import BASE, REVISION, BASE_WEIGHTS_SHA256, CONTROL, evaluate_split
    from group_workflow import audit_predictions, write_json
    from reward import INVALID
    assert (proof['prompt'], proof['base_revision'], proof['max_new_tokens'], proof['batch_size'], proof['greedy'], proof['bfloat16']) == (CONTROL, REVISION, 128, 8, True, True)
    output = result / 'evaluations/test' / run_id
    output.mkdir(parents=True, exist_ok=True)
    target = output / f'{run_id}_submission.csv'
    receipt = output / 'export.json'
    if receipt.is_file():
        previous = json.loads(receipt.read_bytes())
        assert previous['adapter_sha256'] == proof['adapter_sha256']
        assert all(digest(output / f) == h for f, h in previous['output_sha256'].items())
        print('Existing submission verified', audit_predictions(kit, 'test', target), flush=True)
        return
    base_dir = Path(snapshot_download(BASE, revision=REVISION, allow_patterns=['config.json','generation_config.json','model.safetensors','tokenizer*','vocab.json','merges.txt']))
    assert digest(base_dir/'model.safetensors') == BASE_WEIGHTS_SHA256
    tokenizer = AutoTokenizer.from_pretrained(base_dir, padding_side='left', local_files_only=True)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(base_dir, torch_dtype=torch.bfloat16, attn_implementation='sdpa', local_files_only=True).to('cuda')
    eos = base.generation_config.eos_token_id
    ends = {eos} if isinstance(eos, int) else set(eos)
    model = PeftModel.from_pretrained(base, adapter).eval()
    model.requires_grad_(False)
    model.config.use_cache = True
    with tempfile.TemporaryDirectory(dir='/content') as temp:
        work = Path(temp)
        audited = evaluate_split(kit, model, tokenizer, 'cuda', ends, 'test', CONTROL, work)
        for suffix in ('.csv','.jsonl'):
            src, dst = work / ('predictions' + suffix), target.with_suffix(suffix)
            if dst.exists() and digest(src) != digest(dst):
                raise ValueError(f'Existing export differs: {dst}')
            if not dst.exists():
                shutil.copyfile(src, dst)
            assert digest(src) == digest(dst)
    assert audited == audit_predictions(kit, 'test', target) == {'rows':600, 'id_order_and_parser_verified':True}
    traces = [json.loads(line) for line in target.with_suffix('.jsonl').read_text().splitlines()]
    info = dict(run_id=run_id, training_run=source, selected_checkpoint=proof['checkpoint'], adapter_sha256=proof['adapter_sha256'], base=BASE, base_revision=REVISION, base_sha256=BASE_WEIGHTS_SHA256, validation_replay=replay, validation_correct=296, validation_count=300, training_gpu=proof['training_gpu'], inference_gpu=torch.cuda.get_device_name(0), dtype='bfloat16', prompt=CONTROL, do_sample=False, num_beams=1, num_return_sequences=1, max_new_tokens=128, batch_size=8, audit=audited, invalid=sum(x['prediction']==INVALID for x in traces), helper_run=helper_run, input_sha256={str(p.relative_to(project)):v for p,v in expected.items()}, script_sha256=digest(Path(__file__)), output_sha256={f.name:digest(f) for f in (target,target.with_suffix('.jsonl'))}, torch=str(torch.__version__), transformers=transformers.__version__, peft=peft.__version__, finished=datetime.now(ZoneInfo('America/New_York')).isoformat())
    write_json(receipt, info)
    print('Verified submission', target, 'rows', audited['rows'], 'invalid', info['invalid'], flush=True)


if __name__ == '__main__':
    main()
