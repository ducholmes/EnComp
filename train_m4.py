import torch, os, sys, json, gc, argparse, functools
from torch.optim import AdamW
from torch.utils.data import DataLoader
from torch import amp
from tqdm.auto import tqdm
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
from peft import LoraConfig, get_peft_model, TaskType

from data_load_capped import SentImpSet, collate_fn_sent_imp
from loss_cap_bce import SentenceImportanceLoss
from model4 import TextProbNet, save_pretrained_merged  # helper imported

# ----------------------------- validation ---------------------------------

def _validate(model, dl, loss_fn, device):
    model.eval(); total = 0.0
    with torch.no_grad(), amp.autocast(device_type='cuda'):
        for batch in tqdm(dl, desc='Valid', leave=False, dynamic_ncols=True):
            ids   = batch['input_ids'].to(device)
            mask  = batch['attention_mask'].to(device)
            orig  = batch['origin_ids']; ctx = batch['context_indices']; labs = batch['labels_map']
            scores, logits, _ = model(ids, mask)
            loss = loss_fn(scores, logits, orig, ctx, labs)
            total += loss.item()
    return total/len(dl) if len(dl) else 0

# ----------------------------- training -----------------------------------

def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Device:', device)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    with open(args.data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    split = int(len(data)*0.9); train_data, val_data = data[:split], data[split:]
    collate = functools.partial(collate_fn_sent_imp, tokenizer=tokenizer, max_length=args.max_seq_length)
    dl_train = DataLoader(SentImpSet(train_data, tokenizer), batch_size=args.per_device_batch_size, shuffle=True,
                          collate_fn=collate, num_workers=args.num_workers, pin_memory=device.type=='cuda')
    dl_val   = DataLoader(SentImpSet(val_data,   tokenizer), batch_size=args.per_device_batch_size, shuffle=False,
                          collate_fn=collate, num_workers=args.num_workers, pin_memory=device.type=='cuda') if val_data else None

    model = TextProbNet(model_name=args.model_name, dropout_rate=args.dropout_rate,
                        attn_implementation=None if args.attn_implementation=='none' else args.attn_implementation,
                        gradient_checkpointing=args.gradient_checkpointing)
    lora_cfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout, bias='none',
                          target_modules=['attn.Wo','attn.Wqkv','mlp.Wi','mlp.Wo'], task_type=TaskType.FEATURE_EXTRACTION)
    model.encoder = get_peft_model(model.encoder, lora_cfg)  # type: ignore[attr-defined]

    for n,p in model.named_parameters():
        p.requires_grad = ('lora_' in n) or any(k in n for k in ['final_classifier','answerability_head','key','value','query','proj'])

    model.to(device)

    loss_fn = SentenceImportanceLoss(m1=args.margin_m1, m2=args.margin_m2, m3=args.margin_m3,
                                     alpha=args.alpha, beta=args.beta, gamma=args.gamma, delta=0.5, reduction='mean')
    opt = AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, eps=args.adam_epsilon)
    steps_per_epoch = max(1, len(dl_train)//args.gradient_accumulation_steps)
    scheduler = get_linear_schedule_with_warmup(opt, args.warmup_steps, steps_per_epoch*args.num_epochs)
    scaler = amp.GradScaler()

    best_val = float('inf'); global_step = 0
    for epoch in range(args.num_epochs):
        model.train(); total_loss = 0.0
        bar = tqdm(enumerate(dl_train), total=len(dl_train), desc=f'Epoch {epoch+1}', dynamic_ncols=True)
        for step, batch in bar:
            ids=batch['input_ids'].to(device); mask=batch['attention_mask'].to(device)
            orig=batch['origin_ids']; ctx=batch['context_indices']; labs=batch['labels_map']
            with amp.autocast(device_type='cuda'):
                scores, logits, _ = model(ids, mask)
                loss = loss_fn(scores, logits, orig, ctx, labs) / args.gradient_accumulation_steps
            scaler.scale(loss).backward()
            if (step+1)%args.gradient_accumulation_steps==0 or (step+1)==len(dl_train):
                scaler.unscale_(opt);
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                scaler.step(opt); scaler.update(); opt.zero_grad(); scheduler.step(); global_step+=1
            total_loss += loss.item()*args.gradient_accumulation_steps
            bar.set_postfix({'loss':f"{total_loss/(step+1):.4f}", 'lr':f"{scheduler.get_last_lr()[0]:.2e}"})
            del ids, mask
        print(f"Epoch {epoch+1} train loss: {total_loss/len(dl_train):.4f}")
        if dl_val:
            val_loss = _validate(model, dl_val, loss_fn, device)
            print(f"Epoch {epoch+1} val loss: {val_loss:.4f}")
            if val_loss < best_val:
                best_val = val_loss
                out = os.path.join(args.saved_models, f'epoch_{epoch+1}')
                os.makedirs(out, exist_ok=True)
                save_pretrained_merged(model, out)
                tokenizer.save_pretrained(out)
                torch.save(vars(args), os.path.join(out, 'training_args.bin'))
                print('saved', out)
        gc.collect(); torch.cuda.empty_cache()

if __name__ == '__main__':
    p = argparse.ArgumentParser(); 
    p.add_argument('data_path'); 
    p.add_argument('--saved_models', default='saved')
    p.add_argument('--max_seq_length', type=int, default=1930)
    p.add_argument('--model_name', default='answerdotai/ModernBERT-large'); 
    p.add_argument('--dropout_rate', type=float, default=0.1)
    p.add_argument('--lora_r', type=int, default=8); 
    p.add_argument('--lora_alpha', type=int, default=16); 
    p.add_argument('--lora_dropout', type=float, default=0.1)
    p.add_argument('--gradient_checkpointing', default=True); 
    p.add_argument('--attn_implementation', default='flash_attention_2')
    p.add_argument('--gradient_accumulation_steps', type=int, default=8); 
    p.add_argument('--num_epochs', type=int, default=10)
    p.add_argument('--per_device_batch_size', type=int, default=1); 
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--adam_epsilon', type=float, default=1e-8); 
    p.add_argument('--warmup_steps', type=int, default=100)
    p.add_argument('--max_grad_norm', type=float, default=1.0); 
    p.add_argument('--num_workers', type=int, default=10)
    p.add_argument('--margin_m1', type=float, default=0.5); 
    p.add_argument('--margin_m2', type=float, default=0.2); 
    p.add_argument('--margin_m3', type=float, default=0.05)
    p.add_argument('--alpha', type=float, default=1.0); 
    p.add_argument('--beta', type=float, default=1.0); 
    p.add_argument('--gamma', type=float, default=1.0)
    args = p.parse_args()
    train(args)