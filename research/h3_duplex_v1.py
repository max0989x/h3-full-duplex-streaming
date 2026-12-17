"""Bounded native packed causal TF / LoRA smoke; no distributed engine or teacher.

Uses pinned upstream source and existing remote weights/caches only. Modes are
preflight (meta header plus tiny real backward), and one-step (requires passing
preflight). Original source is never patched by this runner.
"""
import argparse, gc, hashlib, json, os, sys, time, traceback, threading
import re
from pathlib import Path

ROOT=Path(os.environ.get('H3_DUPLEX_ROOT', 'work')).expanduser().resolve()
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'raven-training-src'))
parser=argparse.ArgumentParser();parser.add_argument('--mode',choices=['preflight','one-step','fit-diagnostic','text-diagnostic','generalization-diagnostic','compact-diagnostic','persistent-cache-diagnostic','persistent-online-diagnostic'],default='preflight')
parser.add_argument('--compact-history-chunks',type=int,default=None,
 help='Approximate fixed short GOP; currently only 1 is supported.')
parser.add_argument('--frames',type=int,default=39)
parser.add_argument('--compact-anchor',action='store_true',
 help='Keep the first committed clean block as an immutable identity/scene anchor.')
parser.add_argument('--latent-boundary-carry',action='store_true',
 help='After denoising, carry the previous terminal video latent into the new block boundary.')
parser.add_argument('--latent-appearance-anchor',type=float,default=0.0,
 help='Weak per-channel latent-mean pull toward the first committed block; 0 disables it.')
parser.add_argument('--prompt-schedule',default='',
 help='Comma-separated pre-encoded cases, one per causal chunk; the last case repeats.')
parser.add_argument('--cache-recent-chunks',type=int,choices=[1,2],default=2,
 help='Full clean media chunks retained beside the sparse first-scene sink.')
parser.add_argument('--cache-sink-video-tokens',type=int,choices=[256,720,1440],default=256)
parser.add_argument('--cache-copy-adastat-alpha',type=float,choices=[0.,.1,.25,.5],default=0.)
parser.add_argument('--cache-copy-scene-stat-only',action='store_true',
 help='Anchor the clean history-cache copy to first-block channel statistics instead of a drifting EMA.')
parser.add_argument('--persistent-load-adapter',default='',
 help='Relative path below the project root to a prior trainable-only adapter checkpoint.')
parser.add_argument('--persistent-merge-adapter',action='store_true',
 help='Merge the frozen persistent adapter into the inference weights on CPU, then omit PEFT modules.')
parser.add_argument('--persistent-lora-row-chunk',type=int,default=0,
 help='Inference-only PEFT LoRA output row chunk. Reduces peak activation without changing cache semantics.')
parser.add_argument('--persistent-lora-inference-bf16',action='store_true',
 help='Inference only: cast loaded LoRA A/B to BF16 so PEFT does not promote the giant qkv result to FP32.')
parser.add_argument('--persistent-start-update',type=int,default=0)
parser.add_argument('--persistent-train-updates',type=int,default=0,
 help='Run bounded causal-adaptation LoRA updates after the persistent-cache fixtures.')
parser.add_argument('--persistent-switch-train',action='store_true',
 help='Train a separate U020-derived adapter on real continuation switch boundaries using the deployed dual-bank graph.')
parser.add_argument('--persistent-fsm-transition-train',action='store_true',
 help='Train a U020-derived adapter only on transition-to-completed first/post blocks using the deployed flat FSM graph.')
parser.add_argument('--fp8-mode',choices=['none','w8a16','w8a8-calibrated','w8a8-dynamic'],default='none')
parser.add_argument('--online-max-restarts-per-chunk',type=int,default=4)
parser.add_argument('--online-encoder-resident',action='store_true',
 help='Keep the real H3 text encoder on GPU between prompt events; never overlap its kernels with DiT.')
parser.add_argument('--online-async-cpu-encoder',action='store_true',
 help='Keep the real H3 text encoder on CPU in a background thread so raw text encoding never pauses DiT generation.')
parser.add_argument('--online-control-bank',action='store_true',
 help='Use the audited pre-encoded H3 raise/lower/cup conditions as a low-latency Director action bank.')
parser.add_argument('--online-recache-recent',action='store_true',
 help='After a prompt switch, preserve the immutable first-scene sink and recompute only the latest committed media KV under the new prompt.')
parser.add_argument('--online-latent-motion-anchor',action='store_true',
 help='Softly align the first two new video latent rows to a clamped motion extrapolation of published history.')
parser.add_argument('--online-motion-anchor-strength',type=float,choices=[.2,.4,.6],default=.2,
 help='Maximum clean-end blend for the first unpublished boundary latent; the second uses one quarter of this value.')
parser.add_argument('--online-prompt-anchor-video-tokens',type=int,choices=[0,256,720],default=0,
 help='Retain a sparse immutable media-KV anchor from the first committed block of the latest prompt.')
parser.add_argument('--online-media-stream',action='store_true',
 help='Decode each committed AV block with the audited causal VAEs and append fMP4 fragments immediately.')
parser.add_argument('--online-dual-bank',action='store_true',
 help='Encode immutable scene and replaceable action text separately, then enforce three-way cached attention visibility in one DiT forward.')
parser.add_argument('--online-fsm-autocomplete',action='store_true',
 help='Pre-encode a completed-state condition with each external action and activate it after the first affected chunk commits, without another DiT forward or history rewrite.')
parser.add_argument('--online-fsm-step-bridge',action='store_true',
 help='For the first completed-state block, use transition text on NFE 0-1 and completed text on NFE 2-3; the clean commit uses completed text.')
parser.add_argument('--online-ready-delay-seconds',type=float,default=0.,
 help='Optional bounded delay after publishing raw-events.jsonl, for controlled external injection.')
parser.add_argument('--out',required=True);args=parser.parse_args()
import resource

out_name = Path(args.out)
if out_name.name != args.out or args.out in {'.', '..'}:
 parser.error('--out must be a single directory name')
OUT=ROOT/'outputs'/out_name;OUT.mkdir(parents=True,exist_ok=False)
(OUT/'runner.py').write_bytes(Path(__file__).read_bytes())
if args.mode=='compact-diagnostic':
 for helper in ['compact_b_inference.py','attention_dependency_plan.py','text_condition_diagnostics.py']:
  (OUT/helper).write_bytes((ROOT/helper).read_bytes())
START=time.perf_counter();REPORT={'status':'running','mode':args.mode,'events':[],
 'experiment_id':'E004-COMPACT-JUMP',
 'source_commit':'5a71a3cb0588ce2a9696ac23af6c78ac3f9929f3',
 'runner_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
def save():
 REPORT['wall_seconds']=time.perf_counter()-START
 REPORT['process_peak_rss_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
 (OUT/'result.json').write_text(json.dumps(REPORT,indent=2,default=str))
def event(name,**kw):
 d={'event':name,'seconds':time.perf_counter()-START,**kw};REPORT['events'].append(d);print(json.dumps(d),flush=True);save()

import torch
from safetensors import safe_open
from projects.minimax_h3.modeling.transformer.config import MiniMaxH3DiTArchConfig,MiniMaxH3DiTConfig
from projects.minimax_h3.modeling.transformer.causal_model import CausalMiniMaxH3DiTModel
from projects.minimax_h3.modeling.transformer.model import _Linear,MINIMAX_H3_FP32_PARAM_NAMES,MINIMAX_H3_FP32_BUFFER_NAMES
from projects.minimax_h3.modeling.transformer.x0_model import MiniMaxH3X0Model
from projects.minimax_h3.meta_models.causal_minimax_h3_tf import CausalMiniMaxH3TF
from projects.minimax_h3.data.causal_text_only import CausalTextOnlyT2AVDataset
from projects.minimax_h3.modeling.tokenizer import MiniMaxH3Tokenizer
from projects.minimax_h3.modeling.time_request import minimax_h3_audio_latent_t,minimax_h3_video_latent_t
from peft import LoraConfig,get_peft_model
from projects.minimax_h3.modeling.lora import MiniMaxH3LoraLinear

_ORIGINAL_LINEAR_FORWARD=_Linear.forward

def _fp8_linear_forward(self,x):
 if not hasattr(self,'weight_fp8'):return _ORIGINAL_LINEAR_FORWARD(self,x)
 original_shape=x.shape;flat=x.reshape(-1,original_shape[-1])
 if self.fp8_mode=='w8a16':
  weight=self.weight_fp8.to(flat.dtype)*self.weight_scale
  output=torch.nn.functional.linear(flat,weight,self.bias)
 else:
  if self.fp8_mode=='w8a8-dynamic':
   activation_scale=(flat.float().abs().amax()/448.).clamp_min(1e-12)
  elif not bool(torch.isfinite(self.activation_scale)):
   # One-time inference calibration.  A margin protects later denoise steps
   # and prompt changes without paying amax on every call.
   self.activation_scale.copy_((flat.float().abs().amax()*1.25/448.).clamp_min(1e-12))
   activation_scale=self.activation_scale
  else:activation_scale=self.activation_scale
  q=(flat/activation_scale).to(torch.float8_e4m3fn)
  output=torch._scaled_mm(q,self.weight_fp8.t(),scale_a=activation_scale,
   scale_b=self.weight_scale,out_dtype=torch.bfloat16,use_fast_accum=True)
  if self.bias is not None:output=output+self.bias
 return output.reshape(*original_shape[:-1],output.shape[-1]),None

def apply_fp8(model,mode):
 assert mode in ['w8a16','w8a8-calibrated','w8a8-dynamic']
 pattern=re.compile(r'^blocks\.\d+\.(attn\.(qkv_proj|out_proj)|mlp\.(fc1|fc2))$')
 rows=[]
 for name,module in list(model.named_modules()):
  if not pattern.match(name):continue
  assert type(module) is _Linear and hasattr(module,'weight')
  weight=module.weight.detach();scale=(weight.float().abs().amax()/448.).clamp_min(1e-12)
  quantized=(weight/scale).to(torch.float8_e4m3fn)
  original_bytes=weight.numel()*weight.element_size();quantized_bytes=quantized.numel()
  del module._parameters['weight']
  module.register_buffer('weight_fp8',quantized)
  module.register_buffer('weight_scale',scale.float())
  module.register_buffer('activation_scale',torch.full((),float('nan'),device=quantized.device))
  module.fp8_mode=mode;module.forward=_fp8_linear_forward.__get__(module,type(module))
  rows.append({'name':name,'shape':list(quantized.shape),'bf16_bytes':original_bytes,'fp8_bytes':quantized_bytes,
   'weight_scale':float(scale)})
  del weight,quantized
 assert len(rows)==200,len(rows)
 gc.collect();torch.cuda.empty_cache()
 REPORT['fp8']={'mode':mode,'modules':len(rows),'bf16_weight_bytes':sum(x['bf16_bytes'] for x in rows),
  'fp8_weight_bytes':sum(x['fp8_bytes'] for x in rows),'scope':'50 main blocks qkv/out/fc1/fc2 only',
  'activation_policy':('one-time per-layer tensor scale with 1.25x range margin' if mode=='w8a8-calibrated' else
   'dynamic per-call tensor scale' if mode=='w8a8-dynamic' else 'BF16 activation; FP8 weight dequantized for linear'),
  'sensitive_islands':'norm/RoPE/patch/time/final heads and VAE unchanged','rows':rows}
 event('fp8_weights_installed',mode=mode,modules=len(rows),gpu_allocated=torch.cuda.memory_allocated())

BASE=ROOT/'models/minimax_h3_fl2va_bf16.safetensors'
TURBO=ROOT/'models/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors'
def header_check():
 with torch.device('meta'):
  model=CausalMiniMaxH3DiTModel(MiniMaxH3DiTConfig(),{})
 native=model.state_dict()
 with safe_open(str(BASE),framework='pt',device='cpu') as f:
  keys=set(f.keys());missing=sorted(set(native)-keys);extra=sorted(keys-set(native))
  mismatch={k:[list(native[k].shape),f.get_slice(k).get_shape()] for k in keys & set(native) if list(native[k].shape)!=f.get_slice(k).get_shape()}
  fp32={k:str(native[k].dtype) for k in MINIMAX_H3_FP32_PARAM_NAMES|MINIMAX_H3_FP32_BUFFER_NAMES}
 with safe_open(str(TURBO),framework='pt',device='cpu') as f:
  names=sorted(k[:-len('.lora_A.weight')] for k in f.keys() if k.endswith('.lora_A.weight'))
  patches=[]
  for n in names:
   key=n.removeprefix('diffusion_model.')+'.weight'
   ash=f.get_slice(n+'.lora_A.weight').get_shape();bsh=f.get_slice(n+'.lora_B.weight').get_shape()
   assert key in native and list(native[key].shape)==[bsh[0],ash[1]] and ash[0]==bsh[1]
   patches.append({'key':key,'rank':ash[0],'alpha':float(f.get_tensor(n+'.alpha'))})
 REPORT['header']={'native_tensors':len(native),'missing':missing,'unexpected':extra,'shape_mismatch':mismatch,'fp32_islands':fp32,
  'turbo_patches':patches,'qkv_layout':'Both Comfy converted checkpoint and native forward use [q_all,k_all,v_all]; do NOT use raw-release grouped-head reorder.'}
 assert not missing and not extra and not mismatch
 assert len(patches)==208
 event('strict_meta_header_passed',tensors=len(native),turbo_patches=len(patches))
 del model,native;gc.collect()

def audio_roundtrip():
 x=torch.arange(1*32*2*37).reshape(1,32,2,37).float();x[:,:,1,:]+=10000
 native=x[0].transpose(0,1).contiguous()
 assert torch.equal(native.transpose(0,1).unsqueeze(0),x)
 assert torch.equal(native[0],x[0,:,0]) and torch.equal(native[1],x[0,:,1])
 REPORT['audio_contract']={'comfy':[1,32,2,37],'native':[2,32,37],'roundtrip_exact':True,'different_stereo_sentinel':True}

_DUAL_BANK_SPLITS={}
_ACTIVE_DUAL_BANK_SPLIT=None

def inputs_for_record(height,width,frames,record,case,text_segments=None):
 embedding=record['positive'][0][0][0];tags=record['positive'][0][1]['minimax_token_tags']
 pack=CausalTextOnlyT2AVDataset.__new__(CausalTextOnlyT2AVDataset)
 if text_segments is None:
  pack.tokenizer=MiniMaxH3Tokenizer(str(ROOT/'ComfyUI/comfy/text_encoders/qwen25_tokenizer'))
 else:
  # _pack_sample only consumes the token count.  Separately encoded banks each
  # carry their own Qwen wrapper tokens, so no ordinary concatenated string has
  # the same row count.  Supplying that exact count keeps all media offsets and
  # row positions honest without fabricating token IDs used by the DiT.
  class ExactLengthTokenizer:
   def encode(self,unused_prompt):
    length=sum(int(x) for x in text_segments)
    return torch.zeros(length,dtype=torch.long),length
  pack.tokenizer=ExactLengthTokenizer()
 pack.latent_t=minimax_h3_video_latent_t(frames);pack.latent_h=height//16;pack.latent_w=width//16
 pack.audio_t=minimax_h3_audio_latent_t(frames/24);pack.latent_shape=(24,pack.latent_t,pack.latent_h,pack.latent_w)
 pack.audio_shape=(2,32,pack.audio_t);pack.sink=1;pack.window_size=2
 pack.prompt=record['prompt'];pack.case=case
 sample=pack._pack_sample(prompt=record['prompt'])
 assert sample['text_lens']==embedding.shape[0]==tags.numel() and bool((tags==1).all())
 meta=CausalMiniMaxH3TF.__new__(CausalMiniMaxH3TF);meta.audio_loss_weight=1.;meta.chunk_wise_weighting=None
 inputs=meta._build_inputs({k:[v] for k,v in sample.items()},[embedding])
 assert len(inputs.layouts[0].chunks)>=2 and inputs.layouts[0].chunks[0].clean_start is not None
 if text_segments is not None:
  scene_rows,action_rows=map(int,text_segments)
  assert scene_rows>0 and 0<=action_rows<=96 and scene_rows+action_rows==inputs.text_lens[0]
  _DUAL_BANK_SPLITS[id(inputs)]=(scene_rows,action_rows)
 return meta,inputs,pack

def inputs_for(height,width,frames=22,case='raise'):
 record=torch.load(ROOT/'outputs/conditioning.pt',map_location='cpu',weights_only=False)[case]
 return inputs_for_record(height,width,frames,record,case)

def combine_bank_record(scene_prompt,scene_positive,action_text,action_positive):
 scene_embed=scene_positive[0][0][0];scene_tags=scene_positive[0][1]['minimax_token_tags']
 if action_positive is None:
  action_embed=scene_embed.new_empty((0,scene_embed.shape[-1]));action_tags=scene_tags.new_empty((0,))
 else:
  action_embed=action_positive[0][0][0];action_tags=action_positive[0][1]['minimax_token_tags']
 assert scene_embed.shape[0]==scene_tags.numel() and action_embed.shape[0]==action_tags.numel()<=96
 metadata=dict(scene_positive[0][1]);metadata['minimax_token_tags']=torch.cat([scene_tags,action_tags])
 record={'prompt':scene_prompt+(' '+action_text if action_text else ''),
  'positive':[[torch.cat([scene_embed,action_embed],dim=0).unsqueeze(0),metadata]]}
 return record,(int(scene_embed.shape[0]),int(action_embed.shape[0]))

def attach(model,layers,rank=16):
 targets=[f'blocks.{i}.attn.{suffix}' for i in range(layers) for suffix in ['qkv_proj','out_proj']]
 model.requires_grad_(False)
 cfg=LoraConfig(r=rank,lora_alpha=rank,lora_dropout=0.,target_modules=r'^blocks\.\d+\.attn\.(qkv_proj|out_proj)$')
 cfg._register_custom_module({_Linear:MiniMaxH3LoraLinear})
 model=get_peft_model(model,cfg)
 names=[]
 for n,p in model.named_parameters():
  if p.requires_grad:
   assert 'lora_A.' in n or 'lora_B.' in n;p.data=p.data.float();names.append((n,p.numel()))
 assert len(names)==layers*4,names
 return model,names

def install_chunked_lora_inference(model,row_chunk):
 """Bound the huge qkv LoRA B output while retaining dynamic-LoRA arithmetic.

 The stock PEFT path materializes B(A(x)) for every packed row at once.  H3's
 qkv output is 21,504-wide, so that temporary is the last few hundred MiB that
 prevents the already-quantized Qwen encoder from co-residing on a 96 GiB GPU.
 This inference-only path adds the same adapter output to the BF16 base result
 in row slices; it does not alter attention, KV, text, or committed history.
 """
 import types
 assert row_chunk>0
 modules=[]
 def forward(self,x,*fargs,**kwargs):
  self._check_forward_args(x,*fargs,**kwargs)
  assert kwargs.pop('adapter_names',None) is None
  if self.disable_adapters:
   assert not self.merged
   return self.base_layer(x,*fargs,**kwargs)
  if self.merged:return self.base_layer(x,*fargs,**kwargs)
  result,bias=self.base_layer(x,*fargs,**kwargs)
  result_dtype=result.dtype
  flat_x=x.reshape(-1,x.shape[-1]);flat_result=result.reshape(-1,result.shape[-1])
  for active_adapter in self.active_adapters:
   if active_adapter not in self.lora_A:continue
   assert active_adapter not in self.lora_variant
   lora_A=self.lora_A[active_adapter];lora_B=self.lora_B[active_adapter]
   dropout=self.lora_dropout[active_adapter];scaling=self.scaling[active_adapter]
   for start in range(0,flat_x.shape[0],row_chunk):
    stop=min(start+row_chunk,flat_x.shape[0])
    chunk=self._cast_input_dtype(flat_x[start:stop],lora_A.weight.dtype)
    delta=lora_B(lora_A(dropout(chunk)))*scaling
    flat_result[start:stop].copy_((flat_result[start:stop]+delta).to(result_dtype))
  return result,bias
 for name,module in model.named_modules():
  if isinstance(module,MiniMaxH3LoraLinear):
   module.forward=types.MethodType(forward,module);modules.append(name)
 assert len(modules)==100,len(modules)
 REPORT['chunked_lora_inference']={'row_chunk':row_chunk,'modules':len(modules),
  'scope':'50 blocks qkv/out; dynamic adapter retained; output accumulated into BF16 base result by packed-row slices'}
 event('chunked_lora_inference_installed',row_chunk=row_chunk,modules=len(modules),gpu_allocated=torch.cuda.memory_allocated())

def packed(meta,inputs,model,v,a,epsv,epsa,tv,ta,contextv=None,contexta=None,context_eps=None):
 # x_t = (1-sigma)x0 + sigma eps, with a shared underlying noise-level draw
 layout=inputs.layouts[0]
 noisyv=torch.cat([(1-t)*v[:,c.video_start:c.video_stop]+t*epsv[:,c.video_start:c.video_stop] for c,t in zip(layout.chunks,tv)],dim=1)
 noisya=torch.cat([(1-t)*a[:,:,c.audio_start:c.audio_stop]+t*epsa[:,:,c.audio_start:c.audio_stop] for c,t in zip(layout.chunks,ta)],dim=2)
 cev,cea=(epsv,epsa) if context_eps is None else context_eps
 return meta._causal_packed_forward(model,inputs,video_xts=[noisyv],audio_xts=[noisya],
  video_context=[v if contextv is None else contextv],audio_context=[a if contexta is None else contexta],
  video_eps=[cev],audio_eps=[cea],video_timesteps=[tv],audio_timesteps=[ta])

def tiny():
 torch.manual_seed(0);torch.cuda.manual_seed_all(0)
 arch=MiniMaxH3DiTArchConfig(num_layers=2,token_refiner_num_layers=1,hidden_size=128,num_attention_heads=1,
  attention_head_dim=128,ffn_hidden_size=256,time_embed_hidden_size=128,time_embed_dim=64,
  adaln_out_features=18*128,final_adaln_out_features=2*128)
 model=CausalMiniMaxH3DiTModel(MiniMaxH3DiTConfig(arch_config=arch),{})
 with torch.no_grad():
  for n,p in model.named_parameters():
   if p.ndim==1:p.fill_(1 if 'norm' in n and n.endswith('weight') else 0)
   else:p.normal_(0,.02)
 model.post_load_weights();model=model.cuda();model.set_gradient_checkpointing(True,gc_step=1)
 model,names=attach(model,2);wrapped=MiniMaxH3X0Model(model)
 meta,inputs,pack=inputs_for(64,64,39)
 v=torch.randn(pack.latent_shape,device='cuda');a=torch.randn(pack.audio_shape,device='cuda')
 ev=torch.randn_like(v);ea=torch.randn_like(a);u=torch.tensor([.3,.5,.7],device='cuda')
 tv=6*u/(1+5*u);ta=3*u/(1+2*u)
 out=packed(meta,inputs,wrapped,v,a,ev,ea,tv,ta)
 loss=sum((p[0].float()-t).square().mean() for p,t in zip(out,[v,a]))
 before={n:p.detach().clone() for n,p in model.named_parameters() if p.requires_grad}
 loss.backward();grads={n:float(p.grad.float().norm()) if p.grad is not None else None for n,p in model.named_parameters() if p.requires_grad}
 assert all(g is not None and __import__('math').isfinite(g) for g in grads.values())
 assert any(g>0 for n,g in grads.items() if 'lora_B.' in n)
 opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-5,weight_decay=0,foreach=False)
 opt.step();changes={n:float((p-before[n]).abs().max()) for n,p in model.named_parameters() if p.requires_grad}
 assert any(x>0 for x in changes.values())
 # Test own/future CLEAN context isolation, leaving all noisy inputs unchanged.
 with torch.no_grad():
  baseline=packed(meta,inputs,wrapped,v,a,ev,ea,tv,ta)
  cv=v.clone();ca=a.clone();cv[:,:10]+=7;ca[:,:,:inputs.layouts[0].chunks[1].audio_stop]+=9
  altered=packed(meta,inputs,wrapped,v,a,ev,ea,tv,ta,cv,ca)
  c=inputs.layouts[0].chunks[0]
  errv=float((baseline[0][0][:,c.video_start:c.video_stop]-altered[0][0][:,c.video_start:c.video_stop]).abs().max())
  erra=float((baseline[1][0][:,:,c.audio_start:c.audio_stop]-altered[1][0][:,:,c.audio_start:c.audio_stop]).abs().max())
  assert errv==0 and erra==0,(errv,erra)
  c1=inputs.layouts[0].chunks[1]
  cv=v.clone();ca=a.clone();cv[:,c1.video_start:]+=7;ca[:,:,c1.audio_start:]+=9
  middle=packed(meta,inputs,wrapped,v,a,ev,ea,tv,ta,cv,ca)
  midv=float((baseline[0][0][:,c1.video_start:c1.video_stop]-middle[0][0][:,c1.video_start:c1.video_stop]).abs().max())
  mida=float((baseline[1][0][:,:,c1.audio_start:c1.audio_stop]-middle[1][0][:,:,c1.audio_start:c1.audio_stop]).abs().max())
  assert midv==0 and mida==0,(midv,mida)
  cv=v.clone();ca=a.clone();cv[:,:c.video_stop]+=7;ca[:,:,:c.audio_stop]+=9
  history=packed(meta,inputs,wrapped,v,a,ev,ea,tv,ta,cv,ca)
  historyv=float((baseline[0][0][:,c1.video_start:c1.video_stop]-history[0][0][:,c1.video_start:c1.video_stop]).abs().max())
  historya=float((baseline[1][0][:,:,c1.audio_start:c1.audio_stop]-history[1][0][:,:,c1.audio_start:c1.audio_stop]).abs().max())
  assert historyv>0 and historya>0,(historyv,historya)
 REPORT['tiny']={'passed':True,'loss':float(loss),'grad_norms':grads,'max_updates':changes,
  'own_future_clean_isolation_max_abs':[errv,erra],'middle_own_future_isolation_max_abs':[midv,mida],
  'legal_history_perturbation_max_abs':[historyv,historya],
  'chunks':len(inputs.layouts[0].chunks),'physical_rows':inputs.sample_lens}
 event('tiny_backward_update_and_clean_isolation_passed',loss=float(loss))
 del opt,model,wrapped,out,baseline,altered,before,loss;gc.collect();torch.cuda.empty_cache()

def one_step():
 import threading
 preflight=json.loads((ROOT/'outputs/native-preflight03/result.json').read_text())
 assert preflight['status']=='complete' and preflight['tiny']['passed']
 REPORT['preflight_reference']='outputs/native-preflight03/result.json'
 torch.manual_seed(0);torch.cuda.manual_seed_all(0)
 monitor_stop=threading.Event();memory={'cgroup_peak_observed_bytes':0}
 def monitor():
  while not monitor_stop.wait(.1):
   try:memory['cgroup_peak_observed_bytes']=max(memory['cgroup_peak_observed_bytes'],int(Path('/sys/fs/cgroup/memory.current').read_text()))
   except OSError:pass
 threading.Thread(target=monitor,daemon=True).start()
 sys.path.append(str(ROOT/'ComfyUI'))
 from comfy.weight_adapter.lora import LoRAAdapter
 import comfy.model_management as mm
 temp_dtype=mm.lora_compute_dtype(torch.device('cuda:0'))
 assert temp_dtype==torch.float16,temp_dtype
 REPORT['merge_contract']={'delta_compute':'FP32 CPU B@A','base_temporary':str(temp_dtype),
  'addition':'delta cast to FP16, add to FP16 base, cast to native target dtype',
  'qkv_reordering':False,'reference_checks':[]}
 persistent_state=None
 if args.persistent_merge_adapter:
  assert args.persistent_load_adapter and args.fp8_mode=='none'
  persistent_state=torch.load(ROOT/args.persistent_load_adapter,map_location='cpu',weights_only=True)
  assert len(persistent_state)==200,len(persistent_state)
  REPORT['persistent_merge_contract']={
   'path':str(ROOT/args.persistent_load_adapter),'tensors':len(persistent_state),
   'delta_compute':'FP32 CPU B@A','scale':1.0,
   'addition':'delta cast to FP16, add to FP16 already-Turbo-merged base, cast to native dtype',
   'peft_modules_retained':False}
 with torch.device('meta'):model=CausalMiniMaxH3DiTModel(MiniMaxH3DiTConfig(),{})
 target=model.state_dict();loaded={};patches=0
 merge_started=time.perf_counter()
 persistent_patches=0
 with safe_open(str(BASE),framework='pt',device='cpu') as bf,safe_open(str(TURBO),framework='pt',device='cpu') as lf:
  for i,(key,expected) in enumerate(target.items()):
   w=bf.get_tensor(key);dtype=expected.dtype;n='diffusion_model.'+key.removesuffix('.weight')
   if key.endswith('.weight') and n+'.lora_A.weight' in lf.keys():
    aa=lf.get_tensor(n+'.lora_A.weight');bb=lf.get_tensor(n+'.lora_B.weight');alpha=float(lf.get_tensor(n+'.alpha'))
    delta=(bb.float()@aa.float())*(alpha/aa.shape[0])
    merged=w.to(temp_dtype,copy=True);merged.add_(delta.to(temp_dtype));merged=merged.to(dtype)
    if key in ['blocks.0.attn.qkv_proj.weight','blocks.0.attn.out_proj.weight','time_embedder.proj_in.weight']:
     adapter=LoRAAdapter(set(),(bb,aa,alpha,None,None,None))
     ref=adapter.calculate_weight(w.to(temp_dtype,copy=True),n+'.weight',1.,1.,None,lambda x:x).to(dtype)
     assert torch.equal(merged,ref),key
     REPORT['merge_contract']['reference_checks'].append({'key':key,'cpu_comfy_exact':True,'max_abs':0.,'finite':bool(torch.isfinite(merged).all()),'gpu_bitwise_equivalence_tested':False})
     del ref,adapter
    assert bool(torch.isfinite(merged).all()),key
    w=merged;patches+=1;del delta,aa,bb,merged
   if persistent_state is not None and key.endswith('.weight'):
    prefix='base_model.model.'+key.removesuffix('.weight')
    akey=prefix+'.lora_A.default.weight';bkey=prefix+'.lora_B.default.weight'
    if akey in persistent_state:
     assert bkey in persistent_state
     aa=persistent_state[akey];bb=persistent_state[bkey]
     delta=bb.float()@aa.float()
     merged=w.to(temp_dtype,copy=True);merged.add_(delta.to(temp_dtype));merged=merged.to(dtype)
     assert bool(torch.isfinite(merged).all()),key
     w=merged;persistent_patches+=1;del delta,aa,bb,merged
   loaded[key]=w.to(device='cuda',dtype=dtype,non_blocking=False)
   del w
   if i%40==0:event('streaming_weight_materialization',index=i,total=len(target),merged=patches,gpu_allocated=torch.cuda.memory_allocated(),**memory)
  result=model.load_state_dict(loaded,strict=True,assign=True)
  assert not result.missing_keys and not result.unexpected_keys and patches==208
  if persistent_state is not None:assert persistent_patches==100,persistent_patches
 del loaded,target;gc.collect();model.post_load_weights()
 REPORT['materialization_seconds']=time.perf_counter()-merge_started
 model.set_gradient_checkpointing(True,gc_step=1)
 if args.fp8_mode=='none' and not args.persistent_merge_adapter:
  model,names=attach(model,50);assert sum(n for _,n in names)==31539200
  REPORT['trainable_names_counts']=names;REPORT['trainable_parameters']=sum(n for _,n in names)
 else:
  model.requires_grad_(False);names=[];REPORT['trainable_names_counts']=[];REPORT['trainable_parameters']=0
  if args.fp8_mode!='none':apply_fp8(model,args.fp8_mode)
 if args.persistent_load_adapter and not args.persistent_merge_adapter:
  assert args.fp8_mode=='none' and names
  adapter_path=ROOT/args.persistent_load_adapter
  state=torch.load(adapter_path,map_location='cpu',weights_only=True)
  trainable_by_name={n:p for n,p in model.named_parameters() if p.requires_grad}
  assert set(state)==set(trainable_by_name),(len(state),len(trainable_by_name))
  with torch.no_grad():
   for n,p in trainable_by_name.items():p.copy_(state[n].to(device=p.device,dtype=p.dtype))
  REPORT['loaded_adapter']={'path':str(adapter_path),'tensors':len(state)}
  event('persistent_adapter_loaded',path=str(adapter_path),tensors=len(state))
  if args.persistent_lora_inference_bf16:
   assert (args.mode=='persistent-online-diagnostic' and not args.persistent_train_updates and
    not args.persistent_switch_train and not args.persistent_fsm_transition_train)
   with torch.no_grad():
    for p in trainable_by_name.values():p.data=p.data.to(torch.bfloat16);p.requires_grad_(False)
   REPORT['lora_inference_dtype']={'dtype':'bfloat16','tensors':len(trainable_by_name),
    'purpose':'avoid FP32 promotion of qkv LoRA output in resident serving; requires numerical and visual gate'}
   event('persistent_lora_inference_bf16',tensors=len(trainable_by_name),gpu_allocated=torch.cuda.memory_allocated())
  if args.persistent_lora_row_chunk:install_chunked_lora_inference(model,args.persistent_lora_row_chunk)
 elif args.persistent_merge_adapter:
  REPORT['loaded_adapter']={'path':str(ROOT/args.persistent_load_adapter),'tensors':len(persistent_state),'merged':True,'patches':persistent_patches}
  event('persistent_adapter_merged',path=str(ROOT/args.persistent_load_adapter),tensors=len(persistent_state),patches=persistent_patches,
   gpu_allocated=torch.cuda.memory_allocated(),gpu_reserved=torch.cuda.memory_reserved())
 wrapped=MiniMaxH3X0Model(model)
 if args.mode=='persistent-online-diagnostic':
  persistent_online_diagnostic(model,wrapped,memory)
  monitor_stop.set()
  return
 if args.mode=='persistent-cache-diagnostic':
  if args.persistent_fsm_transition_train:fsm_transition_train(model,wrapped,names,memory)
  elif args.persistent_switch_train:switch_boundary_train(model,wrapped,names,memory)
  elif args.persistent_train_updates:persistent_cache_train(model,wrapped,names,memory)
  else:persistent_cache_diagnostic(model,wrapped,memory)
  monitor_stop.set()
  return
 if args.mode=='compact-diagnostic':
  compact_diagnostic(model,wrapped,memory)
  monitor_stop.set()
  return
 if args.mode=='generalization-diagnostic':
  generalization_diagnostic(wrapped)
  monitor_stop.set()
  return
 if args.mode=='text-diagnostic':
  text_diagnostic(wrapped)
  monitor_stop.set()
  return
 if args.mode=='fit-diagnostic':
  diagnostic(model,wrapped,names,memory)
  monitor_stop.set()
  return
 meta,inputs,pack=inputs_for(768,1344,22)
 import comfy.nested_tensor
 latent_path=ROOT/'outputs/turbo4-768-v10-probe01/warmup/latent.pt'
 payload=torch.load(latent_path,map_location='cpu',weights_only=False)['samples'].tensors
 original_v,original_a=payload
 assert list(original_v.shape[:2])==[1,24] and list(original_a.shape[:3])==[1,32,2]
 v=original_v[0,:,:pack.latent_t].contiguous().cuda()
 a=original_a[0,:,:,:pack.audio_t].transpose(0,1).contiguous().cuda()
 assert tuple(v.shape)==pack.latent_shape and tuple(a.shape)==pack.audio_shape
 assert bool(torch.isfinite(v).all()) and bool(torch.isfinite(a).all())
 REPORT['cached_target']={'source':str(latent_path),'original_shapes':[list(z.shape) for z in payload],
  'normalized':True,'crop':'video temporal prefix; audio prefix then [C,2,T] -> [2,C,T]',
  'video_shape':list(v.shape),'audio_shape':list(a.shape),'frames':22,'width':1344,'height':768,
  'chunks':[dict(video=[c.video_start,c.video_stop],audio=[c.audio_start,c.audio_stop],clean_start=c.clean_start) for c in inputs.layouts[0].chunks],
  'physical_rows':inputs.sample_lens,'text_len':inputs.text_lens}
 del payload,original_v,original_a;gc.collect()
 ev=torch.randn_like(v);ea=torch.randn_like(a);context_eps=(torch.randn_like(v),torch.randn_like(a))
 REPORT['context_noise']='independent draws from x_t noising epsilon; native clean augmentation contract'
 # Uniform underlying noise-level draw, shifted jointly for video/audio.
 u=torch.rand(len(inputs.layouts[0].chunks),device='cuda',dtype=torch.float32).clamp(.01,.99)
 tv=6*u/(1+5*u);ta=3*u/(1+2*u)
 REPORT['sigmas']={'underlying':u.tolist(),'video':tv.tolist(),'audio':ta.tolist()}
 trainable=[p for p in model.parameters() if p.requires_grad]
 before={n:p.detach().clone() for n,p in model.named_parameters() if p.requires_grad}
 frozen={n:(p._version,p.detach().flatten()[[0,-1]].cpu().clone()) for n,p in model.named_parameters() if not p.requires_grad}
 optimizer=torch.optim.AdamW(trainable,lr=1e-5,betas=(.9,.999),weight_decay=0.,foreach=False)
 torch.cuda.synchronize();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
 event('one_step_ready',gpu_allocated=torch.cuda.memory_allocated(),gpu_reserved=torch.cuda.memory_reserved(),**memory)
 t=time.perf_counter();pred=packed(meta,inputs,wrapped,v,a,ev,ea,tv,ta,context_eps=context_eps)
 vl=(pred[0][0].float()-v.float()).square().mean();al=(pred[1][0].float()-a.float()).square().mean();loss=vl+al
 assert bool(torch.isfinite(loss));torch.cuda.synchronize()
 REPORT['forward_seconds']=time.perf_counter()-t
 REPORT['losses']={'video_x0_mse':float(vl.detach()),'audio_x0_mse':float(al.detach()),'sum':float(loss.detach())}
 event('forward_complete',losses=REPORT['losses'],gpu_peak_allocated=torch.cuda.max_memory_allocated(),**memory)
 t=time.perf_counter();loss.backward();torch.cuda.synchronize();REPORT['backward_seconds']=time.perf_counter()-t
 grads={n:float(p.grad.float().norm()) if p.grad is not None else None for n,p in model.named_parameters() if p.requires_grad}
 assert all(g is not None and __import__('math').isfinite(g) for g in grads.values())
 assert any(g>0 for n,g in grads.items() if 'lora_B.' in n)
 REPORT['grad_norms']=grads;event('backward_complete',gpu_peak_allocated=torch.cuda.max_memory_allocated(),**memory)
 t=time.perf_counter();torch.nn.utils.clip_grad_norm_(trainable,1.);optimizer.step();torch.cuda.synchronize();REPORT['optimizer_seconds']=time.perf_counter()-t
 changes={n:float((p.detach()-before[n]).abs().max()) for n,p in model.named_parameters() if p.requires_grad}
 assert any(x>0 for x in changes.values());REPORT['max_updates']=changes
 for n,p in model.named_parameters():
  if n in frozen:
   version,ends=frozen[n];assert p._version==version and torch.equal(p.detach().flatten()[[0,-1]].cpu(),ends),n
 REPORT['frozen_guard']={'all_requires_grad_false':True,'optimizer_excludes_base':True,'version_counters_unchanged':True,
  'all_tensor_endpoints_exact':True,'full_bitwise_hash_checked':False}
 REPORT['gpu_peak_allocated_bytes']=torch.cuda.max_memory_allocated();REPORT['gpu_peak_reserved_bytes']=torch.cuda.max_memory_reserved()
 REPORT.update(memory);REPORT['quality_claim']=False
 torch.save({n:p.detach().cpu() for n,p in model.named_parameters() if p.requires_grad},OUT/'adapter-after-step.pt')
 monitor_stop.set();event('one_optimizer_step_complete',gpu_peak_allocated=REPORT['gpu_peak_allocated_bytes'],**memory)

def reference_rollout(meta,inputs,wrapped,seed,label,policy=None,metadata=None):
 """Native packed reference, current noisy chunk + student-owned clean history.

 No teacher latent argument is accepted. Other noisy outputs are discarded. The
 mask isolates current queries from all future/own clean slots. This repeats a
 full packed forward for simplicity and is not a serving speed benchmark.
 """
 layout=inputs.layouts[0];generator=torch.Generator(device='cuda').manual_seed(seed)
 nv=torch.randn(layout.latent_shape,device='cuda',generator=generator)
 na=torch.randn(layout.audio_shape,device='cuda',generator=generator)
 cv=torch.randn(layout.latent_shape,device='cuda',generator=generator)
 ca=torch.randn(layout.audio_shape,device='cuda',generator=generator)
 hashes=[hashlib.sha256(z.cpu().numpy().tobytes()).hexdigest() for z in [nv,na,cv,ca]]
 hv=torch.zeros_like(nv);ha=torch.zeros_like(na)
 grids=[torch.tensor([s*(1-i/4)/(1+(s-1)*(1-i/4)) for i in range(4)]+[0.],device='cuda') for s in [6.,3.]]
 started=time.perf_counter();forward_times=[];forward_records=[]
 with torch.no_grad():
  for ci,c in enumerate(layout.chunks):
   vcur=nv[:,c.video_start:c.video_stop].clone();acur=na[:,:,c.audio_start:c.audio_stop].clone()
   for si in range(4):
    xv=torch.zeros_like(nv);xa=torch.zeros_like(na)
    xv[:,c.video_start:c.video_stop]=vcur;xa[:,:,c.audio_start:c.audio_stop]=acur
    tv=grids[0][si].expand(len(layout.chunks));ta=grids[1][si].expand(len(layout.chunks))
    torch.cuda.synchronize();t=time.perf_counter()
    def step_model(**kw):
     if policy is not None:kw=policy(kw,layout,ci,si,tv[0])
     return wrapped(**kw)
    pred=meta._causal_packed_forward(step_model,inputs,video_xts=[xv],audio_xts=[xa],video_context=[hv],audio_context=[ha],
     video_eps=[cv],audio_eps=[ca],video_timesteps=[tv],audio_timesteps=[ta])
    pv=pred[0][0][:,c.video_start:c.video_stop];pa=pred[1][0][:,:,c.audio_start:c.audio_stop]
    vcur=vcur+(grids[0][si]-grids[0][si+1])*(pv-vcur)/grids[0][si]
    acur=acur+(grids[1][si]-grids[1][si+1])*(pa-acur)/grids[1][si]
    assert bool(torch.isfinite(vcur).all()) and bool(torch.isfinite(acur).all())
    torch.cuda.synchronize();duration=time.perf_counter()-t;forward_times.append(duration)
    forward_records.append({'chunk':ci,'step':si,'seconds':duration,'original_packed_rows':inputs.sample_lens[0]})
    del pred,pv,pa,xv,xa
   if ci>0 and (args.latent_boundary_carry or args.latent_appearance_anchor>0):
    raw=vcur.clone()
    if args.latent_appearance_anchor>0:
     anchor=layout.chunks[0]
     reference=hv[:,anchor.video_start:anchor.video_stop]
     ref_mean=reference.float().mean(dim=(1,2,3),keepdim=True)
     cur_mean=vcur.float().mean(dim=(1,2,3),keepdim=True)
     vcur=(vcur.float()+args.latent_appearance_anchor*(ref_mean-cur_mean)).to(vcur.dtype)
    if args.latent_boundary_carry:
     previous=hv[:,c.video_start-1:c.video_start]
     vcur[:,:1]=previous
     if vcur.shape[1]>1:vcur[:,1:2]=(0.25*previous.float()+0.75*vcur[:,1:2].float()).to(vcur.dtype)
    event('latent_continuity_applied',label=label,chunk=ci,
     boundary_carry=args.latent_boundary_carry,appearance_anchor=args.latent_appearance_anchor,
     mean_abs_adjustment=float((vcur.float()-raw.float()).abs().mean()))
   hv[:,c.video_start:c.video_stop]=vcur;ha[:,:,c.audio_start:c.audio_stop]=acur
   event('student_reference_chunk',label=label,chunk=ci,rollout_seconds=time.perf_counter()-started)
 payload={'video':hv.cpu(),'audio':ha.cpu(),'seed':seed,'initial_and_context_noise_sha256':hashes,
  'frames':int((metadata or {}).get('frames',39 if layout.latent_shape[1]==12 else 22)),'width':1344,'height':768,
  'steps':4,'video_shift':6.,'audio_shift':3.,'student_history_only':True,'text_len':inputs.text_lens[0]}
 payload.update(metadata or {})
 torch.save(payload,OUT/(label+'.pt'))
 row={'label':label,'seconds':time.perf_counter()-started,'forward_seconds':forward_times,'noise_sha256':hashes,
  'student_history_only':True,'deployment_speed_claim':False,'latent_file':label+'.pt',
  'forward_records':forward_records,'text_len':inputs.text_lens[0],'original_packed_rows':inputs.sample_lens[0]}
 row.update(metadata or {})
 REPORT.setdefault('rollouts',[]).append(row);save()
 return row

def scheduled_reference_rollout(meta,input_map,wrapped_map,seed,label,schedule,policy_map):
 """One resident latent stream whose future chunks consume a state prompt schedule."""
 first=next(iter(input_map.values()));base_layout=first.layouts[0]
 generator=torch.Generator(device='cuda').manual_seed(seed)
 nv=torch.randn(base_layout.latent_shape,device='cuda',generator=generator)
 na=torch.randn(base_layout.audio_shape,device='cuda',generator=generator)
 cv=torch.randn(base_layout.latent_shape,device='cuda',generator=generator)
 ca=torch.randn(base_layout.audio_shape,device='cuda',generator=generator)
 hashes=[hashlib.sha256(z.cpu().numpy().tobytes()).hexdigest() for z in [nv,na,cv,ca]]
 hv=torch.zeros_like(nv);ha=torch.zeros_like(na)
 grids=[torch.tensor([s*(1-i/4)/(1+(s-1)*(1-i/4)) for i in range(4)]+[0.],device='cuda') for s in [6.,3.]]
 started=time.perf_counter();forward_times=[];forward_records=[];commits=[]
 with torch.no_grad():
  for ci in range(len(base_layout.chunks)):
   case=schedule[min(ci,len(schedule)-1)];inputs=input_map[case];layout=inputs.layouts[0];c=layout.chunks[ci]
   assert (c.video_start,c.video_stop,c.audio_start,c.audio_stop)==tuple(getattr(base_layout.chunks[ci],x) for x in ['video_start','video_stop','audio_start','audio_stop'])
   prefix_video_hash=hashlib.sha256(hv[:,:c.video_start].cpu().numpy().tobytes()).hexdigest()
   prefix_audio_hash=hashlib.sha256(ha[:,:,:c.audio_start].cpu().numpy().tobytes()).hexdigest()
   vcur=nv[:,c.video_start:c.video_stop].clone();acur=na[:,:,c.audio_start:c.audio_stop].clone()
   for si in range(4):
    xv=torch.zeros_like(nv);xa=torch.zeros_like(na)
    xv[:,c.video_start:c.video_stop]=vcur;xa[:,:,c.audio_start:c.audio_stop]=acur
    tv=grids[0][si].expand(len(layout.chunks));ta=grids[1][si].expand(len(layout.chunks))
    torch.cuda.synchronize();t=time.perf_counter()
    def step_model(**kw):return wrapped_map[case](**policy_map[case](kw,layout,ci,si,tv[0]))
    pred=meta._causal_packed_forward(step_model,inputs,video_xts=[xv],audio_xts=[xa],video_context=[hv],audio_context=[ha],
     video_eps=[cv],audio_eps=[ca],video_timesteps=[tv],audio_timesteps=[ta])
    pv=pred[0][0][:,c.video_start:c.video_stop];pa=pred[1][0][:,:,c.audio_start:c.audio_stop]
    vcur=vcur+(grids[0][si]-grids[0][si+1])*(pv-vcur)/grids[0][si]
    acur=acur+(grids[1][si]-grids[1][si+1])*(pa-acur)/grids[1][si]
    torch.cuda.synchronize();duration=time.perf_counter()-t;forward_times.append(duration)
    forward_records.append({'chunk':ci,'step':si,'case':case,'seconds':duration,
     'original_packed_rows':inputs.sample_lens[0]})
    del pred,pv,pa,xv,xa
   hv[:,c.video_start:c.video_stop]=vcur;ha[:,:,c.audio_start:c.audio_stop]=acur
   unchanged=(prefix_video_hash==hashlib.sha256(hv[:,:c.video_start].cpu().numpy().tobytes()).hexdigest()
    and prefix_audio_hash==hashlib.sha256(ha[:,:,:c.audio_start].cpu().numpy().tobytes()).hexdigest())
   assert unchanged
   commit={'chunk':ci,'case':case,'history_unchanged':unchanged,'video_latent':[c.video_start,c.video_stop],
    'audio_latent':[c.audio_start,c.audio_stop],'completed_seconds':time.perf_counter()-started}
   commits.append(commit);event('scheduled_chunk_committed',label=label,**commit)
 payload={'video':hv.cpu(),'audio':ha.cpu(),'seed':seed,'initial_and_context_noise_sha256':hashes,
  'frames':args.frames,'width':1344,'height':768,'steps':4,'video_shift':6.,'audio_shift':3.,
  'student_history_only':True,'text_len':first.text_lens[0],'case':'scheduled','prompt_schedule':schedule,
  'commit_contracts':commits}
 torch.save(payload,OUT/(label+'.pt'))
 row={'label':label,'seconds':time.perf_counter()-started,'forward_seconds':forward_times,'noise_sha256':hashes,
  'student_history_only':True,'deployment_speed_claim':False,'latent_file':label+'.pt',
  'forward_records':forward_records,'text_len':first.text_lens[0],'prompt_schedule':schedule,'commits':commits}
 REPORT.setdefault('rollouts',[]).append(row);save();return row

def diagnostic(model,wrapped,names,memory):
 REPORT['limits']={'max_updates':20,'training_seconds':900,'single_teacher_sample':True,'generalization':'only one held-out noise seed, same prompt',
  'rollout':'native packed reference with student-generated history; not deployment speed',
  'loss_curve_boundary':'per-update noise levels vary; raw training loss is not a matched validation curve'}
 import inspect
 assert list(inspect.signature(reference_rollout).parameters)==['meta','inputs','wrapped','seed','label','policy','metadata']
 clean=torch.tensor([-2.,.5,3.]);noise=torch.tensor([.7,-1.,2.]);error=0.
 for shift in [6.,3.]:
  grid=[shift*(1-i/4)/(1+(shift-1)*(1-i/4)) for i in range(4)]+[0.]
  x=noise.clone()
  for s,nxt in zip(grid[:-1],grid[1:]):
   x=x+(s-nxt)*(clean-x)/s
   error=max(error,float((x-((1-nxt)*clean+nxt*noise)).abs().max()))
 assert error<2e-6
 REPORT['reference_rollout_contract']={'scalar_trajectory_max_abs':error,'teacher_tensor_argument':False,'direct_xt_no_double_noising':True}
 trainable=[p for p in model.parameters() if p.requires_grad]
 initial={n:p.detach().clone() for n,p in model.named_parameters() if p.requires_grad}
 frozen={n:(p._version,p.detach().flatten()[[0,-1]].cpu().clone()) for n,p in model.named_parameters() if not p.requires_grad}
 import comfy.nested_tensor
 teacher_path=ROOT/'outputs/turbo4-causal-negative01/dense39/latent.pt'
 raw=torch.load(teacher_path,map_location='cpu',weights_only=False)['samples'].tensors
 REPORT['teacher']={'path':str(teacher_path),'normalized':True,'source_frames':39,'video_shape':list(raw[0].shape),'audio_shape':list(raw[1].shape)}
 for frames in [39,22]:
  label=f'f{frames}'
  with torch.no_grad():
   for n,p in model.named_parameters():
    if p.requires_grad:p.copy_(initial[n]);p.grad=None
  torch.cuda.empty_cache()
  meta,inputs,pack=inputs_for(768,1344,frames)
  v=raw[0][0,:,:pack.latent_t].contiguous().cuda()
  a=raw[1][0,:,:,:pack.audio_t].transpose(0,1).contiguous().cuda()
  assert tuple(v.shape)==pack.latent_shape and tuple(a.shape)==pack.audio_shape
  baseline=reference_rollout(meta,inputs,wrapped,0,label+'-before-seed0')
  optimizer=torch.optim.AdamW(trainable,lr=1e-5,betas=(.9,.999),weight_decay=0.,foreach=False)
  rows=[];REPORT['training']=rows;REPORT['training_frames']=frames
  training_start=time.perf_counter()
  import signal
  def training_timeout(signum,frame):raise TimeoutError('Training section reached 900 seconds')
  previous_alarm=signal.signal(signal.SIGALRM,training_timeout);signal.alarm(900)
  try:
   for step in range(20):
    if time.perf_counter()-training_start>=840:break
    optimizer.zero_grad(set_to_none=True)
    ev=torch.randn_like(v);ea=torch.randn_like(a);context_eps=(torch.randn_like(v),torch.randn_like(a))
    u=torch.rand(len(inputs.layouts[0].chunks),device='cuda').clamp(.01,.99)
    tv=6*u/(1+5*u);ta=3*u/(1+2*u)
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
    pred=packed(meta,inputs,wrapped,v,a,ev,ea,tv,ta,context_eps=context_eps)
    vl=(pred[0][0].float()-v).square().mean();al=(pred[1][0].float()-a).square().mean();loss=vl+al
    assert bool(torch.isfinite(loss));torch.cuda.synchronize();fwd=time.perf_counter()-start
    t=time.perf_counter();loss.backward();torch.cuda.synchronize();bwd=time.perf_counter()-t
    norms=[float(p.grad.norm()) for p in trainable if p.grad is not None]
    assert len(norms)==len(trainable) and all(__import__('math').isfinite(g) for g in norms) and max(norms)>0
    t=time.perf_counter();gn=float(torch.nn.utils.clip_grad_norm_(trainable,1.));optimizer.step();torch.cuda.synchronize();opt=time.perf_counter()-t
    row={'update':step+1,'video_mse':float(vl.detach()),'audio_mse':float(al.detach()),'loss':float(loss.detach()),
     'forward_seconds':fwd,'backward_seconds':bwd,'optimizer_seconds':opt,'grad_norm_before_clip':gn,
     'gpu_peak_allocated_bytes':torch.cuda.max_memory_allocated(),'gpu_peak_reserved_bytes':torch.cuda.max_memory_reserved(),
     'training_elapsed_seconds':time.perf_counter()-training_start,'sigmas_video':tv.tolist(),'sigmas_audio':ta.tolist()}
    rows.append(row);event('fit_update',**row,**memory)
    del pred,loss,vl,al
   REPORT['updates_completed']=len(rows)
   assert rows
  except torch.cuda.OutOfMemoryError as e:
   REPORT.setdefault('failed_training_attempts',[]).append({'frames':frames,'error':str(e),'updates':rows.copy()})
   event('training_oom_fallback',frames=frames)
   optimizer.zero_grad(set_to_none=True);del optimizer
   pred=loss=vl=al=None;gc.collect();torch.cuda.empty_cache()
   if frames==22:raise
   continue
  except TimeoutError as e:
   REPORT['training_time_limit']=str(e);REPORT['updates_completed']=len(rows)
   event('training_time_limit',updates=len(rows))
   pred=loss=vl=al=None
   if not rows:raise
  finally:
   signal.alarm(0);signal.signal(signal.SIGALRM,previous_alarm)
  optimizer.zero_grad(set_to_none=True);del optimizer;gc.collect();torch.cuda.empty_cache()
  after=reference_rollout(meta,inputs,wrapped,0,label+'-after-seed0')
  assert baseline['noise_sha256']==after['noise_sha256']
  reference_rollout(meta,inputs,wrapped,1,label+'-after-seed1')
  for n,p in model.named_parameters():
   if n in frozen:
    version,ends=frozen[n];assert p._version==version and torch.equal(p.detach().flatten()[[0,-1]].cpu(),ends),n
  REPORT['frozen_base_guard']='requires_grad false, optimizer excludes, version counters and two endpoint samples exact; no full hash'
  REPORT['adapter_update_max_abs']={n:float((p.detach()-initial[n]).abs().max()) for n,p in model.named_parameters() if p.requires_grad}
  torch.save({n:p.detach().cpu() for n,p in model.named_parameters() if p.requires_grad},OUT/'adapter-after-fit.pt')
  REPORT.update(memory);event('fit_and_three_rollouts_complete',updates=len(rows),frames=frames)
  return

def text_diagnostic(wrapped):
 from text_condition_diagnostics import retime_text_kwargs,add_current_feedback_kwargs
 baseline=json.loads((ROOT/'outputs/native-fit01/result.json').read_text())
 before=next(x for x in baseline['rollouts'] if x['label']=='f39-before-seed0')
 REPORT['baseline_reference']='outputs/native-fit01/f39-before-seed0/stream.mp4'
 REPORT['training_frames']=39;REPORT['updates_completed']=0
 REPORT['hypothesis_boundary']='Time-only A and A+selected-current feedback B; not evidence of cause until video review. No old KV reuse.'
 meta,inputs,pack=inputs_for(768,1344,39)
 REPORT['layout']={'frames':39,'width':1344,'height':768,'physical_rows':inputs.sample_lens,'text_lens':inputs.text_lens}
 for variant in ['A','B']:
  if variant=='B' and not REPORT.get('feedback_gpu_fixture',{}).get('passed'):continue
  cache={};steps=[]
  def policy(kw,layout,ci,si,sigma):
   kw=retime_text_kwargs(kw,sigma)
   text=kw['text_pos_info']['position_ids'];rows=kw['unique_timesteps'][kw['inverse_indices']][text]
   effective=torch.where(rows==0,torch.full_like(rows,.999),1-rows)
   assert bool((kw['token_tags'][text]==1).all())
   steps.append({'chunk':ci,'step':si,'repo_sigma':float(sigma),'effective_text_h3_times':effective.unique().tolist()})
   if variant=='B':kw=add_current_feedback_kwargs(kw,layout,ci,cache)
   return kw
  try:
   row=reference_rollout(meta,inputs,wrapped,0,'f39-text'+variant+'-seed0',policy=policy)
   assert row['noise_sha256']==before['noise_sha256']
   REPORT.setdefault('text_time_trace',{})[variant]=steps
   event('text_condition_variant_complete',variant=variant,rollout_seconds=row['seconds'])
  except Exception as e:
   if variant=='A':raise
   REPORT['feedback_variant_error']={'error':repr(e),'traceback':traceback.format_exc()};event('B_failed_keep_A');break
 REPORT['same_noise_and_clean_epsilon_as_baseline']=True
 event('text_condition_diagnostics_complete',rollouts=len(REPORT.get('rollouts',[])),updates=0)

def generalization_diagnostic(wrapped):
 from text_condition_diagnostics import retime_text_kwargs,add_current_feedback_kwargs
 previous=json.loads((ROOT/'outputs/native-text01/result.json').read_text())
 assert previous['status']=='complete' and previous['feedback_gpu_fixture']['passed']
 REPORT['feedback_fixture_reference']='outputs/native-text01/result.json'
 REPORT['training_frames']=39;REPORT['updates_completed']=0;REPORT['cases']=[]
 for case,seed in [('raise',1),('cup',0)]:
  meta,inputs,pack=inputs_for(768,1344,39,case=case);cache={};trace=[]
  def policy(kw,layout,ci,si,sigma):
   kw=retime_text_kwargs(kw,sigma)
   text=kw['text_pos_info']['position_ids'];rows=kw['unique_timesteps'][kw['inverse_indices']][text]
   assert text.numel()==inputs.text_lens[0]
   trace.append({'chunk':ci,'step':si,'effective_text_h3_times':(1-rows).unique().tolist()})
   return add_current_feedback_kwargs(kw,layout,ci,cache)
  metadata={'case':case,'prompt':pack.prompt,'text_len':inputs.text_lens[0]}
  row=reference_rollout(meta,inputs,wrapped,seed,f'f39-B-{case}-seed{seed}',policy=policy,metadata=metadata)
  REPORT['cases'].append({**metadata,'seed':seed,'original_packed_rows':inputs.sample_lens[0],
   'effective_text_time_trace':trace,'rollout_seconds':row['seconds']})
  event('generalization_case_complete',case=case,seed=seed,text_len=inputs.text_lens[0])
  del meta,inputs,pack,cache;gc.collect();torch.cuda.empty_cache()
 event('two_case_generalization_complete',updates=0)

def _capture_media_chunk_kwargs(meta,inputs,chunk_index,role,video_rows_source,audio_rows_source,
 video_timesteps,audio_timesteps,video_eps_source=None,audio_eps_source=None):
 """Reuse the audited native packer, stopping immediately before model.forward."""
 captured={}
 class Captured(Exception):pass
 def capture(**kw):captured.update(kw);raise Captured()
 try:
  meta._chunk_forward(capture,inputs,chunk_index=chunk_index,role=role,
   video_rows_source=video_rows_source,audio_rows_source=audio_rows_source,
   video_timesteps=video_timesteps,audio_timesteps=audio_timesteps,cache=None,update_cache=False,
   video_eps_source=video_eps_source,audio_eps_source=audio_eps_source)
 except Captured:pass
 assert captured
 return captured

def _install_cached_flash_attention():
 """Force Torch Flash SDPA for packed cached reads on SM120.

 The repository fallback passes rank-3 [H,L,D] tensors, for which dispatch chose
 the math kernel and materialized multi-GiB score matrices.  Adding a batch
 dimension preserves the operation while making the fused backend eligible.
 """
 import utils.flash_attn as flash_module
 from torch.nn.attention import SDPBackend,sdpa_kernel
 def forced(q,k,v,*,q_bounds,k_bounds,dropout_p,softmax_scale,causal):
  out=torch.empty_like(q)
  for qs,qe,ks,ke in zip(q_bounds[:-1],q_bounds[1:],k_bounds[:-1],k_bounds[1:]):
   if qs==qe:continue
   if causal and qe-qs!=ke-ks:raise ValueError('cached Flash causal unequal lengths unsupported')
   with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
    segment=torch.nn.functional.scaled_dot_product_attention(
     q[qs:qe].transpose(0,1).unsqueeze(0),k[ks:ke].transpose(0,1).unsqueeze(0),
     v[ks:ke].transpose(0,1).unsqueeze(0),attn_mask=None,dropout_p=dropout_p,
     is_causal=causal,scale=softmax_scale)[0].transpose(0,1)
   out[qs:qe].copy_(segment)
  return out
 flash_module._sdpa_varlen=forced
 REPORT['cached_attention_backend']='forced torch FLASH_ATTENTION via rank-4 batch view; semantics unchanged'

def _cached_flash_fixture():
 import utils.flash_attn as flash_module
 from torch.nn.attention import SDPBackend,sdpa_kernel
 gen=torch.Generator(device='cuda').manual_seed(77)
 q=torch.randn(64,8,128,device='cuda',dtype=torch.bfloat16,generator=gen)
 k=torch.randn(96,8,128,device='cuda',dtype=torch.bfloat16,generator=gen)
 v=torch.randn(96,8,128,device='cuda',dtype=torch.bfloat16,generator=gen)
 with sdpa_kernel(SDPBackend.MATH):
  ref=torch.nn.functional.scaled_dot_product_attention(q.transpose(0,1).unsqueeze(0),
   k.transpose(0,1).unsqueeze(0),v.transpose(0,1).unsqueeze(0),is_causal=False)[0].transpose(0,1)
 got=flash_module._sdpa_varlen(q,k,v,q_bounds=[0,64],k_bounds=[0,96],dropout_p=0.,softmax_scale=None,causal=False)
 diff=(got.float()-ref.float());result={'max_abs':float(diff.abs().max()),
  'relative_L2':float(diff.norm()/ref.float().norm().clamp_min(1e-12)),'finite':bool(torch.isfinite(got).all())}
 assert result['relative_L2']<.006,result
 return result

def _install_dual_bank_cached_attention():
 """Route scene/action/media queries through three Flash calls in one DiT pass.

 Cached history contains media only: ``PersistentRuntimeCache.accept_commit``
 drops every live text row.  For one serving request the merged key order is
 therefore ``[clean history | scene text | action text | current media]``.
 The split prevents replaceable action/current rows from feeding back into the
 immutable scene representation, while current media can use every bank.
 """
 import types
 from projects.minimax_h3.modeling.transformer import causal_model as cm
 from projects.minimax_h3.modeling.transformer.model import _apply_qk_norm,_apply_rope_qk
 original=cm.CausalMiniMaxH3Attention.forward
 def forward(self,x,*,rope_cache,attention_mask=None,q_ranges=None,k_ranges=None,
  attn_type_map=None,attn_workloads=None,sample_lens=None,past_key_values=None,
  update_past_key_values=False,key_value_lens=None,packed_query_indexes=None,
  packed_past_key_value_indexes=None):
  split=_ACTIVE_DUAL_BANK_SPLIT
  if split is None or past_key_values is None or int(split[1])==0:
   return original(self,x,rope_cache=rope_cache,attention_mask=attention_mask,
    q_ranges=q_ranges,k_ranges=k_ranges,attn_type_map=attn_type_map,
    attn_workloads=attn_workloads,sample_lens=sample_lens,
    past_key_values=past_key_values,update_past_key_values=update_past_key_values,
    key_value_lens=key_value_lens,packed_query_indexes=packed_query_indexes,
    packed_past_key_value_indexes=packed_past_key_value_indexes)
  assert int(sample_lens.numel())==1,'dual-bank serving fixture is batch-one only'
  scene_rows,action_rows=map(int,split);total,n,d=x.shape[0],self.num_heads,self.head_dim
  assert scene_rows>0 and action_rows>0 and scene_rows+action_rows<total
  qkv,_=self.qkv_proj(x);q,k,v=qkv.split(self.local_inner_dim,dim=-1)
  q=q.view(total,n,d);k=k.view(total,n,d);v=v.view(total,n,d)
  cos_sin_cache,positions=rope_cache
  q,k=_apply_qk_norm(q,k,self.q_norm,self.k_norm,self.head_dim)
  q,k=_apply_rope_qk(q,k,cos_sin_cache,positions)
  past_rows=past_key_values.seq_lens(self.layer_idx)
  if past_rows>0:
   past_keys=past_key_values.key_cache[self.layer_idx]
   past_values=past_key_values.value_cache[self.layer_idx]
   merged_len=packed_query_indexes.shape[0]+packed_past_key_value_indexes.shape[0]
   merged_keys=past_keys.new_zeros((merged_len,n,d));merged_values=past_values.new_zeros((merged_len,n,d))
   merged_keys[packed_query_indexes]=k;merged_keys[packed_past_key_value_indexes]=past_keys
   merged_values[packed_query_indexes]=v;merged_values[packed_past_key_value_indexes]=past_values
   k,v=merged_keys,merged_values
  if update_past_key_values:past_key_values.update_kvcache(self.layer_idx,k,v)
  def attend(qpart,kstop):
   return cm._CAUSAL_FLASH_ATTENTION(qpart,k[:kstop],v[:kstop],
    q_lens=torch.tensor([qpart.shape[0]],device=qpart.device,dtype=torch.int32),
    k_lens=torch.tensor([kstop],device=qpart.device,dtype=torch.int32),
    softmax_scale=self.softmax_scale,causal=False)
  s=scene_rows;a=scene_rows+action_rows
  # Reuse one output allocation.  Keeping a Python list and torch.cat would
  # retain all three Flash outputs at the layer peak on this 96-GiB card.
  out=torch.empty_like(q)
  part=attend(q[:s],past_rows+s);out[:s].copy_(part);del part
  part=attend(q[s:a],past_rows+a);out[s:a].copy_(part);del part
  part=attend(q[a:],past_rows+total);out[a:].copy_(part);del part
  out=out.reshape(total,n*d);out,_=self.out_proj(out);return out
 cm.CausalMiniMaxH3Attention.forward=forward
 REPORT['dual_bank_attention']={
  'single_dit_forward':True,'flash_calls_per_layer':3,'media_kv_copies':0,
  'preallocated_output_buffer':True,
  'history_cache_contains_text':False,
  'visibility':{'scene_queries':'history+scene','action_queries':'history+scene+action',
   'media_queries':'history+scene+action+current'},
  'empty_action':'delegates to original flat attention exactly'}

def _dual_bank_flash_fixture():
 """Projection-free routing oracle: isolation plus BF16 Flash accuracy."""
 import utils.flash_attn as fm
 gen=torch.Generator(device='cuda').manual_seed(607)
 past,scene,action,media,heads,dim=11,7,5,13,4,128
 q=torch.randn(scene+action+media,heads,dim,device='cuda',dtype=torch.bfloat16,generator=gen)
 k=torch.randn(past+scene+action+media,heads,dim,device='cuda',dtype=torch.bfloat16,generator=gen)
 v=torch.randn_like(k)
 def routed(kk,vv):
  def call(qp,stop):return fm._sdpa_varlen(qp,kk[:stop],vv[:stop],q_bounds=[0,qp.shape[0]],
   k_bounds=[0,stop],dropout_p=0.,softmax_scale=None,causal=False)
  return torch.cat((call(q[:scene],past+scene),call(q[scene:scene+action],past+scene+action),
   call(q[scene+action:],past+scene+action+media)),dim=0)
 base=routed(k,v);pert_k=k.clone();pert_v=v.clone()
 pert_k[past+scene:]=torch.randn_like(pert_k[past+scene:],generator=gen)
 pert_v[past+scene:]=torch.randn_like(pert_v[past+scene:],generator=gen)
 changed=routed(pert_k,pert_v)
 scene_diff=float((base[:scene]-changed[:scene]).abs().max())
 action_diff=float((base[scene:scene+action]-changed[scene:scene+action]).abs().max())
 media_diff=float((base[scene+action:]-changed[scene+action:]).abs().max())
 assert scene_diff==0. and action_diff>0. and media_diff>0.
 return {'passed':True,'history_queries_materialized':False,
  'history_kv_output_maxdiff_under_action_current_perturbation':0.0,
  'history_scene_maxdiff_under_action_current_perturbation':scene_diff,
  'action_response_maxabs':action_diff,'media_response_maxabs':media_diff,
  'rows':{'past':past,'scene':scene,'action':action,'media':media}}

def _current_island_forward(meta,inputs,wrapped,runtime,chunk_index,role,video_source,audio_source,
 video_t,audio_t,video_eps=None,audio_eps=None,commit=False,make_prompt_anchor=False):
 """Evaluate only [live text_control | current AV] against read-only history KV."""
 from utils.naive_cache import NaiveCache
 media=_capture_media_chunk_kwargs(meta,inputs,chunk_index,role,[video_source],[audio_source],
  video_t,audio_t,None if video_eps is None else [video_eps],None if audio_eps is None else [audio_eps])
 text_len=int(inputs.text_lens[0]);media_rows=int(media['x'].shape[1]);device=media['x'].device
 layout=inputs.layouts[0];current_chunk=layout.chunks[chunk_index]
 assert media_rows==current_chunk.audio_rows+current_chunk.video_rows
 row_times=media['unique_timesteps'][media['inverse_indices']]
 text_times=video_t[0].expand(text_len).to(device=device,dtype=torch.float32)
 all_times=torch.cat([text_times,row_times]);unique,inverse=torch.unique(all_times,return_inverse=True)
 def prepend_zero(value):return torch.cat([value.new_zeros((1,text_len,value.shape[-1])),value],dim=1)
 kwargs=dict(media)
 for key in ['x','audio_x','eps','audio_eps']:kwargs[key]=prepend_zero(media[key])
 kwargs['img_position_ids']=torch.cat([inputs.position_ids[:text_len].unsqueeze(0),media['img_position_ids']],dim=1)
 kwargs['token_tags']=torch.cat([inputs.token_tags[:text_len],media['token_tags']])
 kwargs['unique_timesteps']=unique;kwargs['inverse_indices']=inverse
 kwargs['img_pos_info']={'position_ids':media['img_pos_info']['position_ids']+text_len}
 kwargs['audio_pos_info']={'position_ids':media['audio_pos_info']['position_ids']+text_len}
 kwargs['text_pos_info']={'position_ids':torch.arange(text_len,device=device,dtype=torch.long)}
 kwargs['img_pos_for_infer_output_info']={'position_ids':media['img_pos_for_infer_output_info']['position_ids']+text_len}
 kwargs['sample_lens']=[text_len+media_rows]
 split=_DUAL_BANK_SPLITS.get(id(inputs))
 if split is not None:
  scene_rows,action_rows=split
  kwargs['refiner_packed_seq_params']={'cu_seqlens_q':torch.tensor(
   [0,scene_rows,scene_rows+action_rows],device=device,dtype=torch.int32),
   'max_seqlen_q':max(scene_rows,action_rows)}
 past_rows=runtime.rows;before_versions=runtime.versions();cache=runtime.lend(NaiveCache)
 kwargs['past_key_values']=cache;kwargs['update_past_key_values']=commit
 global _ACTIVE_DUAL_BANK_SPLIT
 _ACTIVE_DUAL_BANK_SPLIT=split
 try:
  torch.cuda.synchronize();started=time.perf_counter();video_logits,audio_logits=wrapped(**kwargs);torch.cuda.synchronize()
 finally:
  # Non-reentrant gradient checkpoint backward replays the block stack after
  # this function returns.  Keep the exact split alive through that replay;
  # the next no-grad cache operation or target forward replaces it safely.
  if not torch.is_grad_enabled():_ACTIVE_DUAL_BANK_SPLIT=None
 seconds=time.perf_counter()-started
 if commit:
  layout=inputs.layouts[0];chunk=layout.chunks[chunk_index]
  cache_meta=runtime.accept_commit(cache,past_rows=past_rows,text_rows=text_len,
   audio_rows=chunk.audio_rows,video_rows=chunk.video_rows,chunk_id=chunk_index,
   make_prompt_anchor=make_prompt_anchor)
 else:
  after_versions=tuple(t._version for pair in zip(cache.key_cache.values(),cache.value_cache.values()) for t in pair if t is not None)
  assert before_versions==after_versions
  runtime.restore_read_only(cache);cache_meta={'rows':runtime.rows,'read_only_versions_unchanged':True}
 if role=='clean':return None,None,seconds,cache_meta
 layout=inputs.layouts[0];chunk=layout.chunks[chunk_index]
 from types import SimpleNamespace as S
 local=S(video_patch_grid=(chunk.video_stop-chunk.video_start,layout.video_patch_grid[1],layout.video_patch_grid[2]),
  latent_shape=(layout.latent_shape[0],chunk.video_stop-chunk.video_start,layout.latent_shape[2],layout.latent_shape[3]),
  audio_shape=(layout.audio_shape[0],layout.audio_shape[1],chunk.audio_stop-chunk.audio_start))
 return meta._video_from_rows(video_logits,local),meta._audio_from_rows(audio_logits,local),seconds,cache_meta

def persistent_online_diagnostic(model,wrapped,memory):
 """Raw-text, latest-wins serving probe on the strict persistent-cache graph.

 Raw events arrive while the DiT is resident.  Text encoding is serialized at
 safe points: the bounded media cache moves to CPU, Qwen3-VL encodes on the same
 GPU, then Qwen is offloaded and the cache returns.  Any accepted version while
 the current chunk is in flight discards that uncommitted chunk and restarts it
 from its original noise.  Published history is never regenerated.
 """
 from persistent_causal_cache import PersistentRuntimeCache
 import comfy.model_management as online_mm
 import folder_paths,nodes

 assert args.frames>=56
 assert args.online_max_restarts_per_chunk>=1
 assert not args.online_fsm_step_bridge or args.online_fsm_autocomplete
 assert not (args.online_async_cpu_encoder and args.online_encoder_resident)
 assert not (args.online_async_cpu_encoder and args.online_dual_bank),(
  'the first asynchronous gate uses the proven flat condition path')
 assert not (args.online_dual_bank and args.online_recache_recent),(
  'dual-bank action switches must not recache or reinterpret committed media KV')
 REPORT['online_history_contract']={'action_conditioned_recache':False if args.online_dual_bank else args.online_recache_recent,
  'history_queries_materialized':False,'media_query_rows':'current chunk only','committed_media_kv_immutable_on_action_switch':True}
 control_bank=None;state_bank=None
 if args.online_control_bank:
  control_bank=torch.load(ROOT/'outputs/conditioning.pt',map_location='cpu',weights_only=False)
  assert {'raise','lower','cup'}<=set(control_bank)
  state_bank=torch.load(ROOT/'outputs/conditioning-state-v1.pt',map_location='cpu',weights_only=False)
  assert {'raise_hold','lower_hold','cup_hold'}<=set(state_bank)
 if not args.online_control_bank or args.online_async_cpu_encoder:
  folder_paths.add_model_folder_path('text_encoders',str(ROOT/'models'))
  clip,=nodes.CLIPLoader().load_clip('qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors',
   type='minimax',device='cpu' if args.online_async_cpu_encoder else 'default')
 else:clip=None
 scene_prompt=('A medium shot of the same man in a gray shirt, seated at the same wooden table '
  'in the same quiet room. Preserve his identity, clothing, room, objects, camera framing, '
  'and natural lighting throughout one continuous shot.')
 def action_text(raw):
  low=raw.lower()
  if 'blue cup' in low or 'cup' in low:return 'He picks up a blue cup, shows it to the camera, and says, "Here is my cup."'
  if 'lower' in low:return 'He lowers his right hand, smiles at the camera, and says, "Hello."'
  if 'raise' in low:return 'He raises his right hand, smiles at the camera, and says, "Hello."'
  return raw.strip()
 def completed_state_text(raw):
  """Deterministic Director FSM postcondition for the bounded R7 probe.

  This is deliberately not a learned observer: one committed transition block
  closes the action.  The paired condition is encoded at event acceptance, so
  the transition->completed switch has no encoder or extra-DiT latency.
  """
  low=raw.lower()
  immutable=('IMMUTABLE SCENE STATE: continue the exact same single uncut locked-camera medium shot. '
   'Keep the identical adult man, face, hair, gray button-up shirt, wooden table, large bright window, '
   'room geometry, background objects, camera position, crop, focal length, exposure, color and lighting. ')
  if 'blue cup' in low or 'cup' in low:
   return immutable+('COMPLETED STATE: the one blue cup is already in his right hand and remains steadily visible. '
    'The pickup is finished. He calmly holds this same single cup without putting it down, creating another cup, '
    'or repeating any pickup or hand-raising motion.')
  if 'lower' in low:
   return immutable+('COMPLETED STATE: his right hand is already lowered and rests naturally on the same table. '
    'The lowering is finished. He remains calm with both hands down and must not raise or lower either hand again.')
  if 'set down' in low or 'puts the cup down' in low or 'cup is on the table' in low:
   return immutable+('COMPLETED STATE: the same single blue cup is already resting on the table and both hands '
    'have released it. The set-down is finished; he remains calm and does not move or duplicate the cup.')
  if 'raise' in low:
   return immutable+('COMPLETED STATE: his right hand is already raised and remains steadily raised. '
    'The raising is finished. He holds the pose without lowering and raising it again.')
  return immutable+'COMPLETED STATE: the requested action is finished; preserve its result and do not repeat the action.'
 def encode_text(text):
  assert clip is not None
  return clip.encode_from_tokens_scheduled(clip.tokenize(text,images=[]))
 def bank_key(text):
  low=text.lower()
  if 'raise' in low or 'lift your hand' in low or '举手' in text:return 'raise'
  if 'lower' in low or 'down' in low or '放下' in text:return 'lower'
  if 'cup' in low or '杯' in text:return 'cup'
  return None
 def tree_cpu(value):
  if torch.is_tensor(value):return value.detach().to('cpu')
  if isinstance(value,dict):return {k:tree_cpu(v) for k,v in value.items()}
  if isinstance(value,list):return [tree_cpu(v) for v in value]
  if isinstance(value,tuple):return tuple(tree_cpu(v) for v in value)
  return value
 def dual_record(action_raw,scene_positive,action_positive):
  return combine_bank_record(scene_prompt,scene_positive,action_raw,action_positive)
 if args.online_dual_bank:
  # Calibration contract: preserve the exact known-good R4 bootstrap.  The
  # original 47-row raise condition is the immutable Bank S and Bank A is empty
  # until the first event, so chunk zero delegates to the unmodified flat path.
  base_record=torch.load(ROOT/'outputs/conditioning.pt',map_location='cpu',weights_only=False)['raise']
  scene_prompt=base_record['prompt'];scene_positive=base_record['positive'];initial_action=''
  scene_rows=int(scene_positive[0][0][0].shape[0]);initial_split=(scene_rows,0)
  initial_record=base_record
  initial_meta,initial_inputs,initial_pack=inputs_for_record(768,1344,args.frames,initial_record,
   'raise-dual',text_segments=initial_split)
  REPORT['dual_bank_prompts']={'scene':scene_prompt,'initial_action':initial_action,
   'scene_rows':initial_split[0],'initial_action_rows':initial_split[1],'action_limit_rows':96}
 else:
  scene_positive=None
  initial_meta,initial_inputs,initial_pack=inputs_for(768,1344,args.frames,case='raise')
 layout=initial_inputs.layouts[0];layers=50
 runtime=PersistentRuntimeCache(layers,recent_chunks=args.cache_recent_chunks,
  sink_video_tokens=args.cache_sink_video_tokens,
  prompt_anchor_video_tokens=args.online_prompt_anchor_video_tokens)
 if args.online_dual_bank and not args.online_encoder_resident:
  online_mm.unload_all_models();gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize()
  event('dual_bank_bootstrap_encoder_offloaded',gpu_allocated=torch.cuda.memory_allocated(),
   gpu_reserved=torch.cuda.memory_reserved())
 media_pipe=None;media_handle=None;media_fragment_index=0;media_events=[]
 if args.online_media_stream:
  sys.path.insert(0,str(ROOT/'raven-plugin'))
  import raven_streaming.layout as stream_layout
  from raven_streaming.streaming_pipeline import PipelineConfig,build_media_pipeline
  from raven_streaming.consistency import ChunkOutput
  assert args.frames<=stream_layout.MAX_FRAMES
  folder_paths.add_model_folder_path('vae',str(ROOT/'models'))
  video_vae,=nodes.VAELoader().load_vae('minimax_h3_video_vae_fp16.safetensors')
  audio_vae,=nodes.VAELoader().load_vae('minimax_h3_audio_vae_fp32.safetensors')
  load_started=time.perf_counter()
  online_mm.load_models_gpu([video_vae.patcher,audio_vae.patcher]);torch.cuda.synchronize()
  media_events.append({'event':'vae_loaded','seconds':time.perf_counter()-load_started,
   'gpu_allocated_bytes':torch.cuda.memory_allocated(),'gpu_reserved_bytes':torch.cuda.memory_reserved()})
  media_dir=OUT/'live-media';media_dir.mkdir(exist_ok=False)
  fragment_dir=media_dir/'fragments';fragment_dir.mkdir()
  media_handle=(media_dir/'stream.mp4').open('wb')
  class LiveSink:
   def _write(self,kind,payload):
    nonlocal media_fragment_index
    observed=time.monotonic_ns();media_handle.write(payload);media_handle.flush();os.fsync(media_handle.fileno())
    target=fragment_dir/f'{media_fragment_index:06d}-{kind}.bin';target.write_bytes(payload)
    media_events.append({'event':'fragment','kind':kind,'index':media_fragment_index,
     'bytes':len(payload),'monotonic_ns':observed})
    media_fragment_index+=1;return True
   def on_open(self,*unused_args,**unused_kwargs):return True
   def on_status(self,*unused_args,**unused_kwargs):return True
   def on_init(self,payload):return self._write('init',payload)
   def on_fragment(self,payload,**unused_kwargs):return self._write('media',payload)
  media_pipe=build_media_pipeline(video_vae=video_vae,audio_vae=audio_vae,
   config=PipelineConfig(frames=args.frames,width=1344,height=768,video_bitrate=6000000,
    audio_block_latents=28,fragment_mode='every_frame'),sink=LiveSink())
  event('online_media_stream_ready',**{k:v for k,v in media_events[-1].items() if k!='event'})
 raw_path=OUT/'raw-events.jsonl';raw_path.write_text('')
 accepted_path=OUT/'prompt-transactions.jsonl';accepted_path.write_text('')
 encoder_log_path=OUT/'async-text-encoder.jsonl';encoder_log_path.write_text('')
 encoded_ready={};encoder_lock=threading.Lock();encoder_stop=threading.Event();encoder_thread=None
 if args.online_async_cpu_encoder:
  def encoder_log(row):
   with encoder_log_path.open('a') as handle:
    handle.write(json.dumps(row,default=str)+'\n');handle.flush();os.fsync(handle.fileno())
  def async_encode_loop():
   encoded_versions=set()
   encoder_log({'event':'async_cpu_encoder_ready','monotonic_ns':time.monotonic_ns()})
   while not encoder_stop.is_set():
    messages=[]
    for line in raw_path.read_text().splitlines():
     if line.strip():messages.append(json.loads(line))
    pending=[row for row in messages if int(row['version']) not in encoded_versions]
    if not pending:
     encoder_stop.wait(.05);continue
    candidate=max(pending,key=lambda row:int(row['version']))
    version=int(candidate['version']);prompt=str(candidate['prompt'])
    # Known Director intents are handled immediately by the audited condition
    # bank.  Do not spend a minute re-encoding them on the background CPU.
    if args.online_control_bank and bank_key(prompt) is not None:
     encoded_versions.add(version);continue
    started_ns=time.monotonic_ns()
    positive=tree_cpu(encode_text(prompt));post_prompt=None;post_positive=None
    if args.online_fsm_autocomplete:
     post_prompt=completed_state_text(prompt)
     post_positive=tree_cpu(encode_text(post_prompt))
    done_ns=time.monotonic_ns()
    payload={'version':version,'event_id':candidate.get('event_id',f'v{version}'),
     'prompt':prompt,'positive':positive,'post_prompt':post_prompt,'post_positive':post_positive,
     'encode_started_monotonic_ns':started_ns,'encode_done_monotonic_ns':done_ns}
    with encoder_lock:encoded_ready[version]=payload
    encoded_versions.add(version)
    encoder_log({'event':'async_cpu_condition_ready','version':version,'event_id':payload['event_id'],
     'encode_seconds':(done_ns-started_ns)/1e9,'monotonic_ns':done_ns})
  encoder_thread=threading.Thread(target=async_encode_loop,name='h3-cpu-text-encoder',daemon=True)
  encoder_thread.start()
  ready_deadline=time.time()+5
  while not encoder_log_path.stat().st_size and encoder_thread.is_alive() and time.time()<ready_deadline:
   time.sleep(.01)
  assert encoder_thread.is_alive() and encoder_log_path.stat().st_size,'asynchronous text encoder failed to start'
 ready_ns=time.monotonic_ns();event('online_raw_event_ready',path=str(raw_path),ready_monotonic_ns=ready_ns,
  contract='append {version,event_id,prompt,submitted_monotonic_ns}; monotonic latest-wins',
  async_cpu_encoder=args.online_async_cpu_encoder)
 if args.online_ready_delay_seconds:time.sleep(args.online_ready_delay_seconds)

 active={'version':0,'event_id':'bootstrap-raise','prompt':initial_pack.prompt,
  'meta':initial_meta,'inputs':initial_inputs,'accepted_monotonic_ns':ready_ns}
 seen_lines=0;transactions=[];superseded_versions=set()

 def append_txn(row):
  transactions.append(row)
  with accepted_path.open('a') as handle:handle.write(json.dumps(row,default=str)+'\n');handle.flush();os.fsync(handle.fileno())

 def read_new_events(phase,chunk):
  nonlocal seen_lines
  lines=raw_path.read_text().splitlines();new=[]
  for line in lines[seen_lines:]:
   message=json.loads(line);version=int(message['version'])
   assert version>0 and str(message['prompt']).strip()
   submitted=int(message.get('submitted_monotonic_ns',time.monotonic_ns()))
   row={'event':'prompt_received','version':version,'event_id':message.get('event_id',f'v{version}'),
    'prompt':str(message['prompt']),'submitted_monotonic_ns':submitted,
    'observed_monotonic_ns':time.monotonic_ns(),'observed_phase':phase,'observed_chunk':chunk}
   append_txn(row);new.append(message)
   event('online_prompt_received',version=version,event_id=row['event_id'],phase=phase,chunk=chunk,
    receipt_to_observe_seconds=(row['observed_monotonic_ns']-submitted)/1e9)
  seen_lines=len(lines)
  return new

 def all_pending():
  rows=[]
  for line in raw_path.read_text().splitlines():
   if not line.strip():continue
   row=json.loads(line);version=int(row['version'])
   if version>active['version'] and version not in superseded_versions:rows.append(row)
  return rows

 def cache_to(device):
  moved=0
  for attr in ['keys','values']:
   tensors=getattr(runtime,attr);out=[]
   for tensor in tensors:
    if tensor is None:out.append(None)
    else:moved+=tensor.numel()*tensor.element_size();out.append(tensor.to(device=device,non_blocking=False))
   setattr(runtime,attr,out)
  return moved

 def recache_recent_under_active(chunk):
  """LongLive-style prompt-switch recache without rewriting published AV.

  The first-scene sparse sink remains byte-identical once it exists.  The full
  latest committed block is re-embedded as clean media under the new text, so
  the next block reads a visual history representation aligned to that text.
  """
  if not args.online_recache_recent or chunk<=0 or runtime.rows==0:return None
  prior=layout.chunks[chunk-1]
  before_latent=[hashlib.sha256(z.cpu().numpy().tobytes()).hexdigest() for z in
   [hv[:,:prior.video_stop],ha[:,:,:prior.audio_stop]]]
  old_rows=runtime.rows;old_versions=runtime.versions();old_segments=[s.__dict__.copy() for s in runtime.segments]
  device=runtime.keys[0].device
  fixed_entries=[]
  for segment in runtime.segments:
   if segment.kind in ('sink','prompt_anchor'):
    idx=torch.arange(segment.start,segment.stop,device=device,dtype=torch.long)
    fixed_entries.append((segment.kind,segment.chunk,idx))
   elif segment.kind=='recent_anchor':
    temporal_rows=7 if segment.video_rows%7==0 else 1
    spatial_row=segment.video_rows//temporal_rows
    count=min(runtime.prompt_anchor_video_tokens,spatial_row)
    tail_start=segment.start+segment.audio_rows+segment.video_rows-spatial_row
    rel=torch.linspace(0,spatial_row-1,count,device=device).round().long().unique()
    fixed_entries.append(('prompt_anchor',segment.chunk,tail_start+rel))
  def tensor_sha(value):
   return hashlib.sha256(value.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
  if not fixed_entries:
   runtime.keys=[None]*layers;runtime.values=[None]*layers;runtime.segments=[]
   preserved_fixed_hashes=[]
  else:
   preserved_fixed_hashes=[];new_keys=[];new_values=[]
   old_keys,old_values=runtime.keys,runtime.values
   runtime.keys=[None]*layers;runtime.values=[None]*layers
   for layer in range(layers):
    key,value=old_keys[layer],old_values[layer]
    nk=torch.cat([key.index_select(0,entry[2]) for entry in fixed_entries],dim=0).contiguous()
    nv_=torch.cat([value.index_select(0,entry[2]) for entry in fixed_entries],dim=0).contiguous()
    preserved_fixed_hashes.append((tensor_sha(nk),tensor_sha(nv_)))
    new_keys.append(nk);new_values.append(nv_)
    old_keys[layer]=None;old_values[layer]=None
   del old_keys,old_values,key,value,nk,nv_
   runtime.keys=new_keys;runtime.values=new_values
   # Reuse the same segment class while rebasing all immutable anchors.
   rebased=[];cursor=0
   segment_type=type(runtime.segments[0])
   for kind,fixed_chunk,idx in fixed_entries:
    length=int(idx.numel())
    rebased.append(segment_type(kind,fixed_chunk,cursor,cursor+length,0,0));cursor+=length
   runtime.segments=rebased
  gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize();started=time.perf_counter()
  _,_,model_seconds,cache_meta=_current_island_forward(active['meta'],active['inputs'],wrapped,runtime,
   chunk-1,'clean',hv[:,prior.video_start:prior.video_stop],ha[:,:,prior.audio_start:prior.audio_stop],
   torch.zeros(1,device='cuda'),torch.zeros(1,device='cuda'),
   video_eps=cv[:,prior.video_start:prior.video_stop],audio_eps=ca[:,:,prior.audio_start:prior.audio_stop],commit=True)
  torch.cuda.synchronize();seconds=time.perf_counter()-started
  after_latent=[hashlib.sha256(z.cpu().numpy().tobytes()).hexdigest() for z in
   [hv[:,:prior.video_stop],ha[:,:,:prior.audio_stop]]]
  assert before_latent==after_latent
  if preserved_fixed_hashes:
   current=[]
   for key,value in zip(runtime.keys,runtime.values):
    fixed_stop=sum(int(entry[2].numel()) for entry in fixed_entries)
    current.append((tensor_sha(key[:fixed_stop]),tensor_sha(value[:fixed_stop])))
   assert current==preserved_fixed_hashes
  row={'event':'recent_kv_recache','version':active['version'],'event_id':active['event_id'],
   'previous_chunk':chunk-1,'old_rows':old_rows,'old_segments':old_segments,'old_version_count':len(old_versions),
   'seconds':seconds,'model_seconds':model_seconds,'cache':cache_meta,
   'published_history_latent_unchanged':True,
   'first_scene_sink_unchanged':any(entry[0]=='sink' for entry in fixed_entries),
   'prompt_anchor_unchanged':any(entry[0]=='prompt_anchor' for entry in fixed_entries)}
  append_txn(row);event('online_recent_kv_recache',**{k:v for k,v in row.items() if k not in ['event','seconds']},recache_seconds=seconds)
  return row

 def apply_motion_anchor(vcur,chunk,step_index):
  """Guide only unpublished boundary rows toward bounded latent motion.

  The guide is weak at high noise and reaches its configured maximum only at
  the clean endpoint.  It never rewrites history and deliberately excludes
  audio, so a lower seam score cannot be obtained by cross-fading the output.
  """
  if not args.online_latent_motion_anchor or chunk.video_start<2:return None
  history=hv[:,:chunk.video_start]
  last=history[:,-1];previous=history[:,-2]
  delta=(last.float()-previous.float())
  historical_delta=(history[:,1:].float()-history[:,:-1].float())
  historical_norm=historical_delta.square().mean(dim=(-2,-1)).sqrt()
  p90=torch.quantile(historical_norm,.90,dim=1)
  delta_norm=delta.square().mean(dim=(-2,-1)).sqrt()
  scale=torch.minimum(torch.ones_like(delta_norm),p90/(delta_norm+1e-6))
  delta=delta*scale[...,None,None]
  beta=.5
  first_target=last.float()+beta*delta
  second_target=last.float()+2*beta*delta
  clean_progress=float((1-grids[0][step_index+1]).square())
  first_lambda=args.online_motion_anchor_strength*clean_progress
  second_lambda=(args.online_motion_anchor_strength*.25)*clean_progress
  before=vcur[:,:min(2,vcur.shape[1])].float().clone()
  vcur[:,:1]=torch.lerp(vcur[:,:1].float(),first_target[:,None],first_lambda).to(vcur.dtype)
  if vcur.shape[1]>1:
   vcur[:,1:2]=torch.lerp(vcur[:,1:2].float(),second_target[:,None],second_lambda).to(vcur.dtype)
  return {'step':step_index,'clean_progress':clean_progress,'first_lambda':first_lambda,
   'second_lambda':second_lambda,'beta':beta,'clamped_channels':int((scale<.999).sum()),
   'mean_abs_adjustment':float((vcur[:,:min(2,vcur.shape[1])].float()-before).abs().mean())}

 def accept_latest(phase,chunk):
  nonlocal active
  read_new_events(phase,chunk)
  changed=False
  while True:
   pending=all_pending()
   if not pending:return changed
   candidate=max(pending,key=lambda row:int(row['version']))
   for row in pending:
    if int(row['version'])<int(candidate['version']):
     superseded_versions.add(int(row['version']))
     append_txn({'event':'prompt_superseded_before_encode','version':int(row['version']),
      'superseded_by':int(candidate['version']),'monotonic_ns':time.monotonic_ns()})
   version=int(candidate['version']);prompt=str(candidate['prompt'])
   history_before=(runtime.rows,runtime.versions())
   current_action=bank_key(prompt) if args.online_control_bank else None
   if args.online_control_bank and current_action is not None:
    bank_record=control_bank[current_action]
    encode_started_ns=time.monotonic_ns();positive=bank_record['positive'];encode_done_ns=time.monotonic_ns()
    moved_to_cpu=0;cache_offload_seconds=0.;post_prompt=None;post_positive=None
    if args.online_fsm_autocomplete:
     hold_record=state_bank[current_action+'_hold']
     post_prompt=hold_record['prompt'];post_positive=hold_record['positive']
   elif args.online_async_cpu_encoder:
    with encoder_lock:encoded=encoded_ready.get(version)
    if encoded is None:return changed
    moved_to_cpu=0;cache_offload_seconds=0.;current_action=None
    positive=encoded['positive'];post_prompt=encoded['post_prompt'];post_positive=encoded['post_positive']
    encode_started_ns=encoded['encode_started_monotonic_ns'];encode_done_ns=encoded['encode_done_monotonic_ns']
   else:
    torch.cuda.synchronize();move_started=time.perf_counter()
    moved_to_cpu=0 if args.online_encoder_resident else cache_to('cpu')
    torch.cuda.empty_cache();cache_offload_seconds=time.perf_counter()-move_started
    encode_started_ns=time.monotonic_ns();post_prompt=None;post_positive=None
    if args.online_dual_bank:
     current_action=action_text(prompt);positive=encode_text(current_action)
    else:
     current_action=None;positive=encode_text(prompt)
     if args.online_fsm_autocomplete:
      post_prompt=completed_state_text(prompt);post_positive=encode_text(post_prompt)
    torch.cuda.synchronize();encode_done_ns=time.monotonic_ns()
   # New raw input may have arrived during encoding.  Observe it before making
   # the encoded candidate visible and collapse to the newest version.
   read_new_events('after_encode',chunk)
   newer=[row for row in all_pending() if int(row['version'])>version]
   if newer:
    superseded_versions.add(version)
    append_txn({'event':'prompt_superseded_after_encode','version':version,
     'superseded_by':max(int(row['version']) for row in newer),'encode_seconds':(encode_done_ns-encode_started_ns)/1e9,
     'monotonic_ns':time.monotonic_ns()})
    if not args.online_async_cpu_encoder and not args.online_encoder_resident and not args.online_control_bank:
     online_mm.unload_all_models();gc.collect();torch.cuda.empty_cache();cache_to('cuda');torch.cuda.synchronize()
    assert (runtime.rows,runtime.versions())==history_before
    continue
   model_prompt=control_bank[current_action]['prompt'] if current_action is not None else prompt
   if args.online_dual_bank:
    record,text_segments=dual_record(current_action,scene_positive,positive)
    meta,inputs,pack=inputs_for_record(768,1344,args.frames,record,f'online-v{version}',
     text_segments=text_segments)
   else:
    text_segments=None;record={'prompt':model_prompt,'positive':positive}
    meta,inputs,pack=inputs_for_record(768,1344,args.frames,record,f'online-v{version}')
    if args.online_fsm_autocomplete:
     # Keep only the small completed-state embedding on CPU until the
     # transition block commits.  A second full ForwardInput would retain all
     # packed index/mask tensors on GPU and erase the co-residency margin.
     post_record={'prompt':post_prompt,'positive':tree_cpu(post_positive)}
     post_text_len=int(post_record['positive'][0][0][0].shape[0])
   assert [(c.video_start,c.video_stop,c.audio_start,c.audio_stop) for c in inputs.layouts[0].chunks]==[
    (c.video_start,c.video_stop,c.audio_start,c.audio_stop) for c in layout.chunks]
   if not args.online_async_cpu_encoder and not args.online_encoder_resident and not args.online_control_bank:online_mm.unload_all_models();gc.collect();torch.cuda.empty_cache()
   else:
    # Qwen's GEMMs leave several GiB in the caching allocator.  The weights
    # remain resident, but returning unused blocks is required before the DiT
    # grows the first post-switch attention K/V concatenation.
    gc.collect();torch.cuda.empty_cache()
   restore_started=time.perf_counter()
   moved_back=0 if (args.online_encoder_resident or args.online_async_cpu_encoder or args.online_control_bank) else cache_to('cuda')
   torch.cuda.synchronize()
   assert moved_back==moved_to_cpu and (runtime.rows,runtime.versions())==history_before
   accepted_ns=time.monotonic_ns();active={'version':version,'event_id':candidate.get('event_id',f'v{version}'),
    'prompt':prompt,'meta':meta,'inputs':inputs,'accepted_monotonic_ns':accepted_ns,
    'submitted_monotonic_ns':int(candidate.get('submitted_monotonic_ns',accepted_ns))}
   if args.online_fsm_autocomplete:
    assert not args.online_dual_bank,'R7 isolates the proven R4 flat graph'
    active.update({'action_phase':'transition','post_prompt':post_prompt,
     'post_record':post_record,'post_text_len':post_text_len,
     'transition_committed':False})
   row={'event':'prompt_accepted','version':version,'event_id':active['event_id'],'phase':phase,'chunk':chunk,
    'submitted_monotonic_ns':active['submitted_monotonic_ns'],'encode_started_monotonic_ns':encode_started_ns,
    'encode_done_monotonic_ns':encode_done_ns,'accepted_monotonic_ns':accepted_ns,
    'encode_seconds':(encode_done_ns-encode_started_ns)/1e9,
    'submit_to_accept_seconds':(accepted_ns-active['submitted_monotonic_ns'])/1e9,
    'cache_offload_seconds':cache_offload_seconds,'cache_restore_seconds':time.perf_counter()-restore_started,
    'cache_bytes_each_direction':moved_to_cpu,'history_rows':runtime.rows,'text_len':inputs.text_lens[0],
    'encoder_resident':args.online_encoder_resident,'async_cpu_encoder':args.online_async_cpu_encoder,
    'control_bank':args.online_control_bank,'control_key':current_action,
    'gpu_free_total_bytes':list(torch.cuda.mem_get_info()),
    'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest()}
   if args.online_dual_bank:
    row.update({'scene_rows':text_segments[0],'action_rows':text_segments[1],
     'action_text':current_action,'dual_bank':True})
   if args.online_fsm_autocomplete:
    row.update({'director_fsm':True,'action_phase':'transition','post_text_len':post_text_len,
     'postcondition_sha256':hashlib.sha256(post_prompt.encode()).hexdigest(),
     'paired_conditions_encoded_together':True})
   append_txn(row);event('online_prompt_accepted',**{k:v for k,v in row.items() if k!='event'})
   changed=True

 generator=torch.Generator(device='cuda').manual_seed(0)
 nv=torch.randn(layout.latent_shape,device='cuda',generator=generator)
 na=torch.randn(layout.audio_shape,device='cuda',generator=generator)
 cv=torch.randn(layout.latent_shape,device='cuda',generator=generator)
 ca=torch.randn(layout.audio_shape,device='cuda',generator=generator)
 hashes=[hashlib.sha256(z.cpu().numpy().tobytes()).hexdigest() for z in [nv,na,cv,ca]]
 hv=torch.zeros_like(nv);ha=torch.zeros_like(na);scene_stats=None;slow_stats=None;adastat_trace=[]
 grids=[torch.tensor([s*(1-i/4)/(1+(s-1)*(1-i/4)) for i in range(4)]+[0.],device='cuda') for s in [6.,3.]]
 records=[];commits=[];anchored_versions=set();started=time.perf_counter()
 event('online_generation_started',chunks=len(layout.chunks),bootstrap_version=0)
 with torch.no_grad():
  for ci,c in enumerate(layout.chunks):
   if accept_latest('chunk_boundary',ci):recache_recent_under_active(ci)
   restarts=0
   while True:
    version_at_start=active['version'];meta=active['meta'];inputs=active['inputs']
    vcur=nv[:,c.video_start:c.video_stop].clone();acur=na[:,:,c.audio_start:c.audio_stop].clone()
    prefix_sha_before=[hashlib.sha256(z.cpu().numpy().tobytes()).hexdigest() for z in [hv[:,:c.video_start],ha[:,:,:c.audio_start]]]
    restart=False
    for si in range(4):
     vt=grids[0][si].reshape(1);at=grids[1][si].reshape(1)
     step_meta,step_inputs=meta,inputs
     condition_phase=active.get('action_phase','active')
     if (args.online_fsm_step_bridge and active.get('bridge_chunk')==ci and si<2):
      step_meta=active['bridge_transition_meta'];step_inputs=active['bridge_transition_inputs']
      condition_phase='transition_bridge'
     pv,pa,seconds,cache_meta=_current_island_forward(step_meta,step_inputs,wrapped,runtime,ci,'noise',vcur,acur,vt,at)
     vcur=vcur+(grids[0][si]-grids[0][si+1])*(pv-vcur)/grids[0][si]
     acur=acur+(grids[1][si]-grids[1][si+1])*(pa-acur)/grids[1][si]
     anchor_meta=apply_motion_anchor(vcur,c,si)
     records.append({'chunk':ci,'step':si,'version':version_at_start,'seconds':seconds,
      'history_cache_rows':cache_meta['rows'],'discarded':False,'motion_anchor':anchor_meta,
      'condition_phase':condition_phase})
     if accept_latest(f'after_step_{si}',ci) and active['version']!=version_at_start:
      for row in records:
       if row['chunk']==ci and row['version']==version_at_start:row['discarded']=True
      restarts+=1;assert restarts<=args.online_max_restarts_per_chunk
      # The just-computed current block is transaction-local and will never be
      # published.  Release it before rebuilding recent history KV; otherwise
      # recache and the discarded target overlap at the single-card peak.
      del pv,pa,vcur,acur
      gc.collect();torch.cuda.empty_cache()
      recache_recent_under_active(ci)
      append_txn({'event':'uncommitted_chunk_restarted','chunk':ci,'from_version':version_at_start,
       'to_version':active['version'],'after_step':si,'monotonic_ns':time.monotonic_ns(),
       'history_prefix_sha256':prefix_sha_before})
      event('online_uncommitted_chunk_restarted',chunk=ci,from_version=version_at_start,
       to_version=active['version'],after_step=si,restarts=restarts)
      restart=True;break
    if restart:continue
    hv[:,c.video_start:c.video_stop]=vcur;ha[:,:,c.audio_start:c.audio_stop]=acur
    # Catnip-style statistical anchoring is applied only to the clean latent
    # copy used to build future K/V. Published AV remains exactly vcur/acur.
    commit_v=vcur
    reduce_dims=(1,2,3);mu=vcur.float().mean(dim=reduce_dims,keepdim=True)
    std=vcur.float().std(dim=reduce_dims,keepdim=True).clamp_min(1e-5)
    if scene_stats is None:scene_stats=(mu.clone(),std.clone());slow_stats=(mu.clone(),std.clone())
    elif args.cache_copy_adastat_alpha>0:
     if args.cache_copy_scene_stat_only:
      target_mu,target_std=scene_stats
     else:
      target_mu=.5*scene_stats[0]+.5*slow_stats[0];target_std=.5*scene_stats[1]+.5*slow_stats[1]
     normalized=(vcur.float()-mu)*(target_std/std)+target_mu
     commit_v=((1-args.cache_copy_adastat_alpha)*vcur.float()+args.cache_copy_adastat_alpha*normalized).to(vcur.dtype)
    adastat_trace.append({'chunk':ci,'alpha':args.cache_copy_adastat_alpha,
     'published_mean':float(mu.mean()),'published_std':float(std.mean()),
     'cache_copy_mean':float(commit_v.float().mean()),'cache_copy_std':float(commit_v.float().std())})
    slow_stats=(.9*slow_stats[0]+.1*mu,.9*slow_stats[1]+.1*std)
    if c.clean_start is not None:
     make_anchor=(args.online_prompt_anchor_video_tokens>0 and version_at_start>0 and
      version_at_start not in anchored_versions)
     _,_,commit_seconds,cache_meta=_current_island_forward(meta,inputs,wrapped,runtime,ci,'clean',commit_v,acur,
      torch.zeros(1,device='cuda'),torch.zeros(1,device='cuda'),
      video_eps=cv[:,c.video_start:c.video_stop],audio_eps=ca[:,:,c.audio_start:c.audio_stop],commit=True,
      make_prompt_anchor=make_anchor)
     if make_anchor:anchored_versions.add(version_at_start)
    else:commit_seconds=0.;cache_meta={'rows':runtime.rows,'skipped_final_chunk_commit':True}
    prefix_sha_after=[hashlib.sha256(z.cpu().numpy().tobytes()).hexdigest() for z in [hv[:,:c.video_start],ha[:,:,:c.audio_start]]]
    assert prefix_sha_after==prefix_sha_before
    commit={'chunk':ci,'version':version_at_start,'event_id':active['event_id'],'history_unchanged':True,
    'history_prefix_sha256':prefix_sha_after,'clean_commit_seconds':commit_seconds,
     'gpu_allocated_bytes':torch.cuda.memory_allocated(),'gpu_reserved_bytes':torch.cuda.memory_reserved(),
     'completed_seconds':time.perf_counter()-started,'cache':cache_meta,'restarts':restarts}
    commits.append(commit);append_txn({'event':'first_affected_chunk' if not any(t.get('event')=='first_affected_chunk' and t.get('version')==version_at_start for t in transactions) else 'chunk_committed',
     'version':version_at_start,'event_id':active['event_id'],'chunk':ci,'commit_monotonic_ns':time.monotonic_ns(),
     'submit_to_commit_seconds':((time.monotonic_ns()-active.get('submitted_monotonic_ns',ready_ns))/1e9)})
    event('online_chunk_committed',**commit)
    if media_pipe is not None:
     output=ChunkOutput(ci,ci==len(layout.chunks)-1,c.video_start,c.video_stop,c.audio_start,c.audio_stop,
      vcur.unsqueeze(0),acur.transpose(0,1).unsqueeze(0).contiguous())
     # A time-sliced Qwen encode calls unload_all_models(), which can move the
     # VAE patchers back to CPU while the pipeline object remains alive.  Make
     # device residency explicit at every commit before passing CUDA latents.
     torch.cuda.synchronize();reload_started=time.perf_counter()
     online_mm.load_models_gpu([video_vae.patcher,audio_vae.patcher]);torch.cuda.synchronize()
     reload_seconds=time.perf_counter()-reload_started;decode_started=time.perf_counter()
     media_pipe.on_chunk(output);torch.cuda.synchronize()
     media_events.append({'event':'chunk_decoded','chunk':ci,'seconds':time.perf_counter()-decode_started,
      'vae_reload_seconds':reload_seconds,
      'fragment_count':media_fragment_index,'gpu_allocated_bytes':torch.cuda.memory_allocated(),
      'gpu_reserved_bytes':torch.cuda.memory_reserved()})
     event('online_media_chunk_complete',**{k:v for k,v in media_events[-1].items() if k!='event'})
    if (args.online_fsm_autocomplete and active.get('version')==version_at_start and
     active.get('action_phase')=='transition' and not active.get('transition_committed')):
     # Do not recache or rewrite the just-committed transition history.  Only
     # the live text rows used by the next unpublished block are replaced.
     post_record=active.pop('post_record')
     old_inputs=active.pop('inputs');old_meta=active.pop('meta')
     assert old_inputs is inputs
     if not args.online_fsm_step_bridge:
      del old_inputs,old_meta,inputs
      gc.collect();torch.cuda.empty_cache()
     post_meta,post_inputs,_=inputs_for_record(768,1344,args.frames,post_record,
      f'online-v{version_at_start}-completed')
     active['meta']=post_meta;active['inputs']=post_inputs
     if args.online_fsm_step_bridge:
      active['bridge_transition_meta']=old_meta
      active['bridge_transition_inputs']=old_inputs
      active['bridge_chunk']=ci+1
     active['prompt']=active['post_prompt'];active['action_phase']='completed'
     active['transition_committed']=True
     state_row={'event':'director_state_committed','version':version_at_start,
      'event_id':active['event_id'],'transition_chunk':ci,'next_chunk':ci+1,
      'action_phase':'completed','history_rows':runtime.rows,
      'history_kv_rewritten':False,'extra_dit_for_state_switch':False,
      'post_text_len':active['post_text_len'],'step_bridge':args.online_fsm_step_bridge,
      'bridge_schedule':'transition NFE0-1; completed NFE2-3; clean completed' if args.online_fsm_step_bridge else None,
      'monotonic_ns':time.monotonic_ns()}
     append_txn(state_row);event('online_director_state_committed',**{k:v for k,v in state_row.items() if k not in ['event','monotonic_ns']})
    if args.online_fsm_step_bridge and active.get('bridge_chunk')==ci:
     del active['bridge_transition_inputs'],active['bridge_transition_meta'],active['bridge_chunk']
     gc.collect();torch.cuda.empty_cache()
    break

 if media_pipe is not None:
  torch.cuda.synchronize();finish_started=time.perf_counter();media_result=media_pipe.finish().to_dict();torch.cuda.synchronize()
  media_handle.flush();os.fsync(media_handle.fileno());media_handle.close()
  media_events.append({'event':'finish','seconds':time.perf_counter()-finish_started,
   'fragment_count':media_fragment_index,'result':media_result})
  (OUT/'live-media'/'DONE').write_text('complete\n')
 else:media_result=None
 encoder_stop.set()
 if encoder_thread is not None:encoder_thread.join()
 label=f'f{args.frames}-persistent-online-seed0'
 payload={'video':hv.cpu(),'audio':ha.cpu(),'seed':0,'frames':args.frames,'width':1344,'height':768,
  'steps':4,'video_shift':6.,'audio_shift':3.,'prompt_transactions':transactions,
  'commit_contracts':commits,'initial_and_context_noise_sha256':hashes}
 torch.save(payload,OUT/(label+'.pt'))
 REPORT.update(training_frames=args.frames,updates_completed=0,
  loaded_adapter=REPORT.get('loaded_adapter'),decode_selected_labels=[label],
  rollouts=[{'label':label,'latent_file':label+'.pt','seconds':time.perf_counter()-started,
   'prompt_transactions':transactions,'commits':commits}],
  persistent_online={'raw_event_path':str(raw_path),'transactions':transactions,'commits':commits,
   'rollout_seconds':time.perf_counter()-started,'latest_wins':True,'history_immutable':True,
   'latent_motion_anchor':args.online_latent_motion_anchor,
   'motion_anchor_strength':args.online_motion_anchor_strength,
   'prompt_anchor_video_tokens':args.online_prompt_anchor_video_tokens,
   'director_fsm_autocomplete':args.online_fsm_autocomplete,
   'async_cpu_encoder':args.online_async_cpu_encoder,'async_encoder_log':str(encoder_log_path),
   'control_bank':args.online_control_bank,
   'cache_copy_adastat_alpha':args.cache_copy_adastat_alpha,
   'cache_copy_scene_stat_only':args.cache_copy_scene_stat_only,'cache_copy_adastat_trace':adastat_trace,
   'online_media_stream':args.online_media_stream,'media_events':media_events,'media_result':media_result,
   'text_encoder':('pre-encoded audited H3 action bank selected by the Director from raw text' if args.online_control_bank else
    ('real H3 Qwen3-VL NVFP4 AWQ on CPU background thread; DiT never pauses for text encoding' if args.online_async_cpu_encoder else
     ('real H3 Qwen3-VL NVFP4 AWQ kept GPU-resident; kernels serialized with DiT' if args.online_encoder_resident else
     'real H3 Qwen3-VL NVFP4 AWQ, GPU time-sliced; media KV offloaded only during encoding')))})
 REPORT['memory_observed']=dict(memory)
 event('persistent_online_rollout_complete',rollout_seconds=time.perf_counter()-started,chunks=len(layout.chunks))

def persistent_cache_diagnostic(model,wrapped,memory,checkpoint_tag=None,training_update=None):
 """Untrained strict causal island: live text/current + persistent clean media KV."""
 from persistent_causal_cache import PersistentRuntimeCache
 schedule=[x.strip() for x in args.prompt_schedule.split(',') if x.strip()] or ['raise']
 input_map={};pack_map={}
 for case in dict.fromkeys(schedule):
  meta,case_inputs,case_pack=inputs_for(768,1344,args.frames,case=case)
  input_map[case]=case_inputs;pack_map[case]=case_pack
 first=input_map[schedule[0]];layout=first.layouts[0];layers=50
 runtime=PersistentRuntimeCache(layers,recent_chunks=args.cache_recent_chunks,sink_video_tokens=args.cache_sink_video_tokens)
 generator=torch.Generator(device='cuda').manual_seed(0)
 nv=torch.randn(layout.latent_shape,device='cuda',generator=generator)
 na=torch.randn(layout.audio_shape,device='cuda',generator=generator)
 cv=torch.randn(layout.latent_shape,device='cuda',generator=generator)
 ca=torch.randn(layout.audio_shape,device='cuda',generator=generator)
 hashes=[hashlib.sha256(z.cpu().numpy().tobytes()).hexdigest() for z in [nv,na,cv,ca]]
 hv=torch.zeros_like(nv);ha=torch.zeros_like(na)
 scene_stats=None;slow_stats=None;adastat_trace=[]
 grids=[torch.tensor([s*(1-i/4)/(1+(s-1)*(1-i/4)) for i in range(4)]+[0.],device='cuda') for s in [6.,3.]]
 started=time.perf_counter();records=[];commits=[]
 with torch.no_grad():
  for ci,base_chunk in enumerate(layout.chunks):
   case=schedule[min(ci,len(schedule)-1)];inputs=input_map[case];c=inputs.layouts[0].chunks[ci]
   assert (c.video_start,c.video_stop,c.audio_start,c.audio_stop)==(base_chunk.video_start,base_chunk.video_stop,base_chunk.audio_start,base_chunk.audio_stop)
   vcur=nv[:,c.video_start:c.video_stop].clone();acur=na[:,:,c.audio_start:c.audio_stop].clone()
   prefix_v=hashlib.sha256(hv[:,:c.video_start].cpu().numpy().tobytes()).hexdigest()
   prefix_a=hashlib.sha256(ha[:,:,:c.audio_start].cpu().numpy().tobytes()).hexdigest()
   for si in range(4):
    vt=grids[0][si].reshape(1);at=grids[1][si].reshape(1)
    pv,pa,seconds,cache_meta=_current_island_forward(meta,inputs,wrapped,runtime,ci,'noise',vcur,acur,vt,at)
    vcur=vcur+(grids[0][si]-grids[0][si+1])*(pv-vcur)/grids[0][si]
    acur=acur+(grids[1][si]-grids[1][si+1])*(pa-acur)/grids[1][si]
    records.append({'chunk':ci,'step':si,'case':case,'seconds':seconds,'history_cache_rows':cache_meta['rows']})
   hv[:,c.video_start:c.video_stop]=vcur;ha[:,:,c.audio_start:c.audio_stop]=acur
   # P3A changes only the visual latent copy used to derive committed K/V.
   # The published latent in hv remains bit-for-bit the denoised vcur.
   commit_v=vcur
   reduce_dims=(1,2,3);mu=vcur.float().mean(dim=reduce_dims,keepdim=True)
   std=vcur.float().std(dim=reduce_dims,keepdim=True).clamp_min(1e-5)
   if scene_stats is None:scene_stats=(mu.clone(),std.clone());slow_stats=(mu.clone(),std.clone())
   elif args.cache_copy_adastat_alpha>0:
    target_mu=.5*scene_stats[0]+.5*slow_stats[0];target_std=.5*scene_stats[1]+.5*slow_stats[1]
    normalized=(vcur.float()-mu)*(target_std/std)+target_mu
    commit_v=((1-args.cache_copy_adastat_alpha)*vcur.float()+args.cache_copy_adastat_alpha*normalized).to(vcur.dtype)
   before_mu=float(mu.mean());before_std=float(std.mean())
   cache_mu=float(commit_v.float().mean());cache_std=float(commit_v.float().std())
   adastat_trace.append({'chunk':ci,'alpha':args.cache_copy_adastat_alpha,'published_mean':before_mu,
    'published_std_mean':before_std,'cache_copy_mean':cache_mu,'cache_copy_std':cache_std})
   slow_stats=(.9*slow_stats[0]+.1*mu,.9*slow_stats[1]+.1*std)
   if c.clean_start is not None:
    _,_,commit_seconds,cache_meta=_current_island_forward(meta,inputs,wrapped,runtime,ci,'clean',commit_v,acur,
     torch.zeros(1,device='cuda'),torch.zeros(1,device='cuda'),
     video_eps=cv[:,c.video_start:c.video_stop],audio_eps=ca[:,:,c.audio_start:c.audio_stop],commit=True)
   else:
    commit_seconds=0.0;cache_meta={'rows':runtime.rows,'skipped_final_chunk_commit':True}
   unchanged=(prefix_v==hashlib.sha256(hv[:,:c.video_start].cpu().numpy().tobytes()).hexdigest()
    and prefix_a==hashlib.sha256(ha[:,:,:c.audio_start].cpu().numpy().tobytes()).hexdigest())
   assert unchanged
   commit={'chunk':ci,'case':case,'history_unchanged':True,'denoise_seconds':sum(x['seconds'] for x in records if x['chunk']==ci),
    'clean_commit_seconds':commit_seconds,'completed_seconds':time.perf_counter()-started,'cache':cache_meta}
   commits.append(commit);event('persistent_chunk_committed',**commit)
 suffix='' if checkpoint_tag is None else f'-{checkpoint_tag}'
 label=f'f{args.frames}-persistent-cache-scheduled-seed0{suffix}'
 payload={'video':hv.cpu(),'audio':ha.cpu(),'seed':0,'initial_and_context_noise_sha256':hashes,
  'frames':args.frames,'width':1344,'height':768,'steps':4,'video_shift':6.,'audio_shift':3.,
  'case':'scheduled','prompt_schedule':schedule,'commit_contracts':commits,
  'cache_policy':f'live text/current island; clean media KV only; sparse first-scene video sink K={args.cache_sink_video_tokens}; recent W={args.cache_recent_chunks}'}
 torch.save(payload,OUT/(label+'.pt'))
 if training_update is None:REPORT.update(training_frames=args.frames,updates_completed=0)
 REPORT['persistent_cache']={'schedule':schedule,'records':records,'commits':commits,
  'rollout_seconds':time.perf_counter()-started,'sink_video_tokens':args.cache_sink_video_tokens,'recent_chunks':args.cache_recent_chunks,
  'history_current_isolation':'history is read-only KV and has no query rows during current denoise/commit'}
 REPORT['cache_copy_adastat']={'alpha':args.cache_copy_adastat_alpha,'visual_only':True,
  'target':'equal blend of immutable scene stats and 0.9-decay slow EMA stats','published_latent_unchanged':True,
  'trace':adastat_trace}
 REPORT['memory_observed']=dict(memory)
 REPORT.setdefault('rollouts',[]).append({'label':label,'latent_file':label+'.pt','seconds':time.perf_counter()-started,
  'prompt_schedule':schedule,'noise_sha256':hashes,'training_update':training_update})
 event('persistent_cache_rollout_complete',rollout_seconds=time.perf_counter()-started,chunks=len(layout.chunks))

def fsm_transition_train(model,wrapped,names,memory):
 """Twenty-update gate specialized to the first/post completed-state blocks."""
 from persistent_causal_cache import PersistentRuntimeCache
 import math,types
 assert args.frames==73 and args.persistent_train_updates==20
 assert args.persistent_start_update==20 and args.persistent_load_adapter
 assert args.cache_recent_chunks==2 and args.cache_sink_video_tokens==1440
 assert not args.online_dual_bank and names and sum(n for _,n in names)==31539200
 core=model.base_model.model if hasattr(model,'base_model') else model
 original_prepare=core._prepare_cache_routing
 def prepare_readonly_checkpoint(self,**kwargs):
  if self.gradient_checkpointing and torch.is_grad_enabled() and not kwargs['update_past_key_values']:
   self.gradient_checkpointing=False
   try:return original_prepare(**kwargs)
   finally:self.gradient_checkpointing=True
  return original_prepare(**kwargs)
 core._prepare_cache_routing=types.MethodType(prepare_readonly_checkpoint,core)
 model.set_gradient_checkpointing(True,gc_step=1);model.train()
 trainable=[p for p in model.parameters() if p.requires_grad]
 optimizer=torch.optim.AdamW(trainable,lr=1e-5,betas=(.9,.999),weight_decay=0.,foreach=False)

 manifest=json.loads((ROOT/'e007_switch_teacher_manifest.json').read_text())
 fsm_bank=torch.load(ROOT/'outputs/e007-fsm-transition-conditioning.pt',map_location='cpu',weights_only=False)
 base_conditions=torch.load(ROOT/'outputs/conditioning.pt',map_location='cpu',weights_only=False)
 quality_conditions=torch.load(ROOT/'outputs/conditioning-quality-v2.pt',map_location='cpu',weights_only=False)
 scenes={'man-r4':base_conditions['raise'],'animal':quality_conditions['animal_motion']}
 prepared={}
 for split in ['train','held_out']:
  for item in manifest[split]:
   scene=scenes[item['scene']];transition=fsm_bank[item['action']]['transition'];completed=fsm_bank[item['action']]['completed']
   sm,si,_=inputs_for_record(768,1344,args.frames,scene,item['id']+'-scene')
   tm,ti,_=inputs_for_record(768,1344,args.frames,transition,item['id']+'-transition')
   cm,ci,_=inputs_for_record(768,1344,args.frames,completed,item['id']+'-completed')
   path=ROOT/item['run']/item['variant']/'latent.pt';payload=torch.load(path,map_location='cpu',weights_only=False)
   bv=minimax_h3_video_latent_t(int(item['prefix_frames']));ba=minimax_h3_audio_latent_t(float(item['prefix_frames'])/24.)
   # The archived teacher continuations contain 12 true latent rows after the
   # switch, not 17.  Take two real pre-switch blocks plus those 12 rows; never
   # pad/fabricate a post-target.  W2 at target chunk 3 still sees exactly the
   # prior scene block and the committed transition block.
   tv=payload['video'][:,bv-10:bv+12].contiguous();ta=payload['audio'][:,:,ba-58:ba+64].contiguous()
   assert tuple(tv.shape)==si.layouts[0].latent_shape and tuple(ta.shape)==si.layouts[0].audio_shape,(item['id'],tv.shape,ta.shape)
   prepared[item['id']]={'spec':item,'scene':(sm,si),'transition':(tm,ti),'completed':(cm,ci),
    'video':tv,'audio':ta,'source':str(path),'boundary_video_latent':bv,'boundary_audio_latent':ba}
 REPORT['fsm_transition_training_contract']={
  'parent_adapter':args.persistent_load_adapter,'updates':20,'lr':1e-5,'grad_clip':1.0,
  'train_ids':[x['id'] for x in manifest['train']],'held_out_ids':[x['id'] for x in manifest['held_out']],
  'held_out_used_for_updates':False,'deployment_graph':'flat FSM, external recache, internal no-recache, W2/K1440',
  'sequence':'scene chunks0-1; transition chunk2; completed target chunk3 (7 true teacher latent rows)',
  'post_target':'not available in archived teachers; no padding or duplicated rows; downstream drift is gated by W2/K1440 online rollout',
  'history':'updates 1-10 teacher clean; updates 11-20 Bernoulli 0.5 one-step self-resampled stop-gradient',
  'loss':'1.0 video velocity + .1 audio velocity + .25 first-two-video-row x0 Huber + .1 spatial-lowpass x0 Huber',
  'boundary_target':'teacher true next x0; never previous last row','teacher_sources':{k:v['source'] for k,v in prepared.items()}}

 def condition(entry,chunk):
  if chunk<=1:return entry['scene']
  if chunk==2:return entry['transition']
  return entry['completed']
 def rollout_eval(entry,label,seed):
  layout=entry['scene'][1].layouts[0];gen=torch.Generator(device='cuda').manual_seed(seed)
  nv=torch.randn(layout.latent_shape,device='cuda',generator=gen);na=torch.randn(layout.audio_shape,device='cuda',generator=gen)
  cv=torch.randn(layout.latent_shape,device='cuda',generator=gen);ca=torch.randn(layout.audio_shape,device='cuda',generator=gen)
  hv=torch.zeros_like(nv);ha=torch.zeros_like(na);runtime=PersistentRuntimeCache(50,recent_chunks=2,sink_video_tokens=1440)
  grids=[torch.tensor([s*(1-i/4)/(1+(s-1)*(1-i/4)) for i in range(4)]+[0.],device='cuda') for s in [6.,3.]]
  started=time.perf_counter();calls=[]
  with torch.no_grad():
   for chunk,c in enumerate(layout.chunks):
    meta,inputs=condition(entry,chunk);v=nv[:,c.video_start:c.video_stop].clone();a=na[:,:,c.audio_start:c.audio_stop].clone()
    for step in range(4):
     pv,pa,seconds,_=_current_island_forward(meta,inputs,wrapped,runtime,chunk,'noise',v,a,grids[0][step:step+1],grids[1][step:step+1])
     v=v+(grids[0][step]-grids[0][step+1])*(pv-v)/grids[0][step]
     a=a+(grids[1][step]-grids[1][step+1])*(pa-a)/grids[1][step];calls.append(seconds)
    hv[:,c.video_start:c.video_stop]=v;ha[:,:,c.audio_start:c.audio_stop]=a
    if c.clean_start is not None:_current_island_forward(meta,inputs,wrapped,runtime,chunk,'clean',v,a,
     torch.zeros(1,device='cuda'),torch.zeros(1,device='cuda'),video_eps=cv[:,c.video_start:c.video_stop],
     audio_eps=ca[:,:,c.audio_start:c.audio_stop],commit=True)
  out={'video':hv.cpu(),'audio':ha.cpu(),'frames':args.frames,'width':1344,'height':768,
   'seed':seed,'case':entry['spec']['id'],'action':entry['spec']['action'],'schedule':['scene','scene','transition','completed']}
  torch.save(out,OUT/(label+'.pt'));seconds=time.perf_counter()-started
  del runtime,nv,na,cv,ca,hv,ha,v,a,pv,pa;gc.collect();torch.cuda.empty_cache()
  return {'label':label,'seconds':seconds,'model_call_seconds':sum(calls),'seed':seed,'latent_file':label+'.pt'}

 eval_ids=['cup-state73','bigmotion-state85','animal-sit102'];REPORT['fsm_transition_evaluations']=[]
 for index,name in enumerate(eval_ids):REPORT['fsm_transition_evaluations'].append(rollout_eval(prepared[name],f'before-{name}',900+index))
 initial={n:p.detach().clone() for n,p in model.named_parameters() if p.requires_grad}
 rows=[];REPORT['training']=rows;gen=torch.Generator(device='cuda').manual_seed(20260909);started=time.perf_counter()
 train_entries=[prepared[x['id']] for x in manifest['train']]
 for update in range(1,21):
  entry=train_entries[(update-1)%len(train_entries)];target_chunk=3
  layout=entry['scene'][1].layouts[0];tv=entry['video'].cuda();ta=entry['audio'].cuda()
  runtime=PersistentRuntimeCache(50,recent_chunks=2,sink_video_tokens=1440)
  context_v=torch.randn(layout.latent_shape,device='cuda',generator=gen);context_a=torch.randn(layout.audio_shape,device='cuda',generator=gen)
  use_self=update>10 and bool(torch.rand((),device='cuda',generator=gen)<.5)
  with torch.no_grad():
   for chunk in range(target_chunk):
    meta,inputs=condition(entry,chunk);c=layout.chunks[chunk]
    hv=tv[:,c.video_start:c.video_stop];ha=ta[:,:,c.audio_start:c.audio_stop]
    if use_self:
     u=torch.empty((),device='cuda').uniform_(.03,.18,generator=gen);svh=(6*u/(1+5*u)).reshape(1);sah=(3*u/(1+2*u)).reshape(1)
     nvh=torch.randn(hv.shape,device='cuda',dtype=hv.dtype,generator=gen);nah=torch.randn(ha.shape,device='cuda',dtype=ha.dtype,generator=gen)
     hv,ha,_,_=_current_island_forward(meta,inputs,wrapped,runtime,chunk,'noise',(1-svh)*hv+svh*nvh,(1-sah)*ha+sah*nah,svh,sah)
     hv=hv.detach();ha=ha.detach()
    _current_island_forward(meta,inputs,wrapped,runtime,chunk,'clean',hv,ha,torch.zeros(1,device='cuda'),torch.zeros(1,device='cuda'),
     video_eps=context_v[:,c.video_start:c.video_stop],audio_eps=context_a[:,:,c.audio_start:c.audio_stop],commit=True)
  c=layout.chunks[target_chunk];clean_v=tv[:,c.video_start:c.video_stop];clean_a=ta[:,:,c.audio_start:c.audio_stop]
  u=torch.empty((),device='cuda').uniform_(.08,.92,generator=gen);sv=(6*u/(1+5*u)).reshape(1);sa=(3*u/(1+2*u)).reshape(1)
  nvv=torch.randn(clean_v.shape,device='cuda',dtype=clean_v.dtype,generator=gen);naa=torch.randn(clean_a.shape,device='cuda',dtype=clean_a.dtype,generator=gen)
  xtv=(1-sv)*clean_v+sv*nvv;xta=(1-sa)*clean_a+sa*naa
  optimizer.zero_grad(set_to_none=True);torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();t0=time.perf_counter()
  cm,ci=entry['completed'];pv,pa,model_seconds,_=_current_island_forward(cm,ci,wrapped,runtime,target_chunk,'noise',xtv,xta,sv,sa)
  vv=(pv-xtv)/sv;va=(pa-xta)/sa;tvv=(clean_v-xtv)/sv;tva=(clean_a-xta)/sa
  video_loss=(vv.float()-tvv.float()).square().mean();audio_loss=(va.float()-tva.float()).square().mean()
  boundary_loss=torch.nn.functional.smooth_l1_loss(pv[:,:,:2].float(),clean_v[:,:,:2].float())
  low_pred=torch.nn.functional.avg_pool3d(pv.float(),(1,4,4),(1,4,4));low_target=torch.nn.functional.avg_pool3d(clean_v.float(),(1,4,4),(1,4,4))
  low_loss=torch.nn.functional.smooth_l1_loss(low_pred,low_target)
  loss=video_loss+.1*audio_loss+.25*boundary_loss+.1*low_loss
  torch.cuda.synchronize();forward_seconds=time.perf_counter()-t0;loss.backward();torch.cuda.synchronize()
  grad=float(torch.nn.utils.clip_grad_norm_(trainable,1.));optimizer.step();torch.cuda.synchronize()
  assert math.isfinite(grad) and all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in trainable)
  row={'update':update,'sample':entry['spec']['id'],'target_chunk':target_chunk,'post_target_sampled':False,
   'self_resampled':use_self,'sigma_video':float(sv),'sigma_audio':float(sa),'velocity_video_mse':float(video_loss.detach()),
   'velocity_audio_mse':float(audio_loss.detach()),'first_two_rows_x0_huber':float(boundary_loss.detach()),
   'spatial_lowpass_x0_huber':float(low_loss.detach()),'loss':float(loss.detach()),'grad_norm_before_clip':grad,
   'model_seconds':model_seconds,'forward_seconds':forward_seconds,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),
   'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'elapsed_seconds':time.perf_counter()-started}
  rows.append(row);REPORT['updates_completed']=update
  if update%5==0:event('fsm_transition_training_checkpoint',**row,**memory)
  del runtime,tv,ta,context_v,context_a,clean_v,clean_a,nvv,naa,xtv,xta,pv,pa,vv,va,tvv,tva,low_pred,low_target,video_loss,audio_loss,boundary_loss,low_loss,loss
  gc.collect();torch.cuda.empty_cache()
 adapter={n:p.detach().cpu() for n,p in model.named_parameters() if p.requires_grad};torch.save(adapter,OUT/'adapter-fsm-transition-u020.pt')
 REPORT['adapter_update_max_abs']={n:float((p.detach()-initial[n]).abs().max()) for n,p in model.named_parameters() if p.requires_grad}
 model.eval()
 for index,name in enumerate(eval_ids):REPORT['fsm_transition_evaluations'].append(rollout_eval(prepared[name],f'after-{name}',900+index))
 REPORT['rollouts']=list(REPORT['fsm_transition_evaluations'])
 REPORT['training_frames']=args.frames
 REPORT['decode_selected_labels']=[x['label'] for x in REPORT['fsm_transition_evaluations']]
 REPORT['quality_claim']=False;REPORT['training_seconds']=time.perf_counter()-started
 event('fsm_transition_training_complete',updates=20,checkpoint='adapter-fsm-transition-u020.pt',training_seconds=REPORT['training_seconds'])

def switch_boundary_train(model,wrapped,names,memory):
 """Twenty-update U020 branch on real dense-continuation switch boundaries."""
 from persistent_causal_cache import PersistentRuntimeCache
 import math,types
 assert args.frames==56 and args.persistent_train_updates==20
 assert args.persistent_start_update==20 and args.persistent_load_adapter
 assert args.online_dual_bank and not args.online_recache_recent
 assert args.cache_recent_chunks==1 and names and sum(n for _,n in names)==31539200
 core=model.base_model.model if hasattr(model,'base_model') else model
 original_prepare=core._prepare_cache_routing
 def prepare_readonly_checkpoint(self,**kwargs):
  if self.gradient_checkpointing and torch.is_grad_enabled() and not kwargs['update_past_key_values']:
   self.gradient_checkpointing=False
   try:return original_prepare(**kwargs)
   finally:self.gradient_checkpointing=True
  return original_prepare(**kwargs)
 core._prepare_cache_routing=types.MethodType(prepare_readonly_checkpoint,core)
 model.set_gradient_checkpointing(True,gc_step=1);model.train()
 trainable=[p for p in model.parameters() if p.requires_grad]
 optimizer=torch.optim.AdamW(trainable,lr=8e-6,betas=(.9,.999),weight_decay=0.,foreach=False)

 manifest=json.loads((ROOT/'e007_switch_teacher_manifest.json').read_text())
 action_bank=torch.load(ROOT/'outputs/e007-switch-boundary-conditioning.pt',map_location='cpu',weights_only=False)
 base_conditions=torch.load(ROOT/'outputs/conditioning.pt',map_location='cpu',weights_only=False)
 quality_conditions=torch.load(ROOT/'outputs/conditioning-quality-v2.pt',map_location='cpu',weights_only=False)
 scenes={'man-r4':base_conditions['raise'],'animal':quality_conditions['animal_motion']}
 prepared={}
 for split in ['train','held_out']:
  for item in manifest[split]:
   scene=scenes[item['scene']];action=action_bank[item['action']]
   scene_record,scene_split=combine_bank_record(scene['prompt'],scene['positive'],'',None)
   action_record,action_split=combine_bank_record(scene['prompt'],scene['positive'],action['text'],action['positive'])
   sm,si,_=inputs_for_record(768,1344,args.frames,scene_record,item['id']+'-scene',text_segments=scene_split)
   am,ai,_=inputs_for_record(768,1344,args.frames,action_record,item['id']+'-action',text_segments=action_split)
   path=ROOT/item['run']/item['variant']/'latent.pt'
   payload=torch.load(path,map_location='cpu',weights_only=False)
   bv=minimax_h3_video_latent_t(int(item['prefix_frames']))
   ba=minimax_h3_audio_latent_t(float(item['prefix_frames'])/24.)
   tv=payload['video'][:,bv-5:bv+12].contiguous()
   ta=payload['audio'][:,:,ba-29:ba+64].contiguous()
   assert tuple(tv.shape)==si.layouts[0].latent_shape and tuple(ta.shape)==si.layouts[0].audio_shape,(item['id'],tv.shape,ta.shape)
   prepared[item['id']]={'spec':item,'scene':(sm,si),'action':(am,ai),'video':tv,'audio':ta,
    'source':str(path),'boundary_video_latent':bv,'boundary_audio_latent':ba}
 REPORT['switch_training_contract']={
  'parent_adapter':args.persistent_load_adapter,'parent_frozen_copy':True,'updates':20,
  'train_ids':[x['id'] for x in manifest['train']],'held_out_ids':[x['id'] for x in manifest['held_out']],
  'held_out_used_for_updates':False,'chunks':'5 video-latent rows / 17 output frames; W1 + target + post-target',
  'condition':'bootstrap scene-only flat; switch scene+matched action dual-bank; no history recache',
  'main_loss':'teacher data-ward velocity MSE, video .8/audio .2',
  'aux_loss':'0.1 SmoothL1 on spatially pooled first target clean-latent row vs teacher; never previous history row',
  'self_resampling':'rho 0 to .3; stop-gradient','teacher_sources':{k:v['source'] for k,v in prepared.items()}}

 def rollout_eval(entry,label,seed):
  sm,si=entry['scene'];am,ai=entry['action'];layout=si.layouts[0]
  gen=torch.Generator(device='cuda').manual_seed(seed)
  nv=torch.randn(layout.latent_shape,device='cuda',generator=gen);na=torch.randn(layout.audio_shape,device='cuda',generator=gen)
  cv=torch.randn(layout.latent_shape,device='cuda',generator=gen);ca=torch.randn(layout.audio_shape,device='cuda',generator=gen)
  hv=torch.zeros_like(nv);ha=torch.zeros_like(na);runtime=PersistentRuntimeCache(50,recent_chunks=1,sink_video_tokens=args.cache_sink_video_tokens)
  grids=[torch.tensor([s*(1-i/4)/(1+(s-1)*(1-i/4)) for i in range(4)]+[0.],device='cuda') for s in [6.,3.]]
  started=time.perf_counter();records=[]
  with torch.no_grad():
   for ci,c in enumerate(layout.chunks):
    meta,inputs=(sm,si) if ci==0 else (am,ai)
    v=nv[:,c.video_start:c.video_stop].clone();a=na[:,:,c.audio_start:c.audio_stop].clone()
    for step in range(4):
     pv,pa,seconds,_=_current_island_forward(meta,inputs,wrapped,runtime,ci,'noise',v,a,grids[0][step:step+1],grids[1][step:step+1])
     v=v+(grids[0][step]-grids[0][step+1])*(pv-v)/grids[0][step]
     a=a+(grids[1][step]-grids[1][step+1])*(pa-a)/grids[1][step];records.append(seconds)
    hv[:,c.video_start:c.video_stop]=v;ha[:,:,c.audio_start:c.audio_stop]=a
    if c.clean_start is not None:_current_island_forward(meta,inputs,wrapped,runtime,ci,'clean',v,a,
     torch.zeros(1,device='cuda'),torch.zeros(1,device='cuda'),video_eps=cv[:,c.video_start:c.video_stop],
     audio_eps=ca[:,:,c.audio_start:c.audio_stop],commit=True)
  out={'video':hv.cpu(),'audio':ha.cpu(),'frames':args.frames,'width':1344,'height':768,
   'seed':seed,'case':entry['spec']['id'],'action':entry['spec']['action']}
  torch.save(out,OUT/(label+'.pt'));seconds=time.perf_counter()-started
  del runtime,nv,na,cv,ca,hv,ha,v,a,pv,pa;gc.collect();torch.cuda.empty_cache()
  return {'label':label,'seconds':seconds,'model_call_seconds':sum(records),'seed':seed,'file':label+'.pt'}

 eval_ids=['cup-state73','bigmotion-state85','animal-sit102']
 REPORT['switch_evaluations']=[]
 for index,name in enumerate(eval_ids):
  REPORT['switch_evaluations'].append(rollout_eval(prepared[name],f'before-{name}',700+index))
 initial={n:p.detach().clone() for n,p in model.named_parameters() if p.requires_grad}
 rows=[];REPORT['training']=rows;gen=torch.Generator(device='cuda').manual_seed(20260909);started=time.perf_counter()
 train_entries=[prepared[x['id']] for x in manifest['train']]
 for update in range(1,21):
  entry=train_entries[(update-1)%len(train_entries)];target_chunk=1+(update%2)
  sm,si=entry['scene'];am,ai=entry['action'];layout=si.layouts[0]
  tv=entry['video'].cuda();ta=entry['audio'].cuda();runtime=PersistentRuntimeCache(50,recent_chunks=1,sink_video_tokens=args.cache_sink_video_tokens)
  context_v=torch.randn(layout.latent_shape,device='cuda',generator=gen);context_a=torch.randn(layout.audio_shape,device='cuda',generator=gen)
  rho=.3*update/20.;use_self=bool(torch.rand((),device='cuda',generator=gen)<rho)
  with torch.no_grad():
   for ci in range(target_chunk):
    meta,inputs=(sm,si) if ci==0 else (am,ai);c=layout.chunks[ci]
    hv=tv[:,c.video_start:c.video_stop];ha=ta[:,:,c.audio_start:c.audio_stop]
    if use_self:
     u=torch.empty((),device='cuda').uniform_(.03,.18,generator=gen);sv=(6*u/(1+5*u)).reshape(1);sa=(3*u/(1+2*u)).reshape(1)
     nvv=torch.randn(hv.shape,device='cuda',dtype=hv.dtype,generator=gen);naa=torch.randn(ha.shape,device='cuda',dtype=ha.dtype,generator=gen)
     hv,ha,_,_=_current_island_forward(meta,inputs,wrapped,runtime,ci,'noise',(1-sv)*hv+sv*nvv,(1-sa)*ha+sa*naa,sv,sa)
     hv=hv.detach();ha=ha.detach()
    _current_island_forward(meta,inputs,wrapped,runtime,ci,'clean',hv,ha,torch.zeros(1,device='cuda'),torch.zeros(1,device='cuda'),
     video_eps=context_v[:,c.video_start:c.video_stop],audio_eps=context_a[:,:,c.audio_start:c.audio_stop],commit=True)
  c=layout.chunks[target_chunk];clean_v=tv[:,c.video_start:c.video_stop];clean_a=ta[:,:,c.audio_start:c.audio_stop]
  u=torch.empty((),device='cuda').uniform_(.08,.92,generator=gen);sv=(6*u/(1+5*u)).reshape(1);sa=(3*u/(1+2*u)).reshape(1)
  nvv=torch.randn(clean_v.shape,device='cuda',dtype=clean_v.dtype,generator=gen);naa=torch.randn(clean_a.shape,device='cuda',dtype=clean_a.dtype,generator=gen)
  xtv=(1-sv)*clean_v+sv*nvv;xta=(1-sa)*clean_a+sa*naa
  optimizer.zero_grad(set_to_none=True);torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();t0=time.perf_counter()
  pv,pa,model_seconds,_=_current_island_forward(am,ai,wrapped,runtime,target_chunk,'noise',xtv,xta,sv,sa)
  vv=(pv-xtv)/sv;va=(pa-xta)/sa;tvv=(clean_v-xtv)/sv;tva=(clean_a-xta)/sa
  video_loss=(vv.float()-tvv.float()).square().mean();audio_loss=(va.float()-tva.float()).square().mean()
  low_pred=torch.nn.functional.avg_pool2d(pv[:,:,0].float(),4);low_target=torch.nn.functional.avg_pool2d(clean_v[:,:,0].float(),4)
  boundary_loss=torch.nn.functional.smooth_l1_loss(low_pred,low_target)
  loss=.8*video_loss+.2*audio_loss+.1*boundary_loss;torch.cuda.synchronize();forward_seconds=time.perf_counter()-t0
  loss.backward();torch.cuda.synchronize();grad=float(torch.nn.utils.clip_grad_norm_(trainable,1.));optimizer.step();torch.cuda.synchronize()
  assert math.isfinite(grad) and all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in trainable)
  row={'update':update,'sample':entry['spec']['id'],'target_chunk':target_chunk,'post_target_sampled':target_chunk==2,
   'self_resampled':use_self,'rho':rho,'sigma_video':float(sv),'sigma_audio':float(sa),'velocity_video_mse':float(video_loss.detach()),
   'velocity_audio_mse':float(audio_loss.detach()),'boundary_lowfreq_huber':float(boundary_loss.detach()),'loss':float(loss.detach()),
   'grad_norm_before_clip':grad,'model_seconds':model_seconds,'forward_seconds':forward_seconds,
   'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),
   'elapsed_seconds':time.perf_counter()-started}
  rows.append(row);REPORT['updates_completed']=update
  if update%5==0:event('switch_training_checkpoint',**row,**memory)
  del runtime,tv,ta,context_v,context_a,clean_v,clean_a,nvv,naa,xtv,xta,pv,pa,vv,va,tvv,tva,low_pred,low_target,video_loss,audio_loss,boundary_loss,loss
  gc.collect();torch.cuda.empty_cache()
 adapter={n:p.detach().cpu() for n,p in model.named_parameters() if p.requires_grad}
 torch.save(adapter,OUT/'adapter-switch-u020.pt')
 REPORT['adapter_update_max_abs']={n:float((p.detach()-initial[n]).abs().max()) for n,p in model.named_parameters() if p.requires_grad}
 model.eval()
 for index,name in enumerate(eval_ids):
  REPORT['switch_evaluations'].append(rollout_eval(prepared[name],f'after-{name}',700+index))
 REPORT['quality_claim']=False;REPORT['training_seconds']=time.perf_counter()-started
 event('switch_boundary_training_complete',updates=20,checkpoint='adapter-switch-u020.pt',training_seconds=REPORT['training_seconds'])

def persistent_cache_train(model,wrapped,names,memory):
 """Bounded causal adaptation on the exact persistent-cache deployment graph.

 History is materialized and committed under no_grad.  Only the current noisy
 chunk is predicted and supervised.  Self-resampled history is introduced
 gradually so the student learns to recover from its own deployment states.
 """
 from persistent_causal_cache import PersistentRuntimeCache
 import math
 assert args.frames==107,'The first causal-adaptation gate is fixed at 107 frames.'
 assert args.cache_recent_chunks==1,'W=2 is still over the single-card memory budget.'
 assert 1<=args.persistent_train_updates<=20,'At most twenty new updates per inspected gate.'
 assert args.persistent_start_update in [0,20]
 final_update=args.persistent_start_update+args.persistent_train_updates
 assert final_update in [20,40]
 if args.persistent_start_update:assert args.persistent_load_adapter
 assert args.fp8_mode=='none','Adaptation starts from the BF16 Turbo base; FP8 is a later deployment experiment.'
 assert names and sum(n for _,n in names)==31539200
 # Cached clean commits are no-grad. The trainable current read is also
 # cache-read-only, so checkpoint recompute cannot advance or rewrite K/V.
 # Narrow the upstream guard only for update_past_key_values=False.
 import types
 core=model.base_model.model if hasattr(model,'base_model') else model
 original_prepare=core._prepare_cache_routing
 def prepare_readonly_checkpoint(self,**kwargs):
  if self.gradient_checkpointing and torch.is_grad_enabled() and not kwargs['update_past_key_values']:
   self.gradient_checkpointing=False
   try:return original_prepare(**kwargs)
   finally:self.gradient_checkpointing=True
  return original_prepare(**kwargs)
 core._prepare_cache_routing=types.MethodType(prepare_readonly_checkpoint,core)
 model.set_gradient_checkpointing(True,gc_step=1)
 model.train()
 trainable=[p for p in model.parameters() if p.requires_grad]
 assert trainable and all(p.dtype==torch.float32 for p in trainable)
 optimizer=torch.optim.AdamW(trainable,lr=1e-5,betas=(.9,.999),weight_decay=0.,foreach=False)
 meta,inputs,pack=inputs_for(768,1344,args.frames,case='raise')
 layout=inputs.layouts[0]
 teacher_path=ROOT/'outputs/h3-dense-quality01/latent.pt'
 raw=torch.load(teacher_path,map_location='cpu',weights_only=False)['samples'].tensors
 teacher_v=raw[0][0,:,:pack.latent_t].contiguous().cuda()
 teacher_a=raw[1][0,:,:,:pack.audio_t].transpose(0,1).contiguous().cuda()
 assert tuple(teacher_v.shape)==layout.latent_shape and tuple(teacher_a.shape)==layout.audio_shape
 del raw;gc.collect()
 REPORT.update(training_frames=args.frames,updates_completed=0,
  adaptation_contract={
   'teacher':str(teacher_path),'teacher_scope':'one H3 dense seed0 raise trajectory; diagnostic, not broad generalization',
   'deployment_graph':f'live text/current query island reads persistent clean-media KV; W=1 + K={args.cache_sink_video_tokens} first-scene video sink',
   'loss_scope':'current target chunk only','history_gradient':'stopped','cache_gradient':'stopped',
   'clean_commit_sigma':0.0,'self_resampling':'one-step x0 history, stop-gradient; probability ramps 0 to 0.5',
   'activation_memory':'gradient checkpointing on read-only target path; mutating cache checkpoint remains forbidden',
   'loss_weighting':'token-normalized per-modality MSE, video 0.8 / audio 0.2',
   'optimizer':'AdamW lr=1e-5, rank16 attention qkv/out LoRA only','start_update':args.persistent_start_update,
   'new_updates_this_gate':args.persistent_train_updates,'final_update':final_update})
 rows=[];REPORT['training']=rows
 initial={n:p.detach().clone() for n,p in model.named_parameters() if p.requires_grad}
 training_started=time.perf_counter()
 generator=torch.Generator(device='cuda').manual_seed(20260908)
 for local_update in range(1,args.persistent_train_updates+1):
  update=args.persistent_start_update+local_update
  update_started=time.perf_counter();optimizer.zero_grad(set_to_none=True)
  # Begin short, then expose the target to the full seven-chunk horizon.
  horizon=3 if update<=5 else 5 if update<=12 else len(layout.chunks)
  target_chunk=1+((update-1)%(horizon-1))
  rho=min(.5,.5*update/20.)
  use_self=bool(torch.rand((),device='cuda',generator=generator)<rho)
  runtime=PersistentRuntimeCache(50,recent_chunks=1,sink_video_tokens=args.cache_sink_video_tokens)
  context_v=torch.randn(layout.latent_shape,device='cuda',generator=generator)
  context_a=torch.randn(layout.audio_shape,device='cuda',generator=generator)
  # Teacher-forced or self-resampled clean history is committed with no graph.
  with torch.no_grad():
   for ci in range(target_chunk):
    c=layout.chunks[ci]
    history_v=teacher_v[:,c.video_start:c.video_stop]
    history_a=teacher_a[:,:,c.audio_start:c.audio_stop]
    if use_self:
     u_h=torch.empty((),device='cuda').uniform_(.03,.18,generator=generator)
     sigma_v=(6*u_h/(1+5*u_h)).reshape(1);sigma_a=(3*u_h/(1+2*u_h)).reshape(1)
     noise_v=torch.randn(history_v.shape,device='cuda',dtype=history_v.dtype,generator=generator)
     noise_a=torch.randn(history_a.shape,device='cuda',dtype=history_a.dtype,generator=generator)
     xt_v=(1-sigma_v)*history_v+sigma_v*noise_v
     xt_a=(1-sigma_a)*history_a+sigma_a*noise_a
     history_v,history_a,_,_=_current_island_forward(meta,inputs,wrapped,runtime,ci,'noise',xt_v,xt_a,sigma_v,sigma_a)
     history_v=history_v.detach();history_a=history_a.detach()
    _,_,_,_=_current_island_forward(meta,inputs,wrapped,runtime,ci,'clean',history_v,history_a,
     torch.zeros(1,device='cuda'),torch.zeros(1,device='cuda'),
     video_eps=context_v[:,c.video_start:c.video_stop],audio_eps=context_a[:,:,c.audio_start:c.audio_stop],commit=True)
  c=layout.chunks[target_chunk]
  clean_v=teacher_v[:,c.video_start:c.video_stop];clean_a=teacher_a[:,:,c.audio_start:c.audio_stop]
  u=torch.empty((),device='cuda').uniform_(.05,.95,generator=generator)
  sigma_v=(6*u/(1+5*u)).reshape(1);sigma_a=(3*u/(1+2*u)).reshape(1)
  noise_v=torch.randn(clean_v.shape,device='cuda',dtype=clean_v.dtype,generator=generator)
  noise_a=torch.randn(clean_a.shape,device='cuda',dtype=clean_a.dtype,generator=generator)
  xt_v=(1-sigma_v)*clean_v+sigma_v*noise_v;xt_a=(1-sigma_a)*clean_a+sigma_a*noise_a
  torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();forward_started=time.perf_counter()
  pred_v,pred_a,model_seconds,_=_current_island_forward(meta,inputs,wrapped,runtime,target_chunk,'noise',xt_v,xt_a,sigma_v,sigma_a)
  video_loss=(pred_v.float()-clean_v.float()).square().mean()
  audio_loss=(pred_a.float()-clean_a.float()).square().mean()
  video_contribution=.8*video_loss;audio_contribution=.2*audio_loss;loss=video_contribution+audio_contribution
  assert bool(torch.isfinite(loss));torch.cuda.synchronize();forward_seconds=time.perf_counter()-forward_started
  backward_started=time.perf_counter();loss.backward();torch.cuda.synchronize();backward_seconds=time.perf_counter()-backward_started
  finite_norms=[float(p.grad.float().norm()) for p in trainable if p.grad is not None]
  assert len(finite_norms)==len(trainable) and all(math.isfinite(x) for x in finite_norms)
  assert any(float(p.grad.float().norm())>0 for n,p in model.named_parameters() if p.requires_grad and 'lora_B.' in n)
  grad_norm=float(torch.nn.utils.clip_grad_norm_(trainable,1.))
  optimizer_started=time.perf_counter();optimizer.step();torch.cuda.synchronize();optimizer_seconds=time.perf_counter()-optimizer_started
  row={'update':update,'target_chunk':target_chunk,'horizon_chunks':horizon,'self_resampled_history':use_self,
   'self_resampling_probability':rho,'sigma_video':float(sigma_v),'sigma_audio':float(sigma_a),
   'video_mse':float(video_loss.detach()),'audio_mse':float(audio_loss.detach()),'loss':float(loss.detach()),
   'video_weighted_contribution':float(video_contribution.detach()),'audio_weighted_contribution':float(audio_contribution.detach()),
   'model_forward_seconds':model_seconds,'forward_and_loss_seconds':forward_seconds,'backward_seconds':backward_seconds,
   'optimizer_seconds':optimizer_seconds,'grad_norm_before_clip':grad_norm,
   'gpu_peak_allocated_bytes':torch.cuda.max_memory_allocated(),'gpu_peak_reserved_bytes':torch.cuda.max_memory_reserved(),
   'update_seconds':time.perf_counter()-update_started,'training_elapsed_seconds':time.perf_counter()-training_started}
  rows.append(row);REPORT['updates_completed']=update
  event('persistent_fit_update',**row,**memory)
  del runtime,context_v,context_a,clean_v,clean_a,noise_v,noise_a,xt_v,xt_a,pred_v,pred_a,loss,video_loss,audio_loss,video_contribution,audio_contribution
  gc.collect();torch.cuda.empty_cache()
 adapter={n:p.detach().cpu() for n,p in model.named_parameters() if p.requires_grad}
 torch.save(adapter,OUT/f'adapter-u{final_update:03d}.pt')
 REPORT['adapter_update_max_abs']={n:float((p.detach()-initial[n]).abs().max()) for n,p in model.named_parameters() if p.requires_grad}
 model.eval();persistent_cache_diagnostic(model,wrapped,memory,
  checkpoint_tag=f'u{final_update:03d}',training_update=final_update)
 REPORT['quality_claim']=False
 event('persistent_training_gate_complete',updates=final_update,new_updates=args.persistent_train_updates,
  training_seconds=time.perf_counter()-training_started,checkpoint=f'u{final_update:03d}')

def compact_diagnostic(model,wrapped,memory):
 from compact_b_inference import CompactModel,current_error
 from text_condition_diagnostics import retime_text_kwargs,add_current_feedback_kwargs
 meta,inputs,pack=inputs_for(768,1344,args.frames,case='raise');layout=inputs.layouts[0]
 core=model.base_model.model if hasattr(model,'base_model') else model
 layers=len(core.blocks)
 assert layers==50
 REPORT.update(training_frames=args.frames,updates_completed=0,actual_layers=layers,
  compact_tolerance={'relative_L2':.01,'max_abs_relative_to_ref_max':.02},
  compact_validation=[],compact_plans={})
 if args.frames!=39:
  assert args.compact_history_chunks==1,'Long diagnostic is only authorized for fixed short GOP'
  if args.prompt_schedule:
   schedule=[x.strip() for x in args.prompt_schedule.split(',') if x.strip()]
   assert schedule
   input_map={};pack_map={};wrapped_map={};policy_map={};model_by_len={};cache_by_len={}
   for case in dict.fromkeys(schedule):
    _,case_inputs,case_pack=inputs_for(768,1344,args.frames,case=case)
    input_map[case]=case_inputs;pack_map[case]=case_pack
    text_len=int(case_inputs.text_lens[0])
    if text_len not in model_by_len:model_by_len[text_len]=CompactModel(wrapped,case_inputs.layouts[0],layers,max_history_chunks=1)
    if text_len not in cache_by_len:cache_by_len[text_len]={}
    wrapped_map[case]=model_by_len[text_len]
    policy_map[case]=(lambda cache:(lambda kw,lay,ci,si,sigma:add_current_feedback_kwargs(retime_text_kwargs(kw,sigma),lay,ci,cache)))(cache_by_len[text_len])
   label=f'f{args.frames}-B-shortgop1-scheduled-seed0'
   row=scheduled_reference_rollout(meta,input_map,wrapped_map,0,label,schedule,policy_map)
   REPORT['compact_rollout_records']={str(text_len):model.records for text_len,model in model_by_len.items()}
   REPORT['compact_plans']={str(text_len):{str(ci):p.report for ci,p in model.plans.items()} for text_len,model in model_by_len.items()}
   REPORT['compact_policy']='fixed short GOP + per-chunk state prompt schedule + immutable committed history'
   REPORT['memory_observed']=dict(memory)
   event('scheduled_long_rollout_complete',rollout_seconds=row['seconds'],chunks=len(input_map[schedule[0]].layouts[0].chunks),updates=0)
   return
  compact=CompactModel(wrapped,layout,layers,max_history_chunks=1,include_anchor=args.compact_anchor);cache={}
  def long_policy(kw,lay,ci,si,sigma):return add_current_feedback_kwargs(retime_text_kwargs(kw,sigma),lay,ci,cache)
  continuity_suffix='-carry' if args.latent_boundary_carry else ''
  if args.latent_appearance_anchor>0:continuity_suffix+=f'-mean{args.latent_appearance_anchor:g}'
  label=f'f{args.frames}-B-shortgop1{"-anchor" if args.compact_anchor else ""}{continuity_suffix}-raise-seed0'
  row=reference_rollout(meta,inputs,compact,0,label,policy=long_policy,
   metadata={'case':'raise','prompt':pack.prompt,'text_len':inputs.text_lens[0],'frames':args.frames})
  REPORT['compact_rollout_records']=compact.records
  REPORT['compact_plans']={str(ci):p.report for ci,p in compact.plans.items()}
  REPORT['compact_policy']=('fixed anchor GOP: text + first clean anchor + one previous clean chunk + current noise'
   if args.compact_anchor else 'fixed short GOP: text + one previous clean chunk + current noise')
  REPORT['memory_observed']=dict(memory)
  event('compact_long_rollout_complete',rollout_seconds=row['seconds'],chunks=len(layout.chunks),updates=0)
  return
 # Existing B student output supplies earlier history for the isolated middle
 # probe; this is not a teacher and is never passed to the final rollout.
 old=torch.load(ROOT/'outputs/native-text01/f39-textB-seed0.pt',map_location='cpu',weights_only=True)
 gen=torch.Generator(device='cuda').manual_seed(0)
 nv=torch.randn(layout.latent_shape,device='cuda',generator=gen);na=torch.randn(layout.audio_shape,device='cuda',generator=gen)
 cv=torch.randn(layout.latent_shape,device='cuda',generator=gen);ca=torch.randn(layout.audio_shape,device='cuda',generator=gen)
 actual_hashes=[hashlib.sha256(z.cpu().numpy().tobytes()).hexdigest() for z in [nv,na,cv,ca]]
 assert actual_hashes==old['initial_and_context_noise_sha256']
 compact=CompactModel(wrapped,layout,layers,max_history_chunks=args.compact_history_chunks,include_anchor=args.compact_anchor);cache={}
 class Captured(Exception):pass
 all_passed=True
 with torch.no_grad():
  for ci in [0,1]:
   c=layout.chunks[ci];xv=torch.zeros_like(nv);xa=torch.zeros_like(na)
   xv[:,c.video_start:c.video_stop]=nv[:,c.video_start:c.video_stop]
   xa[:,:,c.audio_start:c.audio_stop]=na[:,:,c.audio_start:c.audio_stop]
   hv=torch.zeros_like(nv);ha=torch.zeros_like(na)
   hv[:,:c.video_start]=old['video'][:,:c.video_start].cuda();ha[:,:,:c.audio_start]=old['audio'][:,:,:c.audio_start].cuda()
   captured={}
   def capture(**kw):
    captured.update(add_current_feedback_kwargs(retime_text_kwargs(kw,1.),layout,ci,cache));raise Captured()
   ts=torch.ones(len(layout.chunks),device='cuda')
   try:meta._causal_packed_forward(capture,inputs,video_xts=[xv],audio_xts=[xa],video_context=[hv],audio_context=[ha],
     video_eps=[cv],audio_eps=[ca],video_timesteps=[ts],audio_timesteps=[ts])
   except Captured:pass
   assert captured
   # Cold call then one repeated warm measurement per shape; retain both.
   previous_full=None
   for repeat in range(2):
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();begin=time.perf_counter()
    full=wrapped(**captured);torch.cuda.synchronize();full_seconds=time.perf_counter()-begin
    full_peak={'allocated':torch.cuda.max_memory_allocated(),'reserved':torch.cuda.max_memory_reserved()}
    small=compact(**captured)
    errors=current_error(full,small,captured,[c.noise_start,c.noise_start+c.rows])
    row={'chunk':ci,'repeat':repeat,'warm_repeat':repeat==1,'full_seconds':full_seconds,
     'full_peak_bytes':full_peak,'compact':compact.records[-1],'errors':errors}
    if previous_full is not None:row['full_repeat_noise']=current_error(previous_full,full,captured,[c.noise_start,c.noise_start+c.rows])
    REPORT['compact_validation'].append(row);REPORT['compact_plans'][str(ci)]=compact.plans[ci].report;save()
    passed=all(v['relative_L2']<=.01 and v['max_abs_relative_to_ref_max']<=.02 for v in errors.values())
    event('compact_validation',chunk=ci,repeat=repeat,passed=passed,full_seconds=full_seconds,
     compact_seconds=compact.records[-1]['call_seconds'],errors=errors)
    all_passed=all_passed and passed
    if repeat==0:previous_full=full
    else:previous_full=None
    del full,small
   del captured,xv,xa,hv,ha
  REPORT['compact_numerical_check_passed']=all_passed
  REPORT['compact_policy']=('fixed short GOP: text + one previous clean chunk + current noise'
   if args.compact_history_chunks==1 else
   'jump-island visual validation continues despite numerical tolerance failure')
  del old,nv,na,cv,ca;gc.collect();torch.cuda.empty_cache()
  # Fresh deterministic rollout: only its own preceding predictions enter history.
  def policy(kw,lay,ci,si,sigma):return add_current_feedback_kwargs(retime_text_kwargs(kw,sigma),lay,ci,cache)
  compact.records=[]
  label=('f39-B-shortgop1-raise-seed0' if args.compact_history_chunks==1 else 'f39-B-compact-raise-seed0')
  row=reference_rollout(meta,inputs,compact,0,label,policy=policy,
   metadata={'case':'raise','prompt':pack.prompt,'text_len':inputs.text_lens[0],'frames':args.frames})
  assert row['noise_sha256']==actual_hashes
  REPORT['compact_rollout_records']=compact.records
  REPORT['compact_plans']={str(ci):p.report for ci,p in compact.plans.items()}
  REPORT['memory_observed']=dict(memory)
  event('compact_rollout_complete',rollout_seconds=row['seconds'],updates=0)

def main():
 torch.set_num_threads(8)
 audio_roundtrip();header_check()
 if args.mode in ['persistent-cache-diagnostic','persistent-online-diagnostic']:
  from persistent_causal_cache import strict_mask_fixture,ledger_fixture
  REPORT['strict_isolation_fixture']=strict_mask_fixture()
  REPORT['cache_ledger_fixture']=ledger_fixture()
  _install_cached_flash_attention()
  REPORT['cached_flash_fixture']=_cached_flash_fixture()
  if args.online_dual_bank:
   _install_dual_bank_cached_attention()
   REPORT['dual_bank_flash_fixture']=_dual_bank_flash_fixture()
  event('persistent_cache_fixtures_passed',history_max_diff=REPORT['strict_isolation_fixture']['history_max_diff'],
   current_text_response=REPORT['strict_isolation_fixture']['current_response_to_text_control_max_abs'],
   flash_relative_L2=REPORT['cached_flash_fixture']['relative_L2'])
 if args.mode=='compact-diagnostic':
  from compact_b_inference import gpu_fixture
  REPORT['compact_gpu_fixture']=gpu_fixture();save()
  gc.collect();torch.cuda.empty_cache();event('compact_gpu_fixture_passed',result=REPORT['compact_gpu_fixture'])
 if args.mode=='text-diagnostic':
  from text_condition_diagnostics import gpu_fixture
  import signal
  def fixture_timeout(signum,frame):raise TimeoutError('B GPU fixture exceeded 300 seconds')
  old=signal.signal(signal.SIGALRM,fixture_timeout);signal.alarm(300)
  try:REPORT['feedback_gpu_fixture']=gpu_fixture()
  except Exception as e:REPORT['feedback_gpu_fixture']={'passed':False,'error':repr(e),'traceback':traceback.format_exc()}
  finally:signal.alarm(0);signal.signal(signal.SIGALRM,old)
  gc.collect();torch.cuda.empty_cache();event('feedback_gpu_fixture_finished',result=REPORT['feedback_gpu_fixture'])
 if args.mode=='preflight':tiny()
 else:one_step()
 REPORT['status']='complete';save()

if __name__=='__main__':
 try:main()
 except BaseException as e:
  REPORT['status']='failed';REPORT['error']=repr(e);REPORT['traceback']=traceback.format_exc();save();traceback.print_exc();sys.exit(1)
