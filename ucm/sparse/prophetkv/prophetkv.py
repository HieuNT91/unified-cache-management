"""Selective recomputation of a cached prompt: select once before layer 0, then repair the selected positions.

One sparse object serves every cached method (runner.config.METHODS); runner.worker.configure sets the method and
ratio between requests. Selection: runtime.select_positions. Attention of the repaired rows: attention.install.
"""
import torch
from ucm.sparse.blend.blend import Blend, ReqMeta
from .selection import RequestState
from .prefill import PrefillProgress, prefill_step
from .runtime import select_positions

METHODS = ('prophetkv', 'cacheblend', 'treekv', 'epic', 'infoflow', 'treekv_noqm', 'treekv_nomask', 'prophetkv_mask',
           'treekv_qread', 'treekv_nos4', 'treekv_topk', 'treekv_sqm2', 'treekv_sqm4', 'treekv_sqm8', 'treekv_link',
           'treekv_qmlast', 'treekv_qmstat', 'treekv_rows', 'treekv_qc', 'treekv_qcl')
SOFT_QUESTION = {'treekv_sqm2': 2.0, 'treekv_sqm4': 4.0, 'treekv_sqm8': 8.0}  # stale-key logit penalty (nats)
MASKED = ('treekv', 'treekv_noqm', 'prophetkv_mask', 'treekv_link', 'treekv_qmlast', 'treekv_qmstat', 'treekv_rows', 'treekv_qc', 'treekv_qcl') + tuple(SOFT_QUESTION)  # RMASK while the prompt is computed
QUESTION_MASKED = ('treekv', 'prophetkv_mask', 'treekv_link', 'treekv_qmlast', 'treekv_qmstat', 'treekv_rows', 'treekv_qc', 'treekv_qcl') + tuple(SOFT_QUESTION)

class ProphetKV(Blend):
    def __init__(self,config,role):
        cfg=config.kv_transfer_config.kv_connector_extra_config['ucm_sparse_config']
        cfg.setdefault('Blend',cfg['ProphetKV'])  # connector compatibility with UCM 0.3
        super().__init__(config,role)
        self.num_layers=config.model_config.hf_config.num_hidden_layers
        self.model_config_hf=config.model_config.hf_config
        self.configure(self.blend_config['method'],self.blend_config['ratio'])
        self.audit=self.blend_config.get('component_audit',False)
        # TreeKV's link strength is recorded while chunks are constructed (populate requests, outside TTFT).
        self.record_link_strength=self.blend_config.get('record_link_strength',False)
        self._mask_allowed=None
        self.request_state=RequestState()
        self.active=False
        self.pending_audit=None
        self.layer_index=0
        self.prefill_state=None
        self.compute_meta={}

    def configure(self,method,ratio):
        if method not in METHODS or not 0<=ratio<=1:
            raise ValueError('Unknown cached method or ratio outside [0, 1]')
        self.method,self.ratio=method,ratio

    @property
    def masks(self):
        """RMASK (and, for QUESTION_MASKED, the question mask) while the prompt is computed (attention.py): treekv and
        the diagnostic variants treekv_noqm and prophetkv_mask; treekv_nomask keeps plain positional attention."""
        return self.method in MASKED

    @property
    def question_mask(self):
        """Without it (treekv_noqm) the prompt-suffix rows attend every key."""
        return self.method in QUESTION_MASKED

    @property
    def last_row_free(self):
        """treekv_qmlast: the question mask covers every prompt-suffix row but the last one, the row that produces
        the first answer token, which attends every key (plain positional attention)."""
        return self.method in ('treekv_qmlast', 'treekv_qcl')

    @property
    def question_penalty(self):
        """Soft question mask (treekv_sqm*): the stale context keys stay visible to the prompt-suffix rows with their
        logits lowered by this many nats; None for the hard mask (stale keys hidden)."""
        return SOFT_QUESTION.get(self.method)

    def build_sparse_meta(self, scheduler_output, requests, input_batch, attn_metadata):
        self.active=False;self.pending_audit=None;self.layer_index=0
        if isinstance(attn_metadata, dict):
            attn_metadata=next(iter(attn_metadata.values()))
        self.attn_metadata=attn_metadata
        self.blend_req_metas.reset_blend_meta(self.forward_mask, attn_metadata, scheduler_output)
        if len(scheduler_output.num_scheduled_tokens)!=1:
            raise RuntimeError('One request per worker is supported')
        rid,count=next(iter(scheduler_output.num_scheduled_tokens.items()))
        worker_request=requests[rid]
        start=worker_request.num_computed_tokens
        is_prefill,_=prefill_step(start,count,len(worker_request.prompt_token_ids))
        if not is_prefill:
            return self.blend_req_metas
        dispatch=scheduler_output.kv_connector_metadata.request_meta.get(rid)
        if self.request_state.pending is not None:
            self.request=self.request_state.take(rid)
            b=self.request.boundaries
            if len(worker_request.prompt_token_ids)!=b[-1] or start!=b[1]:
                raise RuntimeError('Cached request prefix/layout mismatch')
            chunks=[] if dispatch is None else dispatch.chunks_meta
            hits=[hit for chunk in chunks for hit in chunk.store_hits]
            if (not chunks or chunks[0].start_token_dix!=b[1] or
                    len(hits)*self.block_size!=b[-2]-b[1] or not all(hits)):
                raise RuntimeError('Incomplete context cache hits')
            blocks=worker_request.block_ids[0]
            if len(blocks)*self.block_size<b[-1]:
                raise RuntimeError('Full prompt KV slots must be reserved before probing')
            if dispatch.load_block_ids[1]!=list(blocks[:b[-2]//self.block_size]):
                raise RuntimeError('Cache load does not cover the complete context exactly once')
            self.prompt_token_ids=tuple(worker_request.prompt_token_ids)
            self.prompt_blocks=tuple(blocks[:(b[-1]+self.block_size-1)//self.block_size])
            self.prefill_state=PrefillProgress(b[1],b[-2],b[-1])
            self.coverage_selected=None
            self.req=ReqMeta(request_id=rid,prefix_len=b[1],prefix_blk_len=b[1]//self.block_size,
                chunks_len=b[-2]-b[1],chunk_hit_mask=hits,need_blend=True)
        if (self.prefill_state is None and ':populate:' in rid and start == 0
                and count == len(worker_request.prompt_token_ids) and self.record_link_strength):
            # Construction of one reusable chunk (outside TTFT): record its link strength for TreeKV's tree.
            from .selection import F3Recorder
            hf=self.model_config_hf
            self.f3rec = F3Recorder(tuple(worker_request.prompt_token_ids),
                getattr(hf,'head_dim',hf.hidden_size//hf.num_attention_heads), self.num_layers)
        if self.prefill_state is None:
            # Offline construction and warmup are dense, single-step requests.
            return self.blend_req_metas
        if self.request.request_id!=rid:
            raise RuntimeError('Stale prefill request state')
        if tuple(worker_request.block_ids[0][:len(self.prompt_blocks)])!=self.prompt_blocks:
            raise RuntimeError('KV mapping changed during prefill; preemption is unsupported')
        if dispatch is None or tuple(dispatch.full_block_ids[:len(self.prompt_blocks)])!=self.prompt_blocks:
            raise RuntimeError('Missing persistent connector block mapping')
        self.active=True
        self.step_start=start;self.step_end=start+count
        self.full_slots=attn_metadata.slot_mapping.clone().long()
        self.prefix_blocks=attn_metadata.block_table[0][:self.req.prefix_blk_len].clone().long()
        self.blend_req_metas.requests=[self.req]
        return self.blend_req_metas

    def prepare_step(self, positions):
        """Probe before any repair, then compact this original-position range."""
        if not self.active:
            return None
        if self.coverage_selected is None:
            self.coverage_selected=select_positions(self)
            self.prefill_state.select_once(self.coverage_selected.cpu().tolist())
        expected=self.prefill_state.step(self.step_start,self.step_end-self.step_start)
        self.step_positions=torch.tensor(expected,device=positions.device,dtype=positions.dtype)
        if not torch.equal(positions,torch.arange(self.step_start,self.step_end,device=positions.device)):
            raise RuntimeError('Scheduled positions changed')
        mask=torch.isin(positions,self.step_positions)
        meta=self.blend_req_metas
        meta.compute_mask.copy_(mask)
        removed=len(positions)-len(expected)
        meta.update_query_lens(0,removed)
        meta.update_need_re_index(removed!=0)
        if removed:
            self._update_attn_metadata()
            # FlashAttention's prebuilt AOT plan describes the unfiltered Q
            # count. Let the backend schedule the compact query itself.
            self.attn_metadata.scheduler_metadata=None
        self.selection_diagnostics.append(dict(kind='prefill_step',request_id=self.request.request_id,
            start=self.step_start,end=self.step_end,scheduled_tokens=len(positions),
            recomputed_tokens=len(expected),no_forward=not expected,
            prefill_complete=self.step_end==self.request.boundaries[-1]))
        if not expected:
            # Explicitly record all empty layer sets without invoking QKV/FFN.
            for i in range(self.num_layers):
                self.record_layer(f'model.layers.{i}.self_attn.attn',self.step_positions)
        return mask

    def mask_allowed(self,device):
        """Context positions the masked suffix may attend: chunk 0 (the exact prefix) and the recomputed positions."""
        rid=self.request.request_id
        if self._mask_allowed is None or self._mask_allowed[0]!=rid:
            b=self.request.boundaries
            allowed=torch.cat((torch.arange(b[1],device=device),self.coverage_selected.to(device).long())).unique(sorted=True)
            self._mask_allowed=(rid,allowed)
        return self._mask_allowed[1]

    def mask_plans(self,device,kv_rows):
        """TreeKV's RMASK and question-mask plans depend only on the step's positions, the boundaries and the
        selection, so they are built at the first layer of a step and reused by every later layer."""
        from .attention import rmask_plan, suffix_plan
        key=(self.request.request_id,self.step_start,self.step_end,kv_rows)
        if getattr(self,'_mask_plans',None) is None or self._mask_plans[0]!=key:
            b=self.request.boundaries
            self._mask_plans=(key,(rmask_plan(self.fusion_positions,b,self.coverage_selected,kv_rows),
                                   suffix_plan(self.fusion_positions,b,self.mask_allowed(device),
                                               self.question_penalty is not None or self.method=='treekv_qmstat',
                                               self.last_row_free)))
        return self._mask_plans[1]

    def record_layer(self,name,positions):
        if not torch.equal(positions,self.step_positions):
            raise RuntimeError('Layer selected-set mismatch')
        self.selection_diagnostics.append(dict(kind='layer_counts',layer=name,
            request_id=self.request.request_id,start=self.step_start,end=self.step_end,
            selected_positions=positions.detach().clone(),selected_set_verified=True,
            projection_tokens=len(positions),attention_tokens=len(positions),ffn_tokens=len(positions)))

    def request_finished_in_worker(self,request_id):
        if self.request_state.pending is not None and self.request_state.pending.request_id==request_id:
            self.request_state.pending=None
        if getattr(self,'request',None) is not None and self.request.request_id==request_id:
            self.prefill_state=None;self.active=False;self.pending_audit=None
            self.layer_index=0
            self.blend_req_metas.requests.clear()
            for name in ('request','req','prompt_token_ids','prompt_blocks','coverage_selected',
                         'step_positions','full_slots','prefix_blocks','current_positions',
                         'fusion_positions','fusion_slots','fusion_zero','fusion_q_len',
                         'fusion_k_len','skipped_slots','attn_metadata','_mask_plans'):
                setattr(self,name,None)
        if hasattr(self,'connector'):
            self.connector.retire_worker_request(request_id)

    def layer_begin(self,positions,hidden_states,residual):
        self.layer_index+=1
        self.current_positions=positions
        self.projection_count=len(positions)
        return positions,hidden_states,residual

    def attention_begin(self,query,key,value,layer_name,forward_context,output=None,
                        phase=None,k_hash=None,decode_ql_nope=None,decode_q_pe=None):
        f3rec=getattr(self,'f3rec',None)
        if f3rec is not None:
            if f3rec.add_layer(int(layer_name.split('.')[2]),query,key):
                if not hasattr(self,'link_store'):self.link_store={}
                self.link_store[f3rec.key]=f3rec.result();self.f3rec=None
            return query,key,value,output
        if not self.active:return query,key,value,output
        from .attention import install
        install(forward_context.no_compile_layers[layer_name],self)
        self.fusion_positions=self.current_positions.contiguous()
        length=self.step_end
        pos=torch.arange(length,device=query.device)
        blocks=self.attn_metadata.block_table[0].long()
        self.fusion_slots=blocks[pos//self.block_size]*self.block_size+pos%self.block_size
        self.fusion_zero=torch.zeros(1,device=query.device,dtype=torch.int32)
        self.fusion_q_len=torch.tensor([len(query)],device=query.device,dtype=torch.int32)
        self.fusion_k_len=torch.tensor([length],device=query.device,dtype=torch.int32)
        slots=self.attn_metadata.slot_mapping.clone().long()
        self.skipped_slots=self.full_slots[~torch.isin(self.full_slots,slots)]
        event=dict(kind='layer_counts',layer=layer_name,request_id=self.request.request_id,
            projection_tokens=self.projection_count,attention_tokens=len(query),ffn_tokens=len(query),
            prefix_tokens=self.req.prefix_len,fresh_suffix_tokens=self.request.boundaries[-1]-self.request.boundaries[-2],skipped_tokens=len(self.skipped_slots))
        self.record_layer(layer_name,self.current_positions)
        event['selected_set_verified']=True
        if self.audit:
            cache=forward_context.no_compile_layers[layer_name].kv_cache[forward_context.virtual_engine]
            event['kind']='fusion_audit'
            self.pending_audit=(slots,key.clone(),value.clone(),
                cache[:,self.skipped_slots//self.block_size,self.skipped_slots%self.block_size].clone(),
                cache[:,self.prefix_blocks].clone(),event)

        return query,key,value,output

    def attention_finished(self,query,key,value,attn_output,layer_name,forward_context,phase=None):
        if self.pending_audit is None:return
        slots,k,v,skipped,prefix,event=self.pending_audit
        cache=forward_context.no_compile_layers[layer_name].kv_cache[forward_context.virtual_engine]
        written=cache[:,slots//self.block_size,slots%self.block_size]
        checks=dict(k_write_verified=torch.equal(written[0],k.reshape_as(written[0])),
            v_write_verified=torch.equal(written[1],v.reshape_as(written[1])),
            skipped_preserved=torch.equal(cache[:,self.skipped_slots//self.block_size,self.skipped_slots%self.block_size],skipped),
            prefix_preserved=torch.equal(cache[:,self.prefix_blocks],prefix),
            suffix_verified=torch.equal(self.fusion_positions[self.fusion_positions>=self.request.boundaries[-2]],torch.arange(
                min(self.step_end,max(self.step_start,self.request.boundaries[-2])),self.step_end,device=k.device)))
        if not all(checks.values()):raise RuntimeError('K/V write/preservation audit failed')
        event.update(checks)
        self.selection_diagnostics.append(event);self.pending_audit=None
