"""Box-conditioned packing around native MiniMax-H3 blocks, with sequence-parallel inference."""
from collections import OrderedDict
import math
from copy import deepcopy
from pathlib import Path
import bootstrap  # noqa: F401  (adds the bundled sources to sys.path)
import torch
from torch import nn
from diffsynth.pipelines.minimax_h3_audio_video import MiniMaxH3Pipeline, ModelConfig, MiniMaxH3Unit_PackedSequenceBuilder
from diffsynth.diffusion.training_module import DiffusionTrainingModule
from diffsynth.models.minimax_h3_dit import patchify_video, unpatchify_video, _modulate_scale_shift
from solarwm.backends.minimax_h3.distributed import (
    get_sp_size, get_sp_rank, contiguous_packed_bounds, register_sequence_length, sequence_all_gather,
)
from attention import ParallelBlock
from regional_attention import regional_mask
from stage1_attention import stage1_mask, REFERENCE
from stage1_data import truncate_labels
from h3_model import TARGETS, split_qkv
from h3_precision import restore_fp32_parameters, install_precision_casts


def load_model(root, stage, rank=128, *, max_additional_tokens=512, max_objects=512,
               prune_unused_scene_streams=False):
    """Build the H3 DiT with empty LoRA adapters; the DMD student weights are loaded by the caller."""
    paths = sorted((Path(root)/'Ref2VA/transformer').glob('model*.safetensors'))
    pipe = MiniMaxH3Pipeline.from_pretrained(torch_dtype=torch.bfloat16, device='cpu',
        model_configs=[ModelConfig(path=[str(p) for p in paths])], processor_config=None)
    dit = pipe.dit.requires_grad_(False)
    restore_fp32_parameters(dit, paths)
    install_precision_casts(dit)
    split_qkv(dit)
    helper = DiffusionTrainingModule()
    dit = helper.add_lora_to_model(dit, TARGETS, rank, lora_alpha=rank, upcast_dtype=torch.bfloat16)
    # PEFT may auto-promote adapter storage; the live weights must remain BF16.
    for p in dit.parameters():
        if p.requires_grad:
            p.data = p.data.to(torch.bfloat16)
    return BoxModel(dit, stage, max_additional_tokens=max_additional_tokens, max_objects=max_objects,
                    prune_unused_scene_streams=prune_unused_scene_streams)


class BoxModel(nn.Module):
    def __init__(self, dit, stage, *, max_additional_tokens=0, max_objects=0,
                 prune_unused_scene_streams=False):
        super().__init__()
        self.dit, self.stage = dit, stage
        if bool(max_additional_tokens) != bool(max_objects) or min(max_additional_tokens, max_objects) < 0:
            raise ValueError('Label token and object capacities must both be positive or both disabled')
        self.max_additional_tokens, self.max_objects = max_additional_tokens, max_objects
        if stage == 'stage_1':
            self.dit.delta_embedding = deepcopy(dit.time_embedder).requires_grad_(False)
        self.builder = MiniMaxH3Unit_PackedSequenceBuilder()
        # Only the last noisy block is predicted; the other noisy streams can be dropped.
        self.prune_unused_scene_streams = bool(prune_unused_scene_streams)
        self.masks = OrderedDict()
        for block in dit.blocks:
            block.__class__ = ParallelBlock

    def _pack_sample(self, conditions, noisy, t, r=None, *, clean=None, block_index=0, position_origin=None):
        streaming = self.stage == 'stage_1'
        conditions = conditions if streaming else [conditions]
        device = noisy.device
        frames, height, width = noisy.shape[2:]
        pieces, tags, times, positions, runs, output_indices = [], [], [], [], [], []
        projection_indices = {'video': [], 'audio': []}
        cursor = 0
        origin = (len(conditions[0]['prompt']) + self.builder._video_t_span(5)
                  if position_origin is None else position_origin)

        def append(value, tag, tid, pos, role, block, projection=None):
            nonlocal cursor
            n = len(value)
            if projection is not None:
                projection_indices[projection].append(len(pieces))
            pieces.append(value if projection is not None else value.to(torch.bfloat16))
            tags.append(tag.to(device).long() if torch.is_tensor(tag) else torch.full((n,),tag,device=device))
            times.append(torch.full((n,),tid,device=device,dtype=torch.long))
            positions.append(pos)
            runs.append((cursor,cursor+n,role,block))
            if role == 3:
                output_indices.append(torch.arange(cursor,cursor+n,device=device))
            cursor += n

        for i,c in enumerate(conditions):
            tags_in = c['text_token_tags']
            if tags_in.shape != (len(c['prompt']),):
                raise ValueError('Qwen features and modality tags disagree')
            count = 5 if streaming else frames
            ref = dict(kind='video',latent_t=c.get('box_t',5),latent_h=c['box_h'],latent_w=c['box_w'],ref_audio_t=0)
            packed = self.builder._build_packed_ref2va(len(c['prompt']),count,height,width,len(c['audio'])//2,[ref])
            ntext, nbox, naudio = len(c['prompt']),len(c['boxes']),len(c['audio'])
            prefix = ntext+nbox+naudio
            nvideo = count*(height//2)*(width//2)
            pos = packed['img_position_ids'][0,:prefix+nvideo].to(device)
            if streaming:
                # Translate the complete local layout: preserve box/video/text
                # relative positions while putting video on the absolute timeline.
                pos[:,0] += origin - (ntext+self.builder._video_t_span(5)) + (block_index+i)*self.builder._video_t_span(5)
            text = self.dit.condition_proj(c['prompt'].to(device,torch.bfloat16))
            text_lengths = c['text_lengths']
            cu = torch.tensor([0,*text_lengths],device=device,dtype=torch.int32).cumsum(0,dtype=torch.int32)
            text = self.dit.token_refiner(text,cu_seqlens=cu,max_seqlen=max(text_lengths))
            append(text,tags_in,0,pos[:ntext],0,i+block_index)
            if streaming and self.max_additional_tokens:
                additional = sum(text_lengths[1:])
                if additional > self.max_additional_tokens or len(text_lengths) - 1 > self.max_objects:
                    raise ValueError(f'Label capacity exceeded: tokens={additional}/{self.max_additional_tokens}, '
                                     f'objects={len(text_lengths)-1}/{self.max_objects}')
                padding = self.max_additional_tokens - additional
                if padding:
                    # Refine only real labels; preserve every real token's original position.
                    append(text.new_zeros(padding, text.shape[-1]), 1, 0,
                           pos.new_zeros(padding, pos.shape[-1]), 4, i+block_index)
            append(c['boxes'],0,1,pos[ntext:ntext+nbox],0,i+block_index,projection='video')
            append(c['audio'],2,2,pos[ntext+nbox:prefix],1,i+block_index,projection='audio')
            if streaming:
                if clean is None:
                    raise ValueError('Stage1 requires an explicit clean history copy')
                if not self.prune_unused_scene_streams or i < len(conditions)-1:
                    append(patchify_video(clean[:,:,i*5:(i+1)*5]),
                           0,0,pos[prefix:],2,i+block_index,projection='video')
            target = noisy[:,:,i*5:(i+1)*5] if streaming else noisy
            if not streaming or not self.prune_unused_scene_streams or i == len(conditions)-1:
                append(patchify_video(target),0,3 if streaming else 0,
                       pos[prefix:],3,i+block_index,projection='video')

        # Native Ref2VA grids: image references or complete five-latent scene blocks.
        # Negative block IDs distinguish the first frame and the two historical slots.
        objects = len(conditions[0]['text_lengths']) - 1
        references = [r for r in conditions[0].get('memory_references') or () if r['group'] < objects]
        if len({(r['group'], r['block'], r.get('source_slot', 0)) for r in references}) != len(references):
            raise ValueError('Each reference needs a distinct (group, source block, latent slot)')
        reference_groups = []
        for ref in references:
            k = len(reference_groups)
            lh, lw = ref['latent_h'], ref['latent_w']
            frame, _ = self.builder._frame_grid(lh, lw, math.sqrt(lh*lw))
            reference_time = origin-1.-k
            if ref.get('reference_kind') == 'static_scene_block':
                # Keep all five latent times and native XY; source age never changes RoPE scale.
                frame = frame.repeat(5, 1)
                temporal = torch.as_tensor(self.builder._video_t_grid(
                    5, origin+ref['block']*self.builder._video_t_span(5)), dtype=frame.dtype)
                reference_time = temporal.repeat_interleave(lh//2*(lw//2)).reshape(-1, 1)
            if ref.get('reference_kind') == 'instance_history':
                y0, x0, y1, x1 = ref['region_bounds_yxyx']
                spatial = frame.reshape(lh//2, lw//2, 2)
                center = (spatial[y0, x0]+spatial[y1-1, x1-1])/2
                frame = frame-center
                # A shared reference time segment, two blocks before the target;
                # preserve within-block native timing without encoding source age/ID.
                span = self.builder._video_t_span(5)
                target_block = block_index+len(conditions)-1
                reference_time = self.builder._video_t_grid(5, origin+(target_block-2)*span)[ref['source_slot']]
            rows, keep = ref['rows'], ref.get('keep')
            if rows.shape != (len(frame), 96):
                raise ValueError('Reference rows differ from their latent grid')
            if keep is not None:
                rows, frame = rows[keep.to(rows.device)], frame[keep.cpu()]
            if not len(rows):
                continue  # e.g. a first frame fully covered by boxes
            time_grid = (reference_time if torch.is_tensor(reference_time)
                         else frame.new_full((len(frame), 1), float(reference_time)))
            pos = torch.cat((time_grid, frame), 1).to(device)
            append(rows, 0, 1, pos, REFERENCE, ref['block'], projection='video')
            reference_groups.append(ref['group'])

        # These projections are FSDP leaves: every peer must call each once per sample.
        for kind, indices in projection_indices.items():
            lengths = [len(pieces[index]) for index in indices]
            rows = torch.cat([pieces[index] for index in indices]).float()
            projected = getattr(self.dit, f'{kind}_patch_proj')(rows).to(torch.bfloat16)
            for index, value in zip(indices, projected.split(lengths), strict=True):
                pieces[index] = value

        video_t = torch.as_tensor(t,device=device).reshape(1).float()
        prefix_times = torch.tensor([1.,.999,float(conditions[0]['audio_t'])],device=device)
        all_times = torch.cat((prefix_times,video_t)) if streaming else torch.cat((video_t,prefix_times[1:]))
        temb = self.dit.time_embedder(all_times,dtype=torch.float32)
        if streaming:
            target_times = torch.cat((prefix_times,torch.as_tensor(r,device=device).reshape(1).float()))
            temb = .75*temb + .25*self.dit.delta_embedding(target_times,dtype=torch.float32)
        hidden, inverse = torch.cat(pieces),torch.cat(times)
        rope = self.dit.rope(torch.cat(positions)[None])
        return hidden, inverse, torch.cat(tags), rope, runs, torch.cat(output_indices), temb, reference_groups

    def forward(self, conditions, noisy, t, r=None, *, clean=None, block_index=0, position_origin=None):
        batch, _, frames, height, width = noisy.shape
        sample_conditions = [conditions] if batch == 1 else conditions
        if len(sample_conditions) != batch:
            raise ValueError('One condition set per video is required')
        if self.stage == 'stage_1' and self.max_additional_tokens:
            sample_conditions = [[truncate_labels(c, self.max_additional_tokens, self.max_objects)
                                  for c in values] for values in sample_conditions]
        ts = torch.as_tensor(t,device=noisy.device).reshape(-1).expand(batch)
        rs = None if r is None else torch.as_tensor(r,device=noisy.device).reshape(-1).expand(batch)
        hidden_parts, inverses, tags, ropes, embeddings = [], [], [], [], []
        runs, outputs, lengths, region_parts, group_parts = [], [], [], [], []
        object_offset = 0
        cursor = time_offset = 0
        all_reference_groups = []
        origins = position_origin if isinstance(position_origin, (list, tuple)) else [position_origin]*batch
        block_indices = block_index if isinstance(block_index, (list, tuple)) else [block_index]*batch
        if len(block_indices) != batch or len(origins) != batch:
            raise ValueError('One block index and position origin per sample are required')
        for sample, c in enumerate(sample_conditions):
            sample_block = block_indices[sample]
            h, inv, tag, rope, sample_runs, out, emb, reference_groups = self._pack_sample(
                c, noisy[sample:sample+1], ts[sample], None if rs is None else rs[sample],
                clean=None if clean is None else clean[sample:sample+1],
                block_index=sample_block, position_origin=origins[sample])
            all_reference_groups.append(tuple(reference_groups))
            blocks = c if self.stage == 'stage_1' else [c]
            objects = blocks[0]['object_spatial_mask'].shape[1]
            object_capacity = self.max_objects if self.stage == 'stage_1' and self.max_objects else objects
            packed_groups = torch.full((len(h),), -1, dtype=torch.long)
            regions = torch.zeros(len(h), object_capacity, dtype=torch.bool)
            for index, condition in enumerate(blocks):
                spatial = condition['object_spatial_mask'].cpu().bool()
                groups = condition['text_groups'].cpu().long()
                block_runs = [run for run in sample_runs if run[3] == sample_block + index and run[2] != REFERENCE]
                text_start = block_runs[0][0]
                if len(groups) != len(condition['prompt']) or spatial.shape[1] != objects:
                    raise ValueError('Regional mask differs from packed video/text rows')
                packed_groups[text_start:text_start + len(groups)] = groups
                for start, stop, role, _block in block_runs:
                    if role == 4:
                        packed_groups[start:stop] = -2
                    if role in (2, 3):
                        if stop - start != len(spatial):
                            raise ValueError('Regional mask differs from video block rows')
                        regions[start:stop, :objects] = spatial
            reference_runs = [run for run in sample_runs if run[2] == REFERENCE]
            for (start, stop, *_rest), group in zip(reference_runs, reference_groups, strict=True):
                packed_groups[start:stop] = group
            group_parts.append(torch.where(packed_groups<0,packed_groups,packed_groups+object_offset))
            region_parts.append(regions)
            object_offset += object_capacity
            hidden_parts.append(h); inverses.append(inv+time_offset); tags.append(tag)
            ropes.append(rope); embeddings.append(emb); lengths.append(len(h))
            runs.extend((a+cursor,b+cursor,role,block,sample) for a,b,role,block in sample_runs)
            outputs.append(out+cursor)
            cursor += len(h); time_offset += len(emb)
        hidden, inverse = torch.cat(hidden_parts), torch.cat(inverses)
        combined = inverse*3+torch.cat(tags)
        rope, temb = torch.cat(ropes), torch.cat(embeddings)
        # One block-diagonal attention call for the complete variable-length batch.
        regions = torch.block_diag(*region_parts)
        sample_ids = torch.repeat_interleave(torch.arange(batch),torch.tensor(lengths))
        if self.stage == 'stage_1':
            owners = tuple(value for conditions in sample_conditions for condition in conditions
                           for value in (condition['text_groups'], condition['object_spatial_mask']))
            key = (noisy.device, tuple(runs), tuple(id(value) for value in owners), tuple(all_reference_groups))
            if key not in self.masks:
                self.masks[key] = (stage1_mask(runs, torch.cat(group_parts), regions, noisy.device), owners)
                # Keep every block of the seven-block DMD window through all scoring phases.
                if len(self.masks) > 8:
                    self.masks.popitem(last=False)
            self.masks.move_to_end(key)
            mask = self.masks[key][0]
        else:
            mask = regional_mask(torch.cat(group_parts),regions,noisy.device,sample_ids)
        start,stop = contiguous_packed_bounds(len(hidden),sp_size=get_sp_size(),sp_rank=get_sp_rank())
        register_sequence_length(stop-start)
        hidden, local_inverse = hidden[start:stop],inverse[start:stop]
        kwargs = dict(t_emb=temb,combined_indices=combined[start:stop],rope_freqs=rope[start:stop],mask=mask,sequence_lengths=tuple(lengths))
        for block in self.dit.blocks:
            hidden = block(hidden,**kwargs)
        layer = self.dit.final_layer
        shift,scale = layer.adaln_proj(temb)
        h = _modulate_scale_shift(layer.norm(hidden),shift,scale,local_inverse)
        logits = layer.video_out(h.float())
        logits = sequence_all_gather(logits[None],dim=1)[0]
        output_frames = 5 if self.stage == 'stage_1' and self.prune_unused_scene_streams else frames
        velocity = torch.cat([unpatchify_video(logits[index],output_frames,height,width) for index in outputs]).float()
        return velocity
