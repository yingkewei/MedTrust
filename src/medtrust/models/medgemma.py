"""Offline, real MedGemma inference using the official Transformers components.

Loading follows Google-Health/medgemma's pinned Hugging Face quick-start notebook.
No model architecture code is copied. This module never downloads model files.
"""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import re
from time import perf_counter
from typing import Any

from medtrust.models.base import GenerationError, ModelUnavailableError
from medtrust.schemas import Candidate, GenerationBatch, GenerationConfig
from medtrust.randomness import SeedStream, derive_seed

MODEL_ID = 'google/medgemma-4b-it'
SYSTEM_PROMPT = 'You are an expert radiologist.'
QUESTION_PREFIX = 'Answer this question as concisely as possible based on the provided image: '


def validate_revision(revision: str) -> str:
    if not isinstance(revision, str) or not re.fullmatch(r'[0-9a-f]{40}', revision):
        raise ValueError('An immutable 40-character model commit SHA is required')
    return revision


def build_messages(image: object, question: str) -> list[dict[str, Any]]:
    if not isinstance(question, str) or not question.strip():
        raise ValueError('A nonempty English question is required')
    return [
        {'role': 'system', 'content': [{'type': 'text', 'text': SYSTEM_PROMPT}]},
        {'role': 'user', 'content': [{'type': 'text', 'text': QUESTION_PREFIX + question.strip()},
                                     {'type': 'image', 'image': image}]},
    ]


def verify_snapshot(model_dir: Path, revision: str) -> dict[str, Any]:
    """Verify the transfer manifest; its provenance is the official HF download."""
    validate_revision(revision)
    model_dir = model_dir.resolve()
    try:
        manifest = json.loads((model_dir/'deployment_manifest.json').read_text(encoding='utf-8'))
        if manifest['model_id'] != MODEL_ID or manifest['revision'] != revision or not manifest['files']:
            raise ValueError('Model provenance mismatch')
        for item in manifest['files']:
            name = item['name']
            if Path(name).name != name:
                raise ValueError('Unexpected snapshot path')
            path = model_dir/name
            if path.stat().st_size != item['size']:
                raise ValueError('Snapshot size mismatch')
            digest = hashlib.sha256()
            with path.open('rb') as stream:
                while block := stream.read(8*1024*1024):
                    digest.update(block)
            if digest.hexdigest() != item['sha256']:
                raise ValueError('Snapshot checksum mismatch')
        return manifest
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ModelUnavailableError('Missing, unverified or corrupt local model snapshot') from error


def _load_runtime() -> tuple[Any, Any, Any, Any, str]:
    # Lazy imports preserve the M0 core package's CPU-only import behavior.
    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from PIL import Image
    return torch, AutoModelForImageTextToText, AutoProcessor, Image, transformers.__version__


class MedGemmaModel:
    """Real BF16 adapter with distinct M1 smoke and pinned VASE processor profiles."""

    def __init__(self, model_dir: Path, *, revision: str, device: str = 'cuda:0', profile: str = 'm1') -> None:
        self.revision = validate_revision(revision)
        if profile not in ('m1','vase'):
            raise ValueError('Unknown MedGemma generation profile')
        self.profile=profile
        self._generation_index=0
        if not re.fullmatch(r'cuda:\d+', device):
            raise ValueError('M1 requires an explicit CUDA device, with no CPU fallback')
        self.model_dir = Path(model_dir).resolve()
        verify_snapshot(self.model_dir, revision)
        try:
            torch, model_class, processor_class, image_module, transformers_version = _load_runtime()
            self._torch, self._Image = torch, image_module
            self.device = torch.device(device)
            if not torch.cuda.is_available():
                raise RuntimeError('CUDA is unavailable')
            with torch.cuda.device(self.device):
                if not torch.cuda.is_bf16_supported():
                    raise RuntimeError('BF16 is unavailable on the selected device')
                torch.cuda.synchronize(self.device)
                torch.cuda.reset_peak_memory_stats(self.device)
                started = perf_counter()
                self._model = model_class.from_pretrained(
                    str(self.model_dir), local_files_only=True, trust_remote_code=False,
                    torch_dtype=torch.bfloat16, device_map={'': str(self.device)},
                    low_cpu_mem_usage=True, attn_implementation='sdpa',
                ).eval()
                self._processor = processor_class.from_pretrained(
                    str(self.model_dir), local_files_only=True, trust_remote_code=False, use_fast=profile=='m1',
                )
                if profile=='vase':
                    self._processor.tokenizer.add_special_tokens({'additional_special_tokens':['\n','<end_of_turn>']})
                torch.cuda.synchronize(self.device)
                self.runtime_info = {
                    'model_id': MODEL_ID, 'model_revision': revision,
                    'torch_version': torch.__version__, 'transformers_version': transformers_version,
                    'device_name': torch.cuda.get_device_name(self.device),
                    'device_capability': list(torch.cuda.get_device_capability(self.device)),
                    'dtype': 'bfloat16', 'attention_implementation': 'sdpa', 'batch_size': 1,
                    'profile':profile,
                    'load_ms': (perf_counter()-started)*1000,
                    'load_peak_allocated_mb': torch.cuda.max_memory_allocated(self.device)/2**20,
                    'load_peak_reserved_mb': torch.cuda.max_memory_reserved(self.device)/2**20,
                    'processor_class': type(self._processor).__name__,
                    'tokenizer_class': type(self._processor.tokenizer).__name__,
                    'image_processor_class': type(self._processor.image_processor).__name__,
                    'adapter_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                }
        except Exception as error:
            raise ModelUnavailableError('Real MedGemma loading failed; no fallback was used') from error
        self.last_generation_info: dict[str, Any] = {}

    def generate(self, image: object, question: str, config: GenerationConfig) -> GenerationBatch:
        self.last_generation_info = {}
        if self.profile!='m1':
            raise ValueError('Use generate_candidates for the explicit upstream VASE profile')
        if config.num_candidates != 1:
            raise ValueError('M1 supports exactly one candidate per call (batch_size=1)')
        if not isinstance(image, self._Image.Image):
            raise ValueError('Expected a decoded PIL image')
        if image.width <= 0 or image.height <= 0 or image.width*image.height > 25_000_000:
            raise ValueError('Invalid image dimensions or image exceeds the pixel limit')
        messages = build_messages(image.convert('RGB'), question)
        call_index=self._generation_index
        self._generation_index+=1
        actual_seed=config.seed if call_index==0 else derive_seed(config.seed,f'generate:{call_index}')
        torch = self._torch
        try:
            with torch.cuda.device(self.device):
                torch.manual_seed(actual_seed)
                torch.cuda.synchronize(self.device)
                torch.cuda.reset_peak_memory_stats(self.device)
                started = perf_counter()
                inputs = self._processor.apply_chat_template(
                    messages, add_generation_prompt=True, tokenize=True,
                    return_dict=True, return_tensors='pt',
                ).to(self.device, dtype=torch.bfloat16)
                input_len = inputs['input_ids'].shape[-1]
                generation_kwargs: dict[str, Any] = {
                    'max_new_tokens': config.max_new_tokens, 'do_sample': config.do_sample,
                    'num_beams': 1, 'use_cache': True,
                    'return_dict_in_generate': False, 'output_scores': False,
                    'output_attentions': False, 'output_hidden_states': False,
                }
                if config.do_sample:
                    generation_kwargs.update(temperature=config.temperature, top_p=config.top_p)
                torch.cuda.synchronize(self.device)
                preprocessed = perf_counter()
                with torch.inference_mode():
                    generated = self._model.generate(**inputs, **generation_kwargs)
                torch.cuda.synchronize(self.device)
                generated_at = perf_counter()
                continuation = generated[0][input_len:]
                answer = self._processor.decode(continuation, skip_special_tokens=True).strip()
                output_token_ids = continuation.tolist()
                raw_decoded_text = self._processor.decode(output_token_ids, skip_special_tokens=False)
                if not answer:
                    raise RuntimeError('Model produced an empty answer')
                elapsed_ms = (perf_counter()-started)*1000
                peak_mb = torch.cuda.max_memory_allocated(self.device)/2**20
                self.last_generation_info = {
                    'input_tokens': int(input_len), 'output_tokens': int(continuation.shape[-1]),
                    'output_token_ids': output_token_ids, 'raw_decoded_text': raw_decoded_text,
                    'preprocessing_ms': (preprocessed-started)*1000,
                    'generate_ms': (generated_at-preprocessed)*1000,
                    'peak_reserved_mb': torch.cuda.max_memory_reserved(self.device)/2**20,
                    'generation_config': asdict(config), 'system_prompt': SYSTEM_PROMPT,
                    'actual_seed':actual_seed,'call_index':call_index,
                    'effective_generation_kwargs': dict(generation_kwargs),
                    'question_prefix': QUESTION_PREFIX, 'image_size': [image.width,image.height],
                }
                candidate = Candidate(answer, actual_seed, (generated_at-preprocessed)*1000, simulated=False)
                return GenerationBatch((candidate,), num_model_calls=1, elapsed_ms=elapsed_ms,
                                       model_id=MODEL_ID, model_revision=self.revision,
                                       simulated=False, peak_gpu_memory_mb=peak_mb)
        except Exception as error:
            raise GenerationError('Real MedGemma inference failed; no fallback was used') from error

    def generate_candidates(self, images, question: str, config: GenerationConfig, *,
                            upstream, sampling_key: str, batch_size: int = 1, score_mode: str = 'stream'):
        """Official VASE profile, explicitly seeded chunks; no reference answers.

        Same key/seed/batch replays a request. Different chunk sizes consume RNG
        differently and are not claimed to yield identical candidate token IDs.
        All candidates in a chunk share its measured invocation time, so callers
        must aggregate chunk timings rather than sum candidate timing fields.
        """
        from time import perf_counter
        from medtrust.models.sampling import generate_chunk
        if self.profile!='vase': raise ValueError('Use the explicit vase processor profile')
        if type(batch_size) is not int or batch_size<1 or len(images)!=config.num_candidates:
            raise ValueError('Invalid batch size or candidate/image budget')
        if not isinstance(sampling_key,str) or not sampling_key:
            raise ValueError('A replayable sample/phase key is required')
        library=upstream.algorithms()
        chunks=[]
        seeds=SeedStream(config.seed)
        started=perf_counter()
        try:
            for offset in range(0,len(images),batch_size):
                seed=seeds.next(f'{sampling_key}:batch={batch_size}:offset={offset}')
                chunk=generate_chunk(self,images[offset:offset+batch_size],question,config,
                                     seed=seed,mode=score_mode,library=library)
                chunk['candidate_offset']=offset
                chunks.append(chunk)
        except Exception as error:
            failure=GenerationError('Real VASE candidate generation failed; no fallback was used')
            failure.partial_result={'chunks':chunks,'num_requested':len(images),
                                    'num_generated':sum(x['num_generated'] for x in chunks),
                                    'num_model_calls':len(chunks)+1,'completed_model_calls':len(chunks),
                                    'elapsed_ms':(perf_counter()-started)*1000,'simulated':False,'status':'error'}
            raise failure from error
        return {'chunks':chunks,'num_model_calls':len(chunks),'num_generated':len(images),
                'elapsed_ms':(perf_counter()-started)*1000,'batch_size':batch_size,
                'sampling_key':sampling_key,'simulated':False,
                'peak_allocated_mib':max(x['peak_allocated_mib'] for x in chunks),
                'peak_reserved_mib':max(x['peak_reserved_mib'] for x in chunks)}
