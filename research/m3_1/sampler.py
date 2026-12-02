"""V2 seed fix by adapter reuse; V1's sampler remains byte-for-byte unchanged."""
import hashlib
from time import perf_counter
from medtrust.models.progressive import VisualCandidateSampler
from medtrust.schemas import GenerationConfig


def generation_arguments(chunk):
    return (GenerationConfig(seed=chunk.config_seed, num_candidates=chunk.count,
                             max_new_tokens=200, do_sample=True,
                             temperature=.1 if chunk.group == 'primary' else 1., top_p=.9),
            {'sampling_key': chunk.sampling_key, 'batch_size': chunk.count, 'score_mode': 'stream'})


class V2ChunkSampler(VisualCandidateSampler):
    """Reuses official transforms, real MedGemma adapter and Stream scores.

    `generate_chunks` accepts only predeclared immutable chunks. No hidden
    default seed and no automatic retry; a failed object must not be resumed.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.completed_ids = set()
        self.failed = False

    def generate(self, requests):
        raise TypeError('V2 requires generate_chunks(SamplingPlan.pending(...))')

    def generate_chunks(self, chunks):
        import torch
        if self.failed:
            raise RuntimeError('Failed sampler cannot silently retry')
        results = {}
        for chunk in chunks:
            if set(chunk.candidate_ids) & self.completed_ids:
                raise ValueError('Candidate regeneration is forbidden')
            images = []
            for index, cid in enumerate(chunk.candidate_ids):
                image = self.image
                if chunk.group == 'perturbed':
                    started = perf_counter()
                    seed = chunk.perturbation_seeds[index]
                    with torch.random.fork_rng(devices=[]):
                        torch.random.default_generator.manual_seed(seed)
                        image = self.lib['img_trans_noi'](self.image)
                    self.perturbations.append({'candidate_id': cid, 'seed': seed,
                                              'elapsed_ms': (perf_counter()-started)*1000})
                images.append(image)
            config, kwargs = generation_arguments(chunk)
            try:
                generation = self.adapter.generate_candidates(images, self.question, config,
                                                               upstream=self.source, **kwargs)
                actual = generation['chunks'][0]
                if len(generation['chunks']) != 1 or actual['seed'] != chunk.actual_seed:
                    raise ValueError('Adapter seed/chunk identity differs from frozen plan')
                if len(actual['texts']) != chunk.count or len(actual['token_logprobs']) != chunk.count:
                    raise ValueError('Incomplete real generation chunk')
                expected = dict(temperature=config.temperature, top_p=.9, top_k=50, max_new_tokens=200)
                if any(actual['effective_generation_config'].get(k) != v for k, v in expected.items()):
                    raise ValueError('Actual HF generation policy differs from the preserved profile')
            except Exception as error:
                self.failed = True
                self.calls.append({'candidate_ids': list(chunk.candidate_ids), 'status': 'error',
                                   'partial_result': getattr(error, 'partial_result', None)})
                raise
            self.calls.append({'candidate_ids': list(chunk.candidate_ids), 'status': 'passed', 'generation': generation})
            for i, cid in enumerate(chunk.candidate_ids):
                results[cid] = {'text': actual['texts'][i], 'logprobs': actual['token_logprobs'][i],
                                'token_ids': actual['token_ids'][i],
                                'selected_all_token_logprobs': actual['selected_all_token_logprobs'][i],
                                'special_token_ids': actual['special_token_ids'],
                                'actual_seed': actual['seed'], 'config_seed': chunk.config_seed,
                                'sampling_key': chunk.sampling_key,
                                'perturbation_seed': chunk.perturbation_seeds[i] if chunk.perturbation_seeds else None,
                                'image_sha256': hashlib.sha256(images[i].tobytes()).hexdigest()}
                self.completed_ids.add(cid)
        return results
