"""CPU algorithm fixtures only. Does not load MedGemma, NLI or medical data."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--upstream',type=Path,default=Path('external/VASE'))
    p.add_argument('--output',type=Path,default=Path('outputs/m2/algorithm-equivalence.json'))
    a=p.parse_args()
    import torch
    from transformers import GPT2Config,GPT2LMHeadModel
    from medtrust.upstream.vase import VaseSource
    from medtrust.models.sampling import SelectedScoreCollector,observe_processed_scores,processed_token_logprobs
    from medtrust.scoring.fixed import score_candidates
    source=VaseSource(a.upstream)
    lib=source.algorithms()
    torch.manual_seed(42)
    tokens=torch.tensor([[2,3,4,0],[5,6,1,0],[7,8,9,10]])
    noisy_tokens=torch.tensor([[2,8,0,0],[3,4,5,0],[9,10,1,0]])
    scores=tuple(torch.randn(3,12) for _ in range(4))
    noisy_scores=tuple(torch.randn(3,12) for _ in range(4))
    ids=[0,1,0,2,0,2,3]
    special=[0,1]
    def selected(values,t):
        matrix=torch.stack([processed_token_logprobs(v).gather(1,t[:,i,None]).squeeze(1) for i,v in enumerate(values)],dim=1)
        return [r[m] for r,m in zip(matrix,~torch.isin(t,torch.tensor(special)))]
    original=lib['get_sequence_log_logits'](tokens,torch.stack(scores,dim=1),torch.tensor(special))
    streamed=selected(scores,tokens)
    for x,y in zip(original,streamed): torch.testing.assert_close(x,y,rtol=1e-6,atol=1e-6)
    reference=source.reference_scores(ids,tokens,scores,noisy_tokens,noisy_scores,special)
    project=score_candidates(ids,streamed,selected(noisy_scores,noisy_tokens),lib)
    for key,refkey in [('RadFlag','RadFlag'),('SE','SeEnt'),('VASE','ViSeEnt')]:
        assert abs(project[key]-reference[refkey])<1e-6,(key,project[key],reference[refkey])
    for key,refkey in [('original_distribution','SeDist'),('perturbed_distribution','SeDist_noisy'),('vase_distribution','ViSeDist')]:
        torch.testing.assert_close(torch.tensor(project[key]),reference[refkey])
    class FixtureNLI:
        def check_implication(self,x,y,**kw):
            return 2 if frozenset((x,y)) in [frozenset(('a','c')),frozenset(('b','c')),frozenset(('b','d'))] else 1
    # Preserve upstream overwrite semantics instead of fixing clustering by guess.
    cluster_ids=lib['get_semantic_ids'](['a','b','c','d'],FixtureNLI(),strict_entailment=False)
    assert cluster_ids==[0,1,1,1],cluster_ids
    # A randomly initialized tiny CPU model verifies the HF hook ordering only.
    # It is explicitly synthetic and never accepted as a medical inference test.
    model=GPT2LMHeadModel(GPT2Config(vocab_size=31,n_positions=64,n_embd=16,n_layer=1,n_head=2,eos_token_id=30,pad_token_id=30)).eval()
    inp=torch.tensor([[1,2,3],[1,2,3]])
    kwargs=dict(max_new_tokens=7,do_sample=True,temperature=0.7,top_k=9,top_p=0.8,return_dict_in_generate=True,pad_token_id=30,attention_mask=torch.ones_like(inp))
    torch.manual_seed(52)
    with torch.inference_mode(): full=model.generate(inp,output_scores=True,**kwargs)
    torch.manual_seed(52)
    collector=SelectedScoreCollector()
    with torch.inference_mode(),observe_processed_scores(model,collector): compact=model.generate(inp,output_scores=False,**kwargs)
    assert torch.equal(full.sequences,compact.sequences)
    actual=collector.finish(compact.sequences)
    expected=torch.stack([processed_token_logprobs(s).gather(1,full.sequences[:,3+i,None]).squeeze(1) for i,s in enumerate(full.scores)],dim=1)
    torch.testing.assert_close(actual,expected,rtol=1e-6,atol=1e-6)
    assert abs(source.metrics()['compute_aug']([0.0,1.0],[1.0,0.0])-0.5025)<1e-12
    report={'status':'passed','test_type':'algorithm_fixture','simulated':True,'medical_inference':False,
            'upstream_commit':source.commit,'checks':['token_logprobs','SE','aligned_VASE','RadFlag','cluster_overwrite','HF_processed_score_streaming','official_AUG'],
            'torch':torch.__version__,'seed':42}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,indent=2))
    print(json.dumps(report))


if __name__=='__main__': main()
