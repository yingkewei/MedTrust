"""Use exact pinned VASE definitions without executing unrelated top-level imports.

The upstream source stays in external/, with its original license. Only selected
definitions and the original transform assignments are compiled, unmodified.
No OpenAI client is imported, instantiated or called by this module.
"""
import ast
import hashlib
import logging
import os
from pathlib import Path
from types import SimpleNamespace

COMMIT='1e821a5d45d2d37d673e2055b3a6ed71d07815b8'
FILES={
 'main_hall_det.py':'1df23eb4b39c1ec04f882774b4e3240d4cbe376fc67261442ba0aa6888414f90',
 'SeEntLib/demo.py':'e1791b76676677e291fb1a38e23f31d01f53bdbf0c534e5a52163b86a3965d97',
 'SeEntLib/uncertainty/uncertainty_measures/semantic_entropy.py':'685bb9b93a1ae630c9cfba69fd93605bf0c04edb714364ffccbaf9477649a6e1',
 'hall_det_eval.py':'fe7bc2380f9a6f96c75c513d8b757b2a3fdae6667cba1144d00556f5112f0b30',
}


def assigned_name(node):
    if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name):
        return node.targets[0].id
    return None


class VaseSource:
    commit=COMMIT

    def __init__(self, root: Path):
        self.root=Path(root).resolve()
        self.trees={}
        for name,digest in FILES.items():
            try: data=(self.root/name).read_bytes().replace(b'\r\n',b'\n')
            except OSError as error: raise ValueError('Missing pinned VASE source: '+name) from error
            if hashlib.sha256(data).hexdigest()!=digest:
                raise ValueError('Pinned VASE source checksum mismatch: '+name)
            self.trees[name]=ast.parse(data,filename=str(self.root/name))

    def _definitions(self, name, selected):
        nodes=[n for n in self.trees[name].body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in selected]
        if {n.name for n in nodes}!=set(selected): raise ValueError('Pinned source definition missing')
        return nodes

    def _execute(self, nodes, namespace, filename):
        exec(compile(ast.Module(body=nodes,type_ignores=[]),str(self.root/filename),'exec'),namespace)

    def algorithms(self):
        import torch
        import numpy as np
        from torchvision import transforms
        ns={'__name__':'medtrust_pinned_vase','torch':torch,'np':np,
            'F':torch.nn.functional,'transforms':transforms,'os':os,'logging':logging}
        main='main_hall_det.py'
        semantic='SeEntLib/uncertainty/uncertainty_measures/semantic_entropy.py'
        self._execute(self._definitions(main,{'AddGaussianNoise','AddPoissonNoise','get_messages','get_sequence_log_logits'}),ns,main)
        self._execute(self._definitions(semantic,{'BaseEntailment','EntailmentDeberta','get_semantic_ids','logsumexp_by_id_pt','predictive_entropy_rao_pt'}),ns,semantic)
        self._execute(self._definitions('SeEntLib/demo.py',{'get_sentence_semantic_entropy_w_semantic_ids'}),ns,'SeEntLib/demo.py')
        fn=self._definitions(main,{'main_pred_hallscore'})[0]
        assignments=[n for n in fn.body if assigned_name(n) in ('img_trans_ori','img_trans_noi')]
        if len(assignments)!=2: raise ValueError('Pinned image transforms missing')
        self._execute(assignments,ns,main)
        return ns

    def cluster_function(self):
        """Exact original clustering without importing torch/OpenAI for CPU replay."""
        name='SeEntLib/uncertainty/uncertainty_measures/semantic_entropy.py'
        namespace={}
        self._execute(self._definitions(name,{'get_semantic_ids'}),namespace,name)
        return namespace['get_semantic_ids']

    def metrics(self):
        import numpy as np
        from sklearn.metrics import auc
        ns={'np':np,'auc':auc}
        self._execute(self._definitions('hall_det_eval.py',{'compute_aug'}),ns,'hall_det_eval.py')
        return ns

    def reference_scores(self, semantic_ids, token_ids, scores, noisy_ids, noisy_scores, special_ids):
        """Execute the untouched RadFlag-through-VASE block of the upstream main."""
        ns=self.algorithms()
        torch=ns['torch']
        fn=self._definitions('main_hall_det.py',{'main_pred_hallscore'})[0]
        bodies=[n.body for n in ast.walk(fn) if isinstance(n,ast.For) and any(assigned_name(x)=='num_support_samples' for x in n.body)]
        if len(bodies)!=1: raise ValueError('Pinned scoring block missing')
        body=bodies[0]
        start=next(i for i,n in enumerate(body) if assigned_name(n)=='num_support_samples')
        end=next(i for i,n in enumerate(body) if assigned_name(n)=='ViSeEnt')
        ns.update(semantic_ids=list(semantic_ids),num_samples=token_ids.shape[0],token_ids=token_ids,
                  scores=scores,token_ids_noisy=noisy_ids,scores_noisy=noisy_scores,device1=torch.device('cpu'),
                  processor=SimpleNamespace(tokenizer=SimpleNamespace(all_special_ids=list(special_ids))))
        self._execute(body[start:end+1],ns,'main_hall_det.py')
        return {key:ns[key] for key in ('RadFlag','SeEnt','SeDist','SeDist_noisy','align_SeDist','align_SeDist_noisy','ViSeDist','ViSeEnt')}
