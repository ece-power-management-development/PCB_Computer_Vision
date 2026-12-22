import tempfile
import unittest
from pathlib import Path
import torch
from src.dataset_utils import parse_annotation,boxes_to_mask,split_entries,PCBDataset
from src.demo import make_demo
from src.models import build_model,loss_for
from src.pipeline import score
from torch.utils.data import DataLoader,TensorDataset


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(2)
    def test_annotation_and_mask(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'a.txt'; p.write_text('10 20 30 40 1\n0 0 1 1 6\n')
            y,m=boxes_to_mask(parse_annotation(p),(100,100),100)
            self.assertEqual(y.tolist(),[1,0,0,0,0,1]); self.assertEqual(m.sum().item(),401)
            p.write_text('0 0 1 1 7'); self.assertRaises(ValueError,parse_annotation,p)
            self.assertRaises(FileNotFoundError,parse_annotation,Path(d)/'missing.txt')
    def test_data_and_splits(self):
        with tempfile.TemporaryDirectory() as d:
            root=make_demo(Path(d)/'data'); tr,va,te=split_entries(root)
            self.assertEqual([len(tr),len(va),len(te)],[8,4,4]); self.assertFalse(set(tr)&set(va)); self.assertFalse(set(tr)&set(te))
            self.assertFalse({s.split('/')[0] for s in tr}&{s.split('/')[0] for s in va})
            x,y,m=PCBDataset(root,tr,64,True)[1]; self.assertEqual(tuple(x.shape),(3,64,64)); self.assertTrue(torch.equal(y,m.amax((1,2))))
    def test_model_shapes_and_backward(self):
        for kind in ('baseline','regularized','unet'):
            with self.subTest(kind=kind):
                model=build_model(kind); logits=model(torch.randn(2,3,64,64)); shape=(2,6,64,64) if kind=='unet' else (2,6)
                self.assertEqual(tuple(logits.shape),shape); loss=loss_for(kind,logits,torch.zeros_like(logits)); self.assertTrue(torch.isfinite(loss)); loss.backward()
    def test_known_metrics(self):
        class Identity(torch.nn.Module):
            def forward(self,x): return x
        x=torch.tensor([[10.,-10,-10,-10,-10,-10],[-10,10,-10,-10,-10,-10]])
        y=(x>0).float(); data=DataLoader(TensorDataset(x,y,torch.zeros(2)),batch_size=2)
        result=score(Identity(),data,'baseline',torch.device('cpu'))
        self.assertEqual(result['exact_match'],1); self.assertEqual(result['sample_f1'],1); self.assertEqual(result['hamming_loss'],0); self.assertEqual(result['per_class']['open']['tp'],1)
        self.assertAlmostEqual(result['always_positive']['sample_precision'],1/6)


if __name__=='__main__': unittest.main()
