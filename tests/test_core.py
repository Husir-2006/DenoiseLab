import unittest
import numpy as np
from denoiselab.data import config,noisy,epoch_patches,baseline
from denoiselab.models import initial_weights,backend,predict
from denoiselab.evaluate import metrics
from denoiselab.demo import process

class CoreTests(unittest.TestCase):
    def test_custom_protocol_cannot_generate_mislabelled_documents(self):
        from denoiselab.document_protocol import validate_document_protocol
        cfg=config();validate_document_protocol(cfg)
        for field,value in [('seed',42),('epochs',2),('sigmas',[10,30])]:
            changed=dict(cfg);changed[field]=value
            with self.assertRaisesRegex(ValueError,'default public protocol'):
                validate_document_protocol(changed)
    def test_noise_reproducible_and_clipped(self):
        a=np.full((40,40),0.5,dtype='float32')
        x=noisy(a,25,7)
        np.testing.assert_array_equal(x,noisy(a,25,7))
        self.assertGreater(float(np.std(x-a)),0.08)
        self.assertLess(float(np.std(x-a)),0.12)
        self.assertGreaterEqual(x.min(),0);self.assertLessEqual(x.max(),1)
        np.testing.assert_array_equal(noisy(a,0,7),a)
        for sigma in [-1,float('nan'),101]:
            with self.assertRaises(ValueError):noisy(a,sigma,7)
    def test_metric_known_values(self):
        a=np.zeros((12,12),dtype='float32');b=np.full_like(a,0.1)
        self.assertAlmostEqual(metrics(a,b)['psnr'],20,places=5)
        self.assertAlmostEqual(metrics(b,b)['ssim'],1)
    def test_baseline_constant_and_shape(self):
        a=np.full((24,31),0.5,dtype='float32')
        for method in ['mean','median','nlm']:
            result=baseline(a,method,25)
            self.assertEqual(a.shape,result.shape)
            np.testing.assert_allclose(a,result,atol=1/255)
    def test_real_input_has_no_reference_metrics(self):
        a=np.full((20,20),0.5,dtype='float32')
        source,result,scores,elapsed=process(a,'mean',25,False)
        self.assertIsNone(scores);np.testing.assert_array_equal(source,a)
        self.assertGreaterEqual(elapsed,0)
    def test_shared_patches(self):
        cfg=config();cfg['patches_per_epoch']=8
        im=np.random.RandomState(1).rand(64,64).astype('float32')
        x,y=epoch_patches([('a',im)],cfg,0)
        xx,yy=epoch_patches([('a',im)],cfg,0)
        np.testing.assert_array_equal(x,xx);np.testing.assert_array_equal(y,yy)
        self.assertEqual(x.shape,(8,1,40,40))
    def test_torch_roundtrip_and_learning(self):
        cfg=config();cfg.update(channels=4,depth=3)
        model=backend('pytorch',cfg)
        a=np.random.RandomState(1).rand(2,1,16,16).astype('float32')
        before=model.residual(a)
        clone=backend('pytorch',cfg);clone.set_weights(model.weights())
        np.testing.assert_allclose(clone.residual(a),before,atol=1e-7)
        losses=[model.train_step(a,a) for _ in range(10)]
        self.assertLess(losses[-1],losses[0])
        self.assertEqual(predict(model,a[0,0]).shape,(16,16))

if __name__=='__main__':unittest.main()
