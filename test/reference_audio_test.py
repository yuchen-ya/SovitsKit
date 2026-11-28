import sys,unittest,tempfile,wave,struct
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from native_paths import add_dll_directories
handles=add_dll_directories()
from reference_audio import load_reference_audio,install_reference_audio
import torch,numpy as np,soundfile as sf

class ReferenceAudio(unittest.TestCase):
 def test_pcm16_channels_scaling_rate_and_owned_layout(self):
  with tempfile.TemporaryDirectory()as d:
   p=Path(d)/'reference.wav'
   with wave.open(str(p),'wb')as f:
    f.setparams((2,2,32000,0,'NONE','not compressed'));f.writeframes(struct.pack('<6h',-32768,32767,0,16384,8192,-8192))
   x,rate=load_reference_audio(p)
   self.assertEqual(rate,32000);self.assertEqual(x.shape,(2,3));self.assertEqual(x.dtype,torch.float32);self.assertTrue(x.is_contiguous())
   self.assertTrue(torch.equal(x,torch.tensor([[-1.,0.,.25],[32767/32768,.5,-.25]])))
 def test_empty_and_nonfinite_reference_rejected(self):
  with tempfile.TemporaryDirectory()as d:
   p=Path(d)/'invalid.wav'
   sf.write(p,np.empty((0,1),np.float32),32000)
   with self.assertRaisesRegex(ValueError,'non-empty'):load_reference_audio(p)
   sf.write(p,np.array([np.nan,0.],np.float32),32000,subtype='FLOAT')
   with self.assertRaisesRegex(ValueError,'finite'):load_reference_audio(p)
 def test_tts_override_does_not_modify_global_torchaudio_or_resampler(self):
  original=SimpleNamespace(load=lambda path:'original',transforms=object());upstream=SimpleNamespace(torchaudio=original)
  install_reference_audio(upstream)
  self.assertEqual(original.load('x'),'original');self.assertIs(upstream.torchaudio.transforms,original.transforms);self.assertIs(upstream.torchaudio.load,load_reference_audio)

if __name__=='__main__':unittest.main()
