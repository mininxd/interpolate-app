import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, litert_torch

class RDB(nn.Module):
    def __init__(s, nf=64, gc=32):
        super().__init__()
        s.conv1 = nn.Conv2d(nf, gc, 3, 1, 1); s.conv2 = nn.Conv2d(nf + gc, gc, 3, 1, 1)
        s.conv3 = nn.Conv2d(nf + 2 * gc, gc, 3, 1, 1); s.conv4 = nn.Conv2d(nf + 3 * gc, gc, 3, 1, 1)
        s.conv5 = nn.Conv2d(nf + 4 * gc, nf, 3, 1, 1); s.lrelu = nn.LeakyReLU(0.2, True)
    def forward(s, x):
        x1 = s.lrelu(s.conv1(x)); x2 = s.lrelu(s.conv2(torch.cat((x, x1), 1)))
        x3 = s.lrelu(s.conv3(torch.cat((x, x1, x2), 1))); x4 = s.lrelu(s.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = s.conv5(torch.cat((x, x1, x2, x3, x4), 1)); return x5 * 0.2 + x
class RRDB(nn.Module):
    def __init__(s, nf, gc=32):
        super().__init__(); s.rdb1 = RDB(nf, gc); s.rdb2 = RDB(nf, gc); s.rdb3 = RDB(nf, gc)
    def forward(s, x): return s.rdb3(s.rdb2(s.rdb1(x))) * 0.2 + x
class RRDBNet(nn.Module):
    def __init__(s, nb=6, nf=64, gc=32):
        super().__init__()
        s.conv_first = nn.Conv2d(3, nf, 3, 1, 1); s.body = nn.Sequential(*[RRDB(nf, gc) for _ in range(nb)])
        s.conv_body = nn.Conv2d(nf, nf, 3, 1, 1); s.conv_up1 = nn.Conv2d(nf, nf, 3, 1, 1); s.conv_up2 = nn.Conv2d(nf, nf, 3, 1, 1)
        s.conv_hr = nn.Conv2d(nf, nf, 3, 1, 1); s.conv_last = nn.Conv2d(nf, 3, 3, 1, 1); s.lrelu = nn.LeakyReLU(0.2, True)
    def forward(s, x):
        feat = s.conv_first(x); feat = feat + s.conv_body(s.body(feat))
        feat = s.lrelu(s.conv_up1(F.interpolate(feat, scale_factor=2, mode='nearest')))
        feat = s.lrelu(s.conv_up2(F.interpolate(feat, scale_factor=2, mode='nearest')))
        return s.conv_last(s.lrelu(s.conv_hr(feat)))
class NHWC(nn.Module):
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, x): return torch.clamp(s.m(x.permute(0, 3, 1, 2)), 0, 1).permute(0, 2, 3, 1)

net = RRDBNet()
sd = torch.load('RealESRGAN_x4plus_anime_6B.pth', map_location='cpu')
sd = sd.get('params_ema', sd.get('params', sd))
print(net.load_state_dict(sd, strict=True))
m = NHWC(net).eval()
x = torch.rand(1, 128, 128, 3)
with torch.no_grad(): ref = m(x).numpy()
edge = litert_torch.convert(m, (x,))
edge.export('realesrgan_x4plus_anime_6b_128.tflite')
from ai_edge_litert.interpreter import Interpreter
it = Interpreter(model_path='realesrgan_x4plus_anime_6b_128.tflite'); it.allocate_tensors()
i = it.get_input_details()[0]; o = it.get_output_details()[0]; print(i['shape'], o['shape'])
it.set_tensor(i['index'], x.numpy()); it.invoke(); y = it.get_tensor(o['index'])
print('max abs diff', np.abs(y - ref).max(), 'corr', np.corrcoef(y.ravel(), ref.ravel())[0, 1])
