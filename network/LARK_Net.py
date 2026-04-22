import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List


class DWConv(nn.Module):
	def __init__(self, c: int, k: int, d: int = 1):
		super().__init__()
		p = (k // 2) * d
		self.conv = nn.Conv2d(c, c, k, 1, p, dilation=d, groups=c, bias=False)
	def forward(self, x):
		return self.conv(x)


class LARK(nn.Module):
	"""Large Atrous Receptive-field Kernel Block"""
	def __init__(self, c: int):
		super().__init__()
		self.dw1 = DWConv(c, 5, d=1)
		self.dw2 = DWConv(c, 5, d=2)
		self.dw3 = DWConv(c, 7, d=3)
		self.pw = nn.Conv2d(c, c, 1, 1, 0, bias=False)
		self.bn = nn.BatchNorm2d(c)
		self.act = nn.ReLU(inplace=True)
	def forward(self, x):
		res = x
		x = self.dw1(x)
		x = self.dw2(x)
		x = self.dw3(x)
		x = self.pw(x)
		x = self.bn(x)
		return self.act(x + res)


class ESRA(nn.Module):
	"""Efficient Spatial Reduction Attention"""
	def __init__(self, c: int, sr_ratio: int = 4, head: int = 1):
		super().__init__()
		self.c = c
		self.head = head
		self.dk = c // head
		self.q = nn.Linear(c, c)
		self.kv = nn.Linear(c, c * 2)
		self.proj = nn.Linear(c, c)
		self.sr = nn.Conv2d(c, c, kernel_size=sr_ratio, stride=sr_ratio, groups=c, bias=False)
		#self.sr = nn.Conv2d(c, c, kernel_size=sr_ratio, stride=sr_ratio,bias=False)
		self.norm = nn.LayerNorm(c)
	def forward(self, x: torch.Tensor) -> torch.Tensor:
		b, c, h, w = x.shape
		q = x.flatten(2).transpose(1, 2)  # B, N, C
		q = self.q(q)
		# spatial reduction on x
		xr = self.sr(x)
		br, cr, hr, wr = xr.shape
		xr = xr.flatten(2).transpose(1, 2)
		kv = self.kv(xr).chunk(2, dim=-1)
		k, v = kv[0], kv[1]
		# reshape to heads
		q = q.view(b, -1, self.head, self.dk).transpose(1, 2)  # B, H, N, D
		k = k.view(b, -1, self.head, self.dk).transpose(1, 2)  # B, H, Nr, D
		v = v.view(b, -1, self.head, self.dk).transpose(1, 2)
		score = (q @ k.transpose(-2, -1)) * (self.dk ** -0.5)
		attn = score.softmax(dim=-1)
		y = attn @ v  # B, H, N, D
		y = y.transpose(1, 2).contiguous().view(b, -1, c)
		y = self.proj(y)
		y = self.norm(y)
		return y.transpose(1, 2).view(b, c, h, w)


class EncoderStage(nn.Module):
	def __init__(self, c_in: int, c_out: int):
		super().__init__()
		self.conv1 = nn.Sequential(
			nn.Conv2d(c_in, c_out, 3, 1, 1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True)
		)
		self.lk = LARK(c_out)
	def forward(self, x):
		x = self.conv1(x)
		x = self.lk(x)
		return x


class MSUF(nn.Module):
	"""Multi-level SharedUpFusion Module"""
	def __init__(self, c_in: int, c_skip: int, c_out: int):
		super().__init__()
		self.reduce = nn.Conv2d(c_in, c_out, 1, 1, 0, bias=False)
		self.bn = nn.BatchNorm2d(c_out)
		self.fuse = nn.Sequential(
			nn.Conv2d(c_out + c_skip, c_out, 1, 1, 0, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
			DWConv(c_out, 3, d=1), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True)
		)
	def forward(self, x, skip):
		x = F.interpolate(x, scale_factor=2.0, mode='bilinear', align_corners=False)
		x = self.bn(self.reduce(x))
		x = torch.cat([x, skip], dim=1)
		return self.fuse(x)


class LARK_Net(nn.Module):
	"""LARK-Net: A Lightweight Segmentation Network with Large Receptive Fields and Attention Refinement"""
	def __init__(self, in_channels: int = 3, num_classes: int = 1, base: int = 32, heads: int = 1):
		super().__init__()
		c1, c2, c3, c4 = base, base*2, base*4, base*8
		self.stem = nn.Sequential(
			nn.Conv2d(in_channels, c1, 3, 1, 1, bias=False), nn.BatchNorm2d(c1), nn.ReLU(inplace=True)
		)
		self.e1 = EncoderStage(c1, c1)
		self.d1 = nn.MaxPool2d(2)
		self.e2 = EncoderStage(c1, c2)
		self.d2 = nn.MaxPool2d(2)
		self.e3 = EncoderStage(c2, c3)
		self.d3 = nn.MaxPool2d(2)
		self.e4 = EncoderStage(c3, c4)
		self.d4 = nn.MaxPool2d(2)

		self.bot_attn = ESRA(c4, sr_ratio=4, head=heads)
		self.bot_lk = LARK(c4)

		# shared upfusion reused for each stage but instantiate with correct shapes
		self.up4 = MSUF(c4, c4, c4)
		self.up3 = MSUF(c4, c3, c3)
		self.up2 = MSUF(c3, c2, c2)
		self.up1 = MSUF(c2, c1, c1)

		self.head = nn.Conv2d(c1, num_classes, 1, 1, 0)

	def forward(self, x):
		x = self.stem(x)
		s1 = self.e1(x)
		x = self.d1(s1)
		s2 = self.e2(x)
		x = self.d2(s2)
		s3 = self.e3(x)
		x = self.d3(s3)
		s4 = self.e4(x)
		x = self.d4(s4)

		x = self.bot_attn(x)
		x = self.bot_lk(x)

		x = self.up4(x, s4)
		x = self.up3(x, s3)
		x = self.up2(x, s2)
		x = self.up1(x, s1)
		return self.head(x)


def count_parameters(m: nn.Module) -> int:
	return sum(p.numel() for p in m.parameters() if p.requires_grad)


if __name__ == '__main__':
	device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
	model = LARK_Net(in_channels=3, num_classes=1, base=32, heads=1).to(device)
	inp = torch.randn(2, 3, 256, 256).to(device)
	model.eval()
	with torch.no_grad():
		out = model(inp)
	print(f"Input shape: {inp.shape}")
	print(f"Output shape: {out.shape}")
	print(f"Total trainable parameters: {count_parameters(model)/1e6:.2f}M") 